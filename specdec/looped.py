"""Drive a looped transformer one loop at a time.

A looped model applies one shared stack of layers R times (R "loops", or recurrent depths). After
each loop the shared final norm is applied, so a next-token prediction can be read out after any
loop, not only the last one. Each loop has its own KV cache, because the same token has different
hidden states at different loops.

LoopSpec needs three things the Hugging Face forward pass doesn't offer, and `LoopedLM` adds them:

- read out a prediction after any loop,
- run tokens that are at different loops through the shared layers in one batched pass, each
  attending to its own loop's KV cache,
- roll back each loop's KV cache separately.

It wraps the Nanbeige model code (Nanbeige/Nanbeige4.3-3B, 22 layers x 2 loops), which is
Llama-style: RMSNorm, grouped-query attention with rotary embeddings, SwiGLU MLP. `InklingLM` in
inkling.py offers the same interface for Inkling-2-Mini. That interface, used by loopspec.py:

- `num_loops`, `device`, `new_caches()`
- `prefill_logits(prompt_ids, caches)`: run the prompt; return the last prompt token's logits
  after each loop (the last entry gives the first new token)
- `start(token, pos, caches)`: the state of a new branch for `token` at `pos`, before any loop
- `step(states, positions, loops, caches)`: one more loop for each row, in one batched pass
- `readout(states, positions, depths, caches)`: next-token logits, [n, V], for rows that have
  finished `depths` loops
- `rollback(caches, keep)`: forget every position from `keep` on
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import DynamicCache

from .cache import keep_first

NANBEIGE_REPO = "Nanbeige/Nanbeige4.3-3B"
# Pinned so the model code can't change under us.
NANBEIGE_REVISION = "2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12"


def nanbeige_classes(repo: str = NANBEIGE_REPO, revision: str = NANBEIGE_REVISION):
    """The config and model classes from the model repo's own code.

    Only the two Python files are downloaded (once, then cached), not the weights. The tests use
    them to build tiny random Nanbeige models.
    """
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config_cls = get_class_from_dynamic_module("configuration_nanbeige.NanbeigeConfig", repo, revision=revision)
    model_cls = get_class_from_dynamic_module("modeling_nanbeige.NanbeigeForCausalLM", repo, revision=revision)
    return config_cls, model_cls


def load_nanbeige(
    repo: str = NANBEIGE_REPO,
    revision: str = NANBEIGE_REVISION,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    """Load the real model and its tokenizer (8.4 GB of bf16 weights)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=revision, trust_remote_code=True, dtype=dtype, attn_implementation="sdpa"
    )
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=True)
    torch.nn.Module.to(model, torch.device(device))
    return model.eval(), tokenizer


def num_loops(config) -> int:
    """How many times the shared layer stack runs (same rule as the model code)."""
    weights = getattr(config, "loop_loss_weights", None)
    return len(weights) + 1 if weights else getattr(config, "num_loops", 1)


class LoopedLM:
    """A looped model, driven one loop at a time.

    Conventions: batch size 1. Hidden states are [H] for one token or [T, H] for a block of
    tokens. `caches[r]` is the KV cache of loop r (0-based) and holds one entry per layer.
    """

    def __init__(self, model):
        if getattr(model.config, "skip_loop_final_norm", False):
            raise NotImplementedError("models that skip the norm between loops aren't supported")
        self.model = model
        self.embed_tokens = model.model.embed_tokens
        self.layers = model.model.layers
        self.norm = model.model.norm
        self.lm_head = model.lm_head
        self.num_loops = num_loops(model.config)
        self.num_layers = len(self.layers)
        # apply_rotary_pos_emb and repeat_kv live in the model's own module.
        self._code = sys.modules[type(self.layers[0].self_attn).__module__]

    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    def new_caches(self) -> list[DynamicCache]:
        return [DynamicCache() for _ in range(self.num_loops)]

    def embed(self, ids: Tensor) -> Tensor:
        """[T] token ids -> [T, H]."""
        return self.embed_tokens(ids.to(self.device))

    def embed_token(self, token: int) -> Tensor:
        """One token id -> [H]."""
        return self.embed(torch.tensor([token]))[0]

    def logits(self, h: Tensor) -> Tensor:
        """Next-token logits from hidden states taken after any loop (bf16/fp16 upcast to fp32)."""
        logits = self.lm_head(h)
        return logits.to(torch.promote_types(logits.dtype, torch.float32))

    # The LoopSpec interface (see the module docstring) ---------------------------------------

    def prefill_logits(self, prompt_ids: Tensor, caches: Sequence[DynamicCache]) -> list[Tensor]:
        return [self.logits(h) for h in self.prefill(prompt_ids, caches)]

    def start(self, token: int, pos: int, caches: Sequence[DynamicCache]) -> Tensor:
        return self.embed_token(token)

    def readout(self, states: Sequence[Tensor], positions=None, depths=None, caches=None) -> Tensor:
        """The norm runs after every loop, so a readout is just the LM head, whatever the depth."""
        return self.logits(torch.stack(list(states)))

    def rollback(self, caches: Sequence[DynamicCache], keep: int) -> None:
        for cache in caches:
            keep_first(cache, keep)

    # Driving the loops -----------------------------------------------------------------------

    def run_loop(self, h: Tensor, cache: DynamicCache) -> Tensor:
        """Run one loop over a block of consecutive tokens with the model's own layer code.

        h is [T, H] for the tokens at positions cache_len .. cache_len + T - 1. Used for the prompt.
        """
        past = cache.get_seq_length()
        pos = torch.arange(past, past + h.shape[0], device=h.device)
        x = h[None]
        mask = self.model.model._update_causal_mask(None, x, pos, past)
        for i, layer in enumerate(self.layers):
            x = layer(
                x,
                attention_mask=mask,
                position_ids=pos[None],
                past_key_value=cache,
                use_cache=True,
                cache_position=pos,
                cache_layer_idx=i,
            )[0]
        return self.norm(x)[0]

    def prefill(self, ids: Tensor, caches: Sequence[DynamicCache]) -> list[Tensor]:
        """Run every loop over the prompt. Returns the last token's hidden state after each loop."""
        h = self.embed(ids)
        last = []
        for r in range(self.num_loops):
            h = self.run_loop(h, caches[r])
            last.append(h[-1])
        return last

    def step(
        self,
        hs: Sequence[Tensor],
        positions: Sequence[int],
        loops: Sequence[int],
        caches: Sequence[DynamicCache],
    ) -> Tensor:
        """Advance several single-token rows by one loop each, in one batched pass.

        Row j is the token at position positions[j]. hs[j] is its hidden state entering loop
        loops[j], and it attends to caches[loops[j]]. The weight-heavy matmuls (attention
        projections and MLP) run on all rows at once. Attention runs per row, because each row
        reads a different cache.

        Rows must be at different loops. Each cache then gets at most one new token per call,
        so its entries stay in position order. Returns [n, H].
        """
        if len(set(loops)) != len(loops):
            raise ValueError("rows in one step must be at different loops")
        x = torch.stack(list(hs))[:, None, :]  # [n, 1, H]
        pos = torch.tensor(list(positions), device=x.device)[:, None]  # [n, 1]
        row_caches = [caches[r] for r in loops]
        for i, layer in enumerate(self.layers):
            x = x + self._attention(layer.self_attn, layer.input_layernorm(x), pos, row_caches, i)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.norm(x)[:, 0]

    def _attention(self, attn, x: Tensor, pos: Tensor, row_caches: list[DynamicCache], layer_idx: int) -> Tensor:
        n, d = x.shape[0], attn.head_dim
        q = attn.q_proj(x).view(n, 1, attn.num_heads, d).transpose(1, 2)
        k = attn.k_proj(x).view(n, 1, attn.num_key_value_heads, d).transpose(1, 2)
        v = attn.v_proj(x).view(n, 1, attn.num_key_value_heads, d).transpose(1, 2)
        cos, sin = attn.rotary_emb(v, pos)
        q, k = self._code.apply_rotary_pos_emb(q, k, cos, sin)
        out = []
        for j, cache in enumerate(row_caches):
            kj, vj = cache.update(
                k[j : j + 1], v[j : j + 1], layer_idx, {"sin": sin[j : j + 1], "cos": cos[j : j + 1], "cache_position": pos[j]}
            )
            kj = self._code.repeat_kv(kj, attn.num_key_value_groups)
            vj = self._code.repeat_kv(vj, attn.num_key_value_groups)
            # One query token that may see every cached key, itself included, so no mask is needed.
            out.append(F.scaled_dot_product_attention(q[j : j + 1], kj, vj))
        o = torch.cat(out).transpose(1, 2).reshape(n, 1, attn.num_heads * d)
        return attn.o_proj(o)
