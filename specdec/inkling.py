"""Drive Inkling-2-Mini, a looped MoE transformer, one pass at a time.

Inkling-2-Mini (thinkingmachines/Inkling-2-Mini, Apache-2.0) has 24 decoder layers. Layers 6-17
form a core that runs three times with shared weights. Layers 0-5 run once before it (the
prelude), and layers 18-23 once after it (the coda), followed by the final norm and the
language-model head. Its experts are mixture-of-experts (8 of 128 per token). This adapter
offers the same interface as `LoopedLM` in looped.py, so LoopSpec runs on it unchanged. Four
things differ from Nanbeige:

- Every pass restarts from the prelude's output. What a pass computed reaches the next pass as
  "messages": learned queries read the previous pass's states, and gates mix the result into
  each layer's attention and MLP inputs.
- Layers read stored blocks instead of a plain residual stream ("attention residuals"): at every
  6th layer the current state is stored as a block, and each layer's inputs attend over the
  stored blocks.
- Keys, values, and the attention and MLP outputs go through short causal convolutions (kernel
  4). Their inputs over the last few tokens are cache state, like keys and values.
- A prediction exists only after the coda. A draft after pass d runs the coda on the pass-d
  state, which is exactly what the model computes when it is run with d passes. The coda's keys,
  values and conv inputs then depend on d, so the coda gets one cache per readout depth.

A branch's state between passes is small: the prelude's output and blocks, plus the latest
pass's output and blocks.

Caches are indexed by token position. Every (layer, level) pair has a buffer with one slot per
position, where a level is the prelude, one of the passes, or one of the readout depths. A row
at position p writes slot p and then attends to slots 0..p. So rows at different levels and
positions can share one batched call through each layer. Rolling back needs no work. Slots after
the rollback point are always rewritten before they are read again, because a branch never gets
ahead of its parent.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

INKLING_REPO = "thinkingmachines/Inkling-2-Mini"
# Pinned so the checkpoint can't change under us.
INKLING_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
_GATES = ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")


def load_inkling(
    repo: str = INKLING_REPO,
    revision: str = INKLING_REVISION,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    """Load the real model and its tokenizer.

    The checkpoint stores its experts in NVFP4 and MXFP8 (about 20 GB). transformers 5.27.1
    expands them to `dtype` while loading, so bf16 takes about 53 GB of GPU memory.
    """
    from transformers import AutoTokenizer
    from transformers.models.inkling2_loop import Inkling2LoopForConditionalGeneration

    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        repo, revision=revision, dtype=dtype, device_map=device, attn_implementation="eager"
    )
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    return model.eval(), tokenizer


@torch.inference_mode()
def reference_logits(model, ids: Tensor, passes: int) -> Tensor:
    """[T, V] logits from transformers' own forward pass (no cache) run with `passes` passes.
    A readout after that many passes must give the same."""
    text = model.model.language_model if hasattr(model.model, "language_model") else model.model
    saved = text.config.loop_num_passes
    text.config.loop_num_passes = passes
    try:
        return model(input_ids=ids.to(model.lm_head.weight.device)[None], use_cache=False).logits[0]
    finally:
        text.config.loop_num_passes = saved


@dataclass
class InklingState:
    """One token's state between passes."""

    pre: Tensor
    """[H] Output of the prelude, the input of every pass."""
    pre_blocks: Tensor
    """[m, H] Blocks stored by the prelude, the token's embedding first."""
    out: Tensor | None = None
    """[H] Output of the latest pass. None before the first pass."""
    blocks: Tensor | None = None
    """[k, H] Blocks the latest pass stored after its first one (that first one is `pre`)."""


class InklingCache:
    """Keys, values and conv inputs of every layer, at every level, indexed by position.

    It implements just the cache methods the transformers layer code calls. Before each call
    through the layers, the adapter binds the rows: their levels and positions, or a block of
    positions 0..T-1 at one level for the prompt.
    """

    def __init__(self, levels_per_layer: Sequence[int], capacity: int = 512):
        self.levels_per_layer = list(levels_per_layer)
        self.capacity = capacity
        self.kv: dict[int, list[Tensor]] = {}  # layer -> [keys, values], each [levels, heads, capacity, head_dim]
        self.conv: dict[tuple[int, int], Tensor] = {}  # (layer, conv) -> [levels, capacity, channels]
        self._block: tuple[int, int] | None = None  # (level, T)
        self._levels: Tensor | None = None  # [B] one level per row
        self._pos: Tensor | None = None  # [B] one position per row
        self._kv_len = 0  # positions 0..kv_len-1 cover every row's keys

    def bind_rows(self, levels: Tensor, positions: Tensor, max_position: int) -> None:
        self._grow(max_position + 1)
        self._block, self._levels, self._pos, self._kv_len = None, levels, positions, max_position + 1

    def bind_block(self, level: int, length: int) -> None:
        self._grow(length)
        self._block, self._levels, self._pos = (level, length), None, None

    def _grow(self, needed: int) -> None:
        if needed <= self.capacity:
            return
        new = max(needed, 2 * self.capacity)
        for kv in self.kv.values():
            for i, t in enumerate(kv):
                kv[i] = torch.cat([t, t.new_zeros(*t.shape[:2], new - self.capacity, t.shape[3])], dim=2)
        for key, t in self.conv.items():
            self.conv[key] = torch.cat([t, t.new_zeros(t.shape[0], new - self.capacity, t.shape[2])], dim=1)
        self.capacity = new

    # Called by the attention layers.
    def update(self, key_states: Tensor, value_states: Tensor, layer_idx: int, *args, **kwargs) -> tuple[Tensor, Tensor]:
        if layer_idx not in self.kv:
            _, heads, _, dim = key_states.shape
            shape = (self.levels_per_layer[layer_idx], heads, self.capacity, dim)
            self.kv[layer_idx] = [key_states.new_zeros(shape), value_states.new_zeros(shape)]
        keys, values = self.kv[layer_idx]
        if self._block is not None:
            level, length = self._block
            keys[level, :, :length] = key_states[0]
            values[level, :, :length] = value_states[0]
            return keys[level : level + 1, :, :length], values[level : level + 1, :, :length]
        levels, pos, n = self._rows()
        keys[levels, :, pos] = key_states[:, :, 0]
        values[levels, :, pos] = value_states[:, :, 0]
        return keys[:, :, :n].index_select(0, levels), values[:, :, :n].index_select(0, levels)

    def _rows(self) -> tuple[Tensor, Tensor, int]:
        assert self._levels is not None and self._pos is not None, "bind rows first"
        return self._levels, self._pos, self._kv_len

    # Called by the short convolutions. Returning True from is_recording_past makes them pass
    # every new input through update_conv_state, instead of updating a rolling state in place.
    def is_recording_past(self, layer_idx: int) -> bool:
        return True

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> Tensor | None:
        # Only compared with None: "is there a previous token?" Never true for a prompt block.
        return None if self._block is not None else self._pos

    def increase_count(self, layer_idx: int, state_idx: int = 0) -> None:
        pass

    def update_conv_state(
        self, conv_input: Tensor, layer_idx: int, state_idx: int = 0, conv_kernel_size: int | None = None, **kwargs
    ) -> Tensor:
        """Stores the new inputs ([B, C, S]) and returns them with the previous k - 1 in front."""
        key = (layer_idx, state_idx)
        if key not in self.conv:
            shape = (self.levels_per_layer[layer_idx], self.capacity, conv_input.shape[1])
            self.conv[key] = conv_input.new_zeros(shape)
        buf = self.conv[key]
        if self._block is not None:
            level, length = self._block
            buf[level, :length] = conv_input[0].transpose(0, 1)
            return conv_input
        assert conv_kernel_size is not None
        levels, pos, _ = self._rows()
        buf[levels, pos] = conv_input[:, :, 0]
        idx = pos[:, None] + torch.arange(1 - conv_kernel_size, 1, device=buf.device)  # [B, k]
        window = buf[levels[:, None], idx.clamp(min=0)]  # [B, k, C]
        window = window.masked_fill((idx < 0)[..., None], 0.0)  # before the first token: zeros
        return window.transpose(1, 2)


class InklingLM:
    """Inkling-2-Mini (or a tiny random model of the same type), driven one pass at a time.

    The same interface as `LoopedLM`. The loops are the passes through the core, and branch
    states are `InklingState`s.
    """

    def __init__(self, model):
        inner = model.model
        self.model = model
        self.text = inner.language_model if hasattr(inner, "language_model") else inner
        cfg = self.text.config
        start, end, self.num_loops = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
        layers = self.text.layers
        self.pre_layers, self.loop_layers, self.coda_layers = layers[:start], layers[start:end], layers[end:]
        self.window = cfg.sliding_window_size
        self.lm_head = model.lm_head
        self.softcap = model.logit_softcap
        # Prelude layers have one level; core layers one per pass; coda layers one per readout depth.
        self._levels_per_layer = [1] * start + [self.num_loops] * (len(layers) - start)
        # Which rows of a mixed batch have messages. Rows without them must skip the gates.
        self._gated_rows: Tensor | None = None
        for layer in self.loop_layers:
            for name in _GATES:
                getattr(layer, name).register_forward_hook(self._gate_hook)

    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.text.embed_tokens.weight.dtype

    def new_caches(self, capacity: int = 512) -> InklingCache:
        return InklingCache(self._levels_per_layer, capacity)

    # The LoopSpec interface ------------------------------------------------------------------

    def prefill_logits(self, prompt_ids: Tensor, caches: InklingCache) -> list[Tensor]:
        """Runs the prompt. Returns the last prompt token's logits after each pass."""
        return self.prefill(prompt_ids, caches)

    def start(self, token: int, pos: int, caches: InklingCache) -> InklingState:
        """A new branch for `token` at `pos`: embed it and run the prelude."""
        pos_t = torch.tensor([pos], device=self.device)
        caches.bind_rows(torch.zeros(1, dtype=torch.long, device=self.device), pos_t, pos)
        h = self.text.embed_tokens(torch.tensor([[token]], device=self.device))
        blocks = h.new_zeros(1, 1, 0, h.shape[-1])
        h, blocks = self._run(self.pre_layers, h, blocks, *self._row_masks([pos]), pos_t[:, None], caches)
        return InklingState(pre=h[0, 0], pre_blocks=blocks[0, 0])

    def step(
        self,
        states: Sequence[InklingState],
        positions: Sequence[int],
        loops: Sequence[int],
        caches: InklingCache,
    ) -> list[InklingState]:
        """Advance several single-token rows by one pass each, in one batched call per layer.

        Row j is the token at positions[j], entering pass loops[j] (0-based). Rows may be at
        any mix of passes and positions.
        """
        pos = torch.tensor(list(positions), device=self.device)
        caches.bind_rows(torch.tensor(list(loops), device=self.device), pos, max(positions))
        h = torch.stack([s.pre for s in states])[:, None]
        blocks = torch.stack([s.pre_blocks for s in states])[:, None]
        has = [s.out is not None for s in states]
        prev = None
        if any(has):
            zero_out = states[0].pre.new_zeros(states[0].pre.shape)
            k = next(s.blocks for s in states if s.blocks is not None).shape[0]
            zero_blocks = blocks.new_zeros(k, h.shape[-1])
            prev = (
                torch.stack([s.blocks if s.blocks is not None else zero_blocks for s in states])[:, None],
                torch.stack([s.out if s.out is not None else zero_out for s in states])[:, None],
            )
            if not all(has):
                self._gated_rows = torch.tensor(has, device=self.device)[:, None, None]
        try:
            h, blocks = self._run(self.loop_layers, h, blocks, *self._row_masks(positions), pos[:, None], caches, prev)
        finally:
            self._gated_rows = None
        m = states[0].pre_blocks.shape[0]
        return [
            InklingState(pre=s.pre, pre_blocks=s.pre_blocks, out=h[j, 0], blocks=blocks[j, 0, m + 1 :])
            for j, s in enumerate(states)
        ]

    def readout(
        self,
        states: Sequence[InklingState],
        positions: Sequence[int],
        depths: Sequence[int],
        caches: InklingCache,
    ) -> Tensor:
        """Next-token logits ([n, V], fp32) for rows that have finished depths[j] passes.

        Runs the coda with each row's readout-depth cache. Read each (position, depth) out at
        most once: the call writes that slot of the coda cache.
        """
        if any(d < 1 for d in depths):
            raise ValueError("a readout needs at least one pass")
        pos = torch.tensor(list(positions), device=self.device)
        caches.bind_rows(torch.tensor([d - 1 for d in depths], device=self.device), pos, max(positions))
        if any(s.out is None or s.blocks is None for s in states):
            raise ValueError("a readout needs at least one pass")
        h = torch.stack([s.out for s in states if s.out is not None])[:, None]
        blocks = torch.stack(
            [torch.cat([s.pre_blocks, s.pre[None], s.blocks]) for s in states if s.blocks is not None]
        )[:, None]
        return self._coda(h, blocks, *self._row_masks(positions), pos[:, None], caches)[:, 0]

    def rollback(self, caches: InklingCache, keep: int) -> None:
        """Nothing to do, see the module docstring."""

    # The prompt ------------------------------------------------------------------------------

    def prefill(self, ids: Tensor, caches: InklingCache, *, all_positions: bool = False) -> list[Tensor]:
        """Runs the prompt through the prelude, every pass, and the coda after every pass (to
        fill each readout depth's cache). Returns the logits after each pass: [V] for the last
        position, or [T, V] with all_positions."""
        length = len(ids)
        masks, rel = self._block_masks(length)
        pos = torch.arange(length, device=self.device)[None]
        h = self.text.embed_tokens(ids.to(self.device)[None])
        blocks = h.new_zeros(1, length, 0, h.shape[-1])
        caches.bind_block(0, length)
        pre_h, pre_blocks = self._run(self.pre_layers, h, blocks, masks, rel, pos, caches)
        m = pre_blocks.shape[-2]
        prev, out = None, []
        for d in range(self.num_loops):
            caches.bind_block(d, length)  # pass d's level in the core, readout depth d + 1 in the coda
            h, blocks = self._run(self.loop_layers, pre_h, pre_blocks, masks, rel, pos, caches, prev)
            prev = (blocks[..., m + 1 :, :], h)
            logits = self._coda(h, blocks, masks, rel, pos, caches)[0]
            out.append(logits if all_positions else logits[-1])
        return out

    # Internals -------------------------------------------------------------------------------

    def _run(self, layers, h, blocks, masks, rel, pos, caches, prev=None):
        """The model's own layer loop (Inkling2LoopTextModel.forward), for any group of layers."""
        for li, layer in enumerate(layers):
            kwargs = dict(
                attention_mask=masks[layer.attention_type],
                relative_distance=rel,
                conv_mask=None,
                cache=caches,
                position_ids=pos,
            )
            if hasattr(layer, "q_message_gate"):
                messages = None if prev is None else self.text.message_input(prev[0], prev[1], li)
                new_h = layer(h, blocks, messages, cache_offset=0, **kwargs)
            else:
                new_h = layer(h, blocks, **kwargs)
            if layer.is_block_boundary:
                blocks = torch.cat([blocks, h.unsqueeze(-2)], dim=-2)
            h = new_h
        return h, blocks

    def _coda(self, h, blocks, masks, rel, pos, caches) -> Tensor:
        h, blocks = self._run(self.coda_layers, h, blocks, masks, rel, pos, caches)
        h = self.text.norm(self.text.final_input(blocks, h)[0]).to(self.dtype)
        return self.softcap(self.lm_head(h).float())

    def _gate_hook(self, module, args, output):
        """In a batch that mixes first-pass rows with later ones, first-pass rows keep their
        input: that is what the layer computes when it gets no messages."""
        if self._gated_rows is None:
            return None
        return torch.where(self._gated_rows, output, args[0].to(output.dtype))

    def _row_masks(self, positions: Sequence[int]):
        """Additive attention masks ([B, 1, 1, P]) and relative distances for single-token rows
        that read cache slots 0..P-1."""
        pos = torch.tensor(list(positions), device=self.device)
        dist = pos[:, None] - torch.arange(max(positions) + 1, device=self.device)
        return self._masks(dist[:, None, None])

    def _block_masks(self, length: int):
        """The same for a block of positions 0..length-1 ([1, 1, T, T])."""
        ar = torch.arange(length, device=self.device)
        return self._masks(ar[:, None] - ar[None, :])

    def _masks(self, dist: Tensor):
        neg = torch.finfo(self.dtype).min
        full = torch.zeros(dist.shape, dtype=self.dtype, device=self.device).masked_fill(dist < 0, neg)
        sliding = full.masked_fill(dist >= self.window, neg)
        while full.dim() < 4:
            full, sliding = full[None], sliding[None]
        return {"full_attention": full, "sliding_attention": sliding}, dist
