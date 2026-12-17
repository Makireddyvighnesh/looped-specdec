"""Tiny random models for fast, exact tests: Llama ones (nothing is downloaded), looped
Nanbeige ones (the model code, two small Python files, is downloaded once) and looped Inkling
ones (the model code ships with transformers)."""

from __future__ import annotations

import copy
import importlib
import importlib.util
import os

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

torch.set_num_threads(1)  # the models are tiny, so extra threads only add overhead


def tiny_llama(vocab: int, seed: int, sharpness: float = 1.0) -> LlamaForCausalLM:
    """A 2-layer Llama with random weights. It runs in float64, so cached and uncached forward
    passes agree to ~1e-15 and greedy ties can't flip. `sharpness` scales the logits, which
    are close to uniform at the default initialisation (it doesn't change greedy outputs)."""
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(config).double().eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(sharpness)
    return model


def noisy_copy(model: LlamaForCausalLM, noise: float, seed: int) -> LlamaForCausalLM:
    """A copy of `model` with relative Gaussian noise on every weight matrix: a drafter that
    usually agrees with the target, but not always."""
    torch.manual_seed(seed)
    copied = copy.deepcopy(model)
    with torch.no_grad():
        for param in copied.parameters():
            if param.dim() > 1:
                param.add_(torch.randn_like(param) * noise * param.std())
    return copied


@pytest.fixture(scope="session")
def models() -> dict[str, LlamaForCausalLM]:
    """A 32-token target and three drafters: the target itself, a noisy copy that mostly
    agrees with it, and an unrelated model that mostly doesn't."""
    target = tiny_llama(vocab=32, seed=0)
    return {
        "target": target,
        "same": target,
        "near": noisy_copy(target, noise=0.2, seed=1),  # keeps ~50-75% of drafts per position
        "far": tiny_llama(vocab=32, seed=2),  # almost never agrees
    }


@pytest.fixture(scope="session")
def small_vocab_models() -> tuple[LlamaForCausalLM, LlamaForCausalLM]:
    """A 6-token target and drafter, small enough to enumerate exact output distributions.
    At temperature 0.8 they agree on 50-75% of probability mass."""
    target = tiny_llama(vocab=6, seed=3, sharpness=5.0)
    return target, noisy_copy(target, noise=1.0, seed=4)


@pytest.fixture(scope="session")
def tiny_nanbeige():
    """Factory for tiny random looped models, built from Nanbeige's own model code.

    The first run downloads that code (two Python files, no weights). Models run in float64.
    `layer_scale` multiplies every layer's output projections. Random layers barely move the
    hidden state, so without it every loop predicts the same token and every draft is kept;
    scaled up, loop 1 and the last loop often disagree. `sharpness` scales the logits.
    """
    from specdec.looped import nanbeige_classes

    try:
        config_cls, model_cls = nanbeige_classes()
    except Exception as err:  # e.g. no network on the first run
        pytest.skip(f"can't fetch the Nanbeige model code: {err}")

    def make(*, vocab: int, loops: int, seed: int, layer_scale: float = 1.0, sharpness: float = 1.0):
        torch.manual_seed(seed)
        config = config_cls(
            vocab_size=vocab,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_loops=loops,
            max_position_embeddings=256,
            rope_theta=10000.0,
        )
        model = model_cls._from_config(config, attn_implementation="eager").double().eval()
        with torch.no_grad():
            for layer in model.model.layers:
                layer.self_attn.o_proj.weight.mul_(layer_scale)
                layer.mlp.down_proj.weight.mul_(layer_scale)
            model.lm_head.weight.mul_(sharpness)
        return model

    return make


@pytest.fixture(scope="session")
def tiny_inkling():
    """Factory for tiny random Inkling-2-Mini-type models (transformers' own model code).

    8 layers: a prelude of 2, a core of 4 run `passes` times, and a coda of 2. Each group mixes
    sliding-window and full-attention layers, and the core holds two blocks, as in the real
    model. The window is 8 tokens and the logarithmic attention scaling starts at position 3,
    so short test sequences reach both. Models run in float32: parts of the model code force
    fp32, so float64 isn't possible.

    Every parameter is redrawn, including those the model initializes to constants (zero
    queries and convolution taps, unit norms), so that each one matters. The message gates
    carry what one pass passes to the next. `gate_scale` scales them: 0 makes every pass
    compute the same thing, so every draft is kept. 0.05 makes early passes agree with the last
    one on about half the tokens.
    """
    from transformers.models.inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    def make(*, vocab: int = 32, passes: int = 3, seed: int = 0, gate_scale: float = 0.05):
        config = Inkling2LoopTextConfig(
            vocab_size=vocab,
            unpadded_vocab_size=vocab,
            hidden_size=32,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=8,
            sliding_window_size=8,
            d_rel=4,
            rel_extent=6,
            log_scaling_n_floor=4,
            layer_types=["hybrid_sliding", "hybrid"] * 4,
            moe_intermediate_size=16,
            n_routed_experts=8,
            num_experts_per_tok=2,
            n_layers_per_attn_res_block=2,
            loop_layer_index_start=2,
            loop_layer_index_end=6,
            loop_num_passes=passes,
            loop_gate_rank=8,
            max_position_embeddings=256,
            eos_token_id=None,
        )
        torch.manual_seed(seed)
        model = Inkling2LoopForCausalLM._from_config(config, attn_implementation="eager").float().eval()
        g = torch.Generator().manual_seed(seed + 1000)
        with torch.no_grad():
            for name, p in model.named_parameters():
                noise = torch.randn(p.shape, generator=g)
                if name.endswith(("norm.weight", ".scale")):
                    p.copy_(1 + 0.2 * noise)
                else:
                    p.copy_(0.2 * noise)
                if name.endswith(("message_gate_proj.weight", "forget_gate_proj.weight")):
                    p.mul_(gate_scale)
        return model

    return make


@pytest.fixture(scope="session")
def impl():
    """The speculative decoder under test: specdec.speculative by default, or any file with
    the same functions if the SPECDEC_IMPL environment variable points at one."""
    path = os.environ.get("SPECDEC_IMPL")
    if not path:
        return importlib.import_module("specdec.speculative")
    spec = importlib.util.spec_from_file_location("specdec_impl_under_test", path)
    assert spec is not None and spec.loader is not None, f"can't load {path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
