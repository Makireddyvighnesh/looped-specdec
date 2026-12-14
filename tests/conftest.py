"""Tiny random Llama models for fast, exact tests. Nothing is downloaded."""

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
