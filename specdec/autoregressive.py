"""Plain autoregressive decoding with a KV cache: the baseline every speedup is measured against."""

from __future__ import annotations

import time
from collections.abc import Iterable

import torch
from transformers import DynamicCache

from .metrics import GenerationResult
from .sampling import eos_ids, logits_to_probs, sample


@torch.inference_mode()
def autoregressive_generate(
    model,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    temperature: float = 0.0,
    eos_token_id: int | Iterable[int] | None = None,
    generator: torch.Generator | None = None,
) -> GenerationResult:
    """Generate up to `max_new_tokens` tokens after `prompt_ids`, one forward pass per token.

    Stops after the first eos token, which is kept in the output.
    """
    start = time.perf_counter()
    stop = eos_ids(eos_token_id)
    cache = DynamicCache()
    tokens: list[int] = []
    next_input = prompt_ids
    while len(tokens) < max_new_tokens:
        out = model(input_ids=next_input[None], past_key_values=cache, use_cache=True, logits_to_keep=1)
        token = int(sample(logits_to_probs(out.logits[0, -1], temperature), generator))
        tokens.append(token)
        if token in stop:
            break
        next_input = prompt_ids.new_tensor([token])
    return GenerationResult(tokens=tokens, wall_time_s=time.perf_counter() - start)
