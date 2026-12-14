"""Logits to distributions, and drawing tokens. Every decoder in this repo uses these."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor


def logits_to_probs(logits: Tensor, temperature: float) -> Tensor:
    """Softmax over the last dimension at `temperature`.

    Temperature 0 returns one-hot rows at the argmax. Greedy decoding is then the T -> 0 case
    of sampling, so the speculative accept/reject rule needs no separate greedy branch.
    bfloat16/float16 logits are upcast to float32; float64 stays float64.
    """
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
    if temperature == 0:
        return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).to(logits.dtype)
    return torch.softmax(logits / temperature, dim=-1)


def sample(probs: Tensor, generator: torch.Generator | None = None) -> Tensor:
    """Draw one token id from each row of `probs`: shape [..., V] -> [...] (int64)."""
    flat = probs.reshape(-1, probs.shape[-1])
    return torch.multinomial(flat, 1, generator=generator).reshape(probs.shape[:-1])


def eos_ids(eos_token_id: int | Iterable[int] | None) -> frozenset[int]:
    """Normalise an eos setting (None, one id, or several ids) to a set of ids."""
    if eos_token_id is None:
        return frozenset()
    if isinstance(eos_token_id, int):
        return frozenset({eos_token_id})
    return frozenset(int(t) for t in eos_token_id)
