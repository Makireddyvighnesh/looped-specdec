"""Vanilla speculative decoding (Leviathan et al. 2023; Chen et al. 2023).

YOUR PART FOR MONDAY: implement `accept_reject` and `speculative_generate`. `propose` and
`verify` are suggested helpers. The tests don't call them, so reshape them if you like.
You're done when this passes:

    uv run pytest -q

Then measure it:

    uv run python -m bench.run_bench

Conventions
- Batch size 1. Token sequences are 1-D LongTensors.
- A "probs" row is a full-vocabulary distribution from `logits_to_probs(logits, temperature)`.
  At temperature 0 the rows are one-hot, so greedy decoding is the T -> 0 case of the same
  accept/reject rule and needs no branch of its own.
- KV caches are `transformers.DynamicCache()`. A forward pass
      model(input_ids=ids[None], past_key_values=cache, use_cache=True).logits[0]
  appends `ids` to the cache and returns one row of logits per position of `ids`. Add
  `logits_to_keep=k` to get only the last k rows. `cache.get_seq_length()` is how many tokens
  the cache holds, and `keep_first(cache, n)` drops everything after the first n.
- All randomness goes through `generator`, so the tests can seed it.
"""

from __future__ import annotations

import time
from collections.abc import Iterable

import torch
from torch import Tensor
from transformers import DynamicCache

from .cache import keep_first
from .metrics import GenerationResult
from .sampling import eos_ids, logits_to_probs, sample


def accept_reject(
    draft_ids: Tensor,
    draft_probs: Tensor,
    target_probs: Tensor,
    generator: torch.Generator | None = None,
) -> tuple[int, int]:
    """The accept/reject rule for one draft-then-verify cycle.

    Args:
        draft_ids: [gamma] the drafted tokens d_1..d_gamma.
        draft_probs: [gamma, V] q_1..q_gamma. d_i was sampled from q_i.
        target_probs: [gamma + 1, V] p_1..p_{gamma+1}. p_i is the target's distribution at the
            position of d_i, and p_{gamma+1} is for the position after d_gamma.

    Returns:
        (n, token) as Python ints: keep d_1..d_n, then emit `token`. If d_{n+1} was rejected,
        `token` takes its place. If all gamma drafts were kept, `token` is a bonus token drawn
        from p_{gamma+1}.

    The emitted tokens must be distributed exactly as if the target had sampled them one at a
    time. Leviathan et al. 2023 and Chen et al. 2023 both give the rule and prove it.
    """
    raise NotImplementedError("accept_reject: your part for Monday")


def propose(
    draft_model,
    cache: DynamicCache,
    new_ids: Tensor,
    gamma: int,
    temperature: float,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Suggested helper: run the drafter for gamma steps.

    `new_ids` are the committed tokens the drafter's cache doesn't hold yet (at least one).
    Returns draft_ids [gamma] and draft_probs [gamma, V]. The drafted tokens' keys and values
    stay in `cache`, and the caller removes the ones that get rejected.
    """
    raise NotImplementedError


def verify(
    target,
    cache: DynamicCache,
    new_ids: Tensor,
    draft_ids: Tensor,
    temperature: float,
) -> Tensor:
    """Suggested helper: score every draft with one target forward pass.

    Feed the committed tokens the target's cache doesn't hold yet (`new_ids`), then the drafts.
    Return target_probs [gamma + 1, V] in `accept_reject`'s order: row i is the target's
    distribution for the token after the committed sequence plus d_1..d_i.
    """
    raise NotImplementedError


@torch.inference_mode()
def speculative_generate(
    target,
    draft_model,
    prompt_ids: Tensor,
    *,
    max_new_tokens: int,
    gamma: int = 4,
    temperature: float = 0.0,
    eos_token_id: int | Iterable[int] | None = None,
    generator: torch.Generator | None = None,
) -> GenerationResult:
    """Generate up to `max_new_tokens` tokens after `prompt_ids` in draft-then-verify cycles.

    The output must match `autoregressive_generate(target, ...)`: token for token at
    temperature 0, and in distribution otherwise. Stop after the first eos token (keep it) or
    at max_new_tokens, trimming the last cycle's tokens to fit.

    Fill in the result's `accepted_per_cycle` (each cycle's n from accept_reject, before any
    trimming), `draft_time_s`, `verify_time_s` and `wall_time_s`.

    The fiddly part is keeping both KV caches in step with the committed tokens. After every
    cycle, each cache must hold a prefix of the committed sequence and nothing that was rejected.
    """
    raise NotImplementedError("speculative_generate: your part for Monday")
