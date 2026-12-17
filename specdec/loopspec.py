"""LoopSpec: pipelined self-speculative decoding for looped transformers.

This is the single-proposal pipeline of LoopSpec (arXiv 2609.17184, Section 4.2). It is written
from the paper, because the official code has no license.

A looped model runs every token through R loops of the same layers. Plain decoding finishes all
R loops of one token before it starts the next. LoopSpec reads a draft of the next token out of
an early loop d1 and immediately starts the draft's own loops, while the current token finishes
its remaining loops. Both computations use the same layers, so they run together in one batched
pass. When the current token finishes loop R, it verifies the draft with the speculative
sampling rule:

- accepted: the draft is committed. Its computation, already R - d1 loops along, continues.
- rejected: a token from the residual distribution is committed instead. The draft's
  computation, and everything started from it, is dropped, and decoding restarts from the
  committed token.

Every committed token follows the model's own distribution exactly, at any temperature. When
every draft is accepted, a token is committed every d1 loops instead of every R loops.

Terms, as in the paper: a *branch* is the computation of one token through the loops, and its
*depth* is how many loops it has finished. The active branches form a chain. Each one is the
child of the one before it, started from that branch's draft, and d1 loops behind it.

The model comes through the interface described in looped.py: `LoopedLM` (Nanbeige4.3-3B) or
`InklingLM` (Inkling-2-Mini).

The paper's second proposal and gating (Section 4.3) need d1 < d2 < R. They can't apply to
Nanbeige4.3-3B, which has R = 2, so they aren't implemented.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass, field

import torch
from torch import Tensor
from .sampling import eos_ids, logits_to_probs, sample


@dataclass
class LoopResult:
    """What plain looped decoding and LoopSpec return."""

    tokens: list[int]
    """Generated token ids, prompt excluded. The first one comes straight from the prompt's prefill."""
    num_loops: int
    d1: int | None = None
    """Draft depth. None for plain decoding."""
    steps: int = 0
    """Passes through the shared layer stack after the prefill. Each pass advances every active
    branch by one loop, so plain decoding takes num_loops steps per token."""
    rows: int = 0
    """Single-token rows processed over those passes (more than `steps` when branches overlap)."""
    accepted: list[bool] = field(default_factory=list)
    """LoopSpec only: the verdict on each draft, in order."""
    wall_time_s: float = 0.0
    """The whole call, prefill included."""
    decode_time_s: float = 0.0
    """After the prefill and the first token, which is how the paper measures speedup."""

    @property
    def decode_tokens_per_s(self) -> float:
        n = len(self.tokens) - 1
        return n / self.decode_time_s if n > 0 and self.decode_time_s > 0 else 0.0

    @property
    def acceptance_rate(self) -> float:
        return sum(self.accepted) / len(self.accepted) if self.accepted else float("nan")

    @property
    def gamma(self) -> float:
        """The paper's mean accepted length (its Eq. 9): tokens committed per R loops. Plain
        decoding has 1, and the ceiling is R / d1."""
        if self.d1 is None or not self.accepted:
            return 1.0
        n, kept = len(self.accepted), sum(self.accepted)
        return n * self.num_loops / (kept * self.d1 + (n - kept) * self.num_loops)

    @property
    def rows_per_step(self) -> float:
        return self.rows / self.steps if self.steps else 0.0


def verify(draft: int, q: Tensor, p: Tensor, generator: torch.Generator | None = None) -> tuple[bool, int]:
    """Speculative sampling at one position (Leviathan et al. 2023; the paper's Eqs. 3-4).

    Keeps the draft (drawn from q) with probability min(1, p(draft) / q(draft)). Otherwise it
    draws from the residual norm(max(0, p - q)). Either way the returned token follows p
    exactly. Returns (accepted, token).
    """
    u = torch.rand((), generator=generator, dtype=torch.float64).item()
    if u * q[draft].item() < p[draft].item():
        return True, draft
    residual = (p - q).clamp_min(0)
    total = residual.sum()
    if total <= 0:  # only reachable through rounding when p == q, where every draft is kept
        return False, int(sample(p, generator))
    return False, int(sample(residual / total, generator))


@torch.inference_mode()
def looped_generate(
    lm,
    prompt_ids: Tensor,
    *,
    max_new_tokens: int,
    temperature: float = 0.0,
    eos_token_id: int | Iterable[int] | None = None,
    generator: torch.Generator | None = None,
) -> LoopResult:
    """Plain decoding: every token runs all R loops before the next one starts.

    It uses the same per-loop machinery as LoopSpec, so the two time the same code paths.
    """
    _check_max(max_new_tokens)
    start = time.perf_counter()
    eos = eos_ids(eos_token_id)
    caches = lm.new_caches()
    pos = len(prompt_ids)
    token = _first_token(lm, prompt_ids, caches, temperature, generator)
    result = LoopResult(tokens=[token], num_loops=lm.num_loops)
    decode_start = time.perf_counter()
    while token not in eos and len(result.tokens) < max_new_tokens:
        h = lm.start(token, pos, caches)
        for r in range(lm.num_loops):
            h = lm.step([h], [pos], [r], caches)[0]
        result.steps += lm.num_loops
        result.rows += lm.num_loops
        token = _draw(_dist(lm.readout([h], [pos], [lm.num_loops], caches)[0], temperature), temperature, generator)
        result.tokens.append(token)
        pos += 1
    _finish(result, lm, start, decode_start)
    return result


@dataclass
class _Branch:
    pos: int
    """Position of the token this branch computes."""
    h: object
    """That token's state after `depth` loops, as the model adapter defines it (for Nanbeige the
    hidden state, the embedding at depth 0)."""
    depth: int = 0
    draft: int | None = None
    """The next-token draft, read out at depth d1."""
    q: Tensor | None = None
    """The distribution the draft was drawn from."""


@torch.inference_mode()
def loopspec_generate(
    lm,
    prompt_ids: Tensor,
    *,
    max_new_tokens: int,
    d1: int = 1,
    temperature: float = 0.0,
    eos_token_id: int | Iterable[int] | None = None,
    generator: torch.Generator | None = None,
    batched: bool = True,
) -> LoopResult:
    """LoopSpec decoding with drafts read out after loop d1, for any 1 <= d1 < R.

    Greedy output is identical to `looped_generate`, and sampled output has the same
    distribution. `batched=False` advances and reads out the branches one at a time. The tokens
    are the same, but nothing overlaps, so it shows what the batching buys.
    """
    R = lm.num_loops
    if not 1 <= d1 < R:
        raise ValueError(f"need 1 <= d1 < R (R={R}, d1={d1})")
    _check_max(max_new_tokens)
    start = time.perf_counter()
    eos = eos_ids(eos_token_id)
    caches = lm.new_caches()
    token = _first_token(lm, prompt_ids, caches, temperature, generator)
    result = LoopResult(tokens=[token], num_loops=R, d1=d1)
    decode_start = time.perf_counter()
    pos = len(prompt_ids)
    chain = [_Branch(pos=pos, h=lm.start(token, pos, caches))]

    while token not in eos and len(result.tokens) < max_new_tokens:
        # 1. Batched recurrence: every active branch runs one more loop.
        _advance(lm, chain, caches, batched)
        result.steps += 1
        result.rows += len(chain)

        # 2. Readouts, in one call: the oldest branch verifies once it has finished all R loops,
        #    and a branch that has just finished d1 loops drafts.
        head = chain[0]
        verifying = head.depth == R
        drafting = [b for b in chain if b.depth == d1]
        rows = ([head] if verifying else []) + drafting
        if not rows:
            continue
        if batched:
            logits = lm.readout([b.h for b in rows], [b.pos for b in rows], [b.depth for b in rows], caches)
        else:
            logits = torch.cat([lm.readout([b.h], [b.pos], [b.depth], caches) for b in rows])

        # 3. Verification.
        if verifying:
            assert head.draft is not None and head.q is not None
            ok, token = verify(head.draft, head.q, _dist(logits[0], temperature), generator)
            result.accepted.append(ok)
            result.tokens.append(token)
            if not ok:
                # Drop the draft's whole subtree, including any draft just read out: every
                # position up to head.pos has finished all R loops, and nothing after it is
                # valid any more.
                lm.rollback(caches, head.pos + 1)
                chain = [_Branch(pos=head.pos + 1, h=lm.start(token, head.pos + 1, caches))]
                continue
            chain.pop(0)  # the child that computes `token` is already R - d1 loops along

        # 4. Early drafting: the drafting branch draws the next token and starts a child branch
        #    on it, at depth 0.
        for b, row_logits in zip(drafting, logits[int(verifying) :]):
            b.q = _dist(row_logits, temperature)
            b.draft = _draw(b.q, temperature, generator)
            chain.append(_Branch(pos=b.pos + 1, h=lm.start(b.draft, b.pos + 1, caches)))

    _finish(result, lm, start, decode_start)
    return result


def _advance(lm, chain: list[_Branch], caches, batched: bool) -> None:
    """Run one loop for every branch in the chain. Their depths differ, so their loops do too."""
    hs = [b.h for b in chain]
    positions = [b.pos for b in chain]
    loops = [b.depth for b in chain]
    if batched:
        out = lm.step(hs, positions, loops, caches)
    else:
        out = [lm.step([h], [p], [r], caches)[0] for h, p, r in zip(hs, positions, loops)]
    for b, h in zip(chain, out):
        b.h = h
        b.depth += 1


def _first_token(lm, prompt_ids: Tensor, caches, temperature: float, generator) -> int:
    return _draw(_dist(lm.prefill_logits(prompt_ids, caches)[-1], temperature), temperature, generator)


def _dist(logits: Tensor, temperature: float) -> Tensor:
    """Probabilities on the CPU, so a CPU generator works whatever device the model is on."""
    return logits_to_probs(logits, temperature).cpu()


def _draw(probs: Tensor, temperature: float, generator) -> int:
    return int(probs.argmax()) if temperature == 0 else int(sample(probs, generator))


def _check_max(max_new_tokens: int) -> None:
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")


def _finish(result: LoopResult, lm, start: float, decode_start: float) -> None:
    if lm.device.type == "cuda":
        torch.cuda.synchronize(lm.device)
    end = time.perf_counter()
    result.decode_time_s = end - decode_start
    result.wall_time_s = end - start
