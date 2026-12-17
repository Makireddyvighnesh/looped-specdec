"""The Inkling-2-Mini adapter and LoopSpec on it, with tiny random Inkling models (see conftest.py).

The reference is transformers' own forward pass, without a cache. Run with `loop_num_passes`
set to d, it gives the model's prediction after d passes, which is what a draft read out after
pass d must equal. Test sequences run past the 8-token attention window.

Sampling exactness isn't repeated here: the pipeline code is shared with Nanbeige, and
test_loopspec.py checks it there.
"""

from __future__ import annotations

import copy

import pytest
import torch

from specdec.inkling import InklingLM, reference_logits
from specdec.loopspec import looped_generate, loopspec_generate

R = 3
PROMPTS = [[5, 9, 3], [7], [11, 4, 4, 20, 13, 6]]
NEW_TOKENS = 20
SEQ = [5, 9, 3, 7, 11, 4, 20, 13, 6, 6, 1, 30, 2, 17, 8, 25, 14, 0, 22, 9]


@torch.no_grad()
def cache_free_greedy(model, prompt: list[int], n: int) -> list[int]:
    ids = list(prompt)
    for _ in range(n):
        ids.append(int(model(torch.tensor([ids]), use_cache=False).logits[0, -1].argmax()))
    return ids[len(prompt) :]


@pytest.fixture(scope="module")
def model(tiny_inkling):
    return tiny_inkling(seed=0)


@pytest.fixture(scope="module")
def lm(model):
    return InklingLM(model)


@pytest.fixture(scope="module")
def reference(model):
    return {d: reference_logits(model, torch.tensor(SEQ), d) for d in range(1, R + 1)}


@pytest.fixture(scope="module")
def plain_outputs(lm):
    return [looped_generate(lm, torch.tensor(p), max_new_tokens=NEW_TOKENS).tokens for p in PROMPTS]


# The adapter ---------------------------------------------------------------------------------


@torch.no_grad()
def test_prefill_matches_the_model_after_every_pass(lm, reference):
    logits = lm.prefill(torch.tensor(SEQ), lm.new_caches(), all_positions=True)
    assert len(logits) == R
    for d in range(1, R + 1):
        assert torch.allclose(logits[d - 1], reference[d], atol=1e-5), d


@pytest.mark.parametrize("capacity", [512, 4], ids=["roomy", "growing"])
@torch.no_grad()
def test_steps_match_the_model_after_every_pass(lm, reference, capacity):
    """Prefill, then one token at a time, reading out after every pass. Every readout equals
    the model run with that many passes."""
    caches = lm.new_caches(capacity)
    lm.prefill(torch.tensor(SEQ[:5]), caches)
    for t in range(5, len(SEQ)):
        state = lm.start(SEQ[t], t, caches)
        for r in range(R):
            state = lm.step([state], [t], [r], caches)[0]
            got = lm.readout([state], [t], [r + 1], caches)[0]
            assert torch.allclose(got, reference[r + 1][t], atol=1e-5), (t, r)


def _pipeline(lm):
    """Caches and states as in a LoopSpec chain (d1 = 1) after a prompt of 3 tokens: the token
    at position 3 has finished 2 passes, the one at 4 one pass, and the one at 5 none. The
    first two have drafted after their first pass."""
    caches = lm.new_caches()
    lm.prefill(torch.tensor([5, 9, 3]), caches)
    x = lm.step([lm.start(7, 3, caches)], [3], [0], caches)[0]
    lm.readout([x], [3], [1], caches)
    x = lm.step([x], [3], [1], caches)[0]
    y = lm.step([lm.start(11, 4, caches)], [4], [0], caches)[0]
    lm.readout([y], [4], [1], caches)
    z = lm.start(20, 5, caches)
    return caches, [x, y, z]


def _same_caches(a, b) -> bool:
    return all(torch.equal(t, u) for k in a.kv for t, u in zip(a.kv[k], b.kv[k])) and all(
        torch.equal(a.conv[k], b.conv[k]) for k in a.conv
    )


@torch.no_grad()
def test_batched_rows_match_one_at_a_time(lm):
    """Three rows at three different passes (one of them without messages yet) in one call give
    the same states and caches as three separate calls."""
    caches, states = _pipeline(lm)
    rows = (states, [3, 4, 5], [2, 1, 0])

    together = copy.deepcopy(caches)
    out = lm.step(*rows, together)
    apart = copy.deepcopy(caches)
    one_by_one = [lm.step([s], [p], [r], apart)[0] for s, p, r in zip(*rows)]
    # fp32 matmuls round slightly differently with 3 rows than with 1 (about 1e-6 relative).
    close = lambda a, b: torch.allclose(a, b, rtol=1e-5, atol=1e-5)  # noqa: E731
    for a, b in zip(out, one_by_one):
        assert close(a.out, b.out) and close(a.blocks, b.blocks)
    assert all(close(t, u) for k in together.kv for t, u in zip(together.kv[k], apart.kv[k]))
    assert all(close(together.conv[k], apart.conv[k]) for k in together.conv)

    # The readouts LoopSpec makes next, together and apart: position 3 verifies after its last
    # pass and position 5 drafts after its first.
    reads = ([out[0], out[2]], [3, 5], [3, 1])
    both = lm.readout(*reads, copy.deepcopy(together))
    single = torch.cat([lm.readout([s], [p], [d], apart) for s, p, d in zip(*reads)])
    assert close(both, single)


@torch.no_grad()
def test_rollback_needs_no_work(lm):
    """After abandoning a branch, decoding from the rollback point gives the same logits as
    if the branch had never run: its stale slots are rewritten before they are read."""
    clean = lm.new_caches()
    lm.prefill(torch.tensor(SEQ[:4]), clean)
    dirty = copy.deepcopy(clean)
    s = lm.start(30, 4, dirty)  # a branch that will be dropped: positions 4 and 5, all levels
    for r in range(R):
        s = lm.step([s], [4], [r], dirty)[0]
        lm.readout([s], [4], [r + 1], dirty)
    lm.step([lm.start(2, 5, dirty)], [5], [0], dirty)
    lm.rollback(dirty, 4)
    assert not _same_caches(clean, dirty)

    def decode(caches):
        outs = []
        for t, tok in [(4, SEQ[4]), (5, SEQ[5])]:
            s = lm.start(tok, t, caches)
            for r in range(R):
                s = lm.step([s], [t], [r], caches)[0]
                outs.append(lm.readout([s], [t], [r + 1], caches)[0])
        return torch.stack(outs)

    assert torch.allclose(decode(clean), decode(dirty), atol=1e-6)


def test_readout_needs_a_pass(lm):
    caches = lm.new_caches()
    lm.prefill(torch.tensor([5]), caches)
    with pytest.raises(ValueError):
        lm.readout([lm.start(7, 1, caches)], [1], [0], caches)


# Plain looped decoding and LoopSpec ----------------------------------------------------------


@pytest.mark.parametrize("i", range(len(PROMPTS)))
def test_plain_decoding_matches_cache_free_reference(model, plain_outputs, i):
    assert plain_outputs[i] == cache_free_greedy(model, PROMPTS[i], NEW_TOKENS)


@pytest.mark.parametrize("d1", [1, 2])
@pytest.mark.parametrize("batched", [True, False], ids=["batched", "one-at-a-time"])
@pytest.mark.parametrize("i", range(len(PROMPTS)))
def test_greedy_output_matches_plain_decoding(lm, plain_outputs, d1, batched, i):
    out = loopspec_generate(lm, torch.tensor(PROMPTS[i]), max_new_tokens=NEW_TOKENS, d1=d1, batched=batched)
    assert out.tokens == plain_outputs[i]


@pytest.mark.parametrize("d1", [1, 2])
def test_steps_follow_the_pipeline(lm, d1):
    verdicts = []
    for prompt in PROMPTS:
        out = loopspec_generate(lm, torch.tensor(prompt), max_new_tokens=NEW_TOKENS, d1=d1)
        a = out.accepted
        assert len(a) == len(out.tokens) - 1
        assert out.steps == R + sum(d1 if ok else R for ok in a[:-1])
        assert out.steps <= out.rows <= out.steps * -(-R // d1)
        verdicts += a
    assert 0 < sum(verdicts) < len(verdicts), "both outcomes should occur on this model"


@pytest.mark.parametrize("d1", [1, 2])
def test_perfect_drafts_commit_a_token_every_d1_passes(tiny_inkling, d1):
    """Without message gates every pass computes the same thing, so every draft is kept."""
    lm = InklingLM(tiny_inkling(seed=3, gate_scale=0.0))
    out = loopspec_generate(lm, torch.tensor([5, 9, 3]), max_new_tokens=NEW_TOKENS, d1=d1)
    assert all(out.accepted)
    assert out.steps == R + (len(out.accepted) - 1) * d1
    assert out.gamma == pytest.approx(R / d1)


@pytest.mark.parametrize("d1", [1, 2])
def test_agreement_script_predicts_greedy_acceptance(lm, d1):
    from bench.loop_agreement import measure

    prompt = torch.tensor(PROMPTS[2])
    rows = measure(lm, prompt, NEW_TOKENS, temperatures=[], eos=frozenset())
    out = loopspec_generate(lm, prompt, max_new_tokens=NEW_TOKENS, d1=d1)
    assert [row["token"] for row in rows] == out.tokens
    assert [row["agree"][d1 - 1] for row in rows[1:]] == out.accepted


def test_stops_after_eos(lm, plain_outputs):
    full = plain_outputs[2]
    eos = full[5]
    k = full.index(eos)
    for gen in (looped_generate, loopspec_generate):
        out = gen(lm, torch.tensor(PROMPTS[2]), max_new_tokens=NEW_TOKENS, eos_token_id=eos)
        assert out.tokens == full[: k + 1], gen.__name__
