"""LoopSpec and the looped-model adapter, on tiny random Nanbeige models (see conftest.py).

The greedy tests use models whose loop 1 agrees with the last loop on about half the tokens,
so both accepted and rejected drafts occur.
"""

from __future__ import annotations

import copy
import itertools

import pytest
import torch

from specdec.looped import LoopedLM
from specdec.loopspec import looped_generate, loopspec_generate, verify
from specdec.sampling import logits_to_probs, sample

PROMPTS = [[5, 9, 3], [7], [11, 4, 4, 20, 13, 6]]
NEW_TOKENS = 24
CONFIGS = [(2, 1), (4, 1), (4, 2), (4, 3)]  # (loops R, draft depth d1)


def chi2_pvalue(observed: torch.Tensor, expected: torch.Tensor, min_expected: float = 5.0) -> float:
    """Pearson chi-square goodness-of-fit p-value. Cells expected to hold fewer than
    `min_expected` samples are pooled into one, so the chi-square approximation holds."""
    observed, expected = observed.double().flatten(), expected.double().flatten()
    if ((expected == 0) & (observed > 0)).any():
        return 0.0
    small = expected < min_expected
    if small.any():
        observed = torch.cat([observed[~small], observed[small].sum().reshape(1)])
        expected = torch.cat([expected[~small], expected[small].sum().reshape(1)])
    keep = expected > 0
    observed, expected = observed[keep], expected[keep]
    stat = ((observed - expected) ** 2 / expected).sum()
    half_dof = torch.tensor((len(expected) - 1) / 2, dtype=torch.float64)
    return float(torch.special.gammaincc(half_dof, stat / 2))


@torch.no_grad()
def cache_free_greedy(model, prompt: list[int], n: int) -> list[int]:
    """Slow reference: the model's own forward pass over the whole sequence, no cache."""
    ids = list(prompt)
    for _ in range(n):
        ids.append(int(model(torch.tensor([ids]), use_cache=False).logits[0, -1].argmax()))
    return ids[len(prompt) :]


@pytest.fixture(scope="session")
def lms(tiny_nanbeige) -> dict[int, LoopedLM]:
    return {R: LoopedLM(tiny_nanbeige(vocab=32, loops=R, seed=R, layer_scale=30.0)) for R in (2, 4)}


@pytest.fixture(scope="session")
def plain_outputs(lms) -> dict[tuple[int, int], list[int]]:
    return {
        (R, i): looped_generate(lms[R], torch.tensor(prompt), max_new_tokens=NEW_TOKENS).tokens
        for R in (2, 4)
        for i, prompt in enumerate(PROMPTS)
    }


# The adapter ---------------------------------------------------------------------------------


@pytest.mark.parametrize("R", [2, 4])
@torch.no_grad()
def test_prefill_then_steps_match_the_model(lms, R):
    """Hand-driven loops (prefill, then one token at a time) give the model's own logits."""
    lm = lms[R]
    ids = torch.tensor([5, 9, 3, 7, 11, 4, 20, 13])
    full = lm.model(ids[None], use_cache=False).logits[0]
    caches = lm.new_caches()
    last = lm.prefill(ids[:5], caches)[-1]
    assert torch.allclose(lm.logits(last).float(), full[4], atol=1e-5)
    for t in range(5, len(ids)):
        h = lm.embed(ids[t : t + 1])[0]
        for r in range(R):
            h = lm.step([h], [t], [r], caches)[0]
        assert torch.allclose(lm.logits(h).float(), full[t], atol=1e-5)


@torch.no_grad()
def test_batched_rows_match_one_at_a_time(lms):
    """Three tokens at three different loops in one pass give the same states and caches as
    three separate passes."""
    lm = lms[4]
    caches = lm.new_caches()
    lm.prefill(torch.tensor([5, 9, 3]), caches)  # positions 0-2 in every loop
    hx = lm.embed_token(7)  # position 3: run loops 0 and 1
    for r in range(2):
        hx = lm.step([hx], [3], [r], caches)[0]
    hy = lm.step([lm.embed_token(11)], [4], [0], caches)[0]  # position 4: loop 0
    hz = lm.embed_token(20)  # position 5: nothing yet
    rows = ([hx, hy, hz], [3, 4, 5], [2, 1, 0])

    together = copy.deepcopy(caches)
    out = lm.step(*rows, together)
    apart = copy.deepcopy(caches)
    one_by_one = torch.stack([lm.step([h], [p], [r], apart)[0] for h, p, r in zip(*rows)])
    assert torch.allclose(out, one_by_one, atol=1e-12)
    for a, b in zip(together, apart):
        for la, lb in zip(a.layers, b.layers):
            assert torch.allclose(la.keys, lb.keys) and torch.allclose(la.values, lb.values)


def test_rows_at_the_same_loop_are_refused(lms):
    lm = lms[2]
    h = lm.embed_token(5)
    with pytest.raises(ValueError):
        lm.step([h, h], [0, 1], [0, 0], lm.new_caches())


# Plain looped decoding -------------------------------------------------------------------------


@pytest.mark.parametrize("R", [2, 4])
@pytest.mark.parametrize("i", range(len(PROMPTS)))
def test_plain_decoding_matches_cache_free_reference(lms, plain_outputs, R, i):
    assert plain_outputs[R, i] == cache_free_greedy(lms[R].model, PROMPTS[i], NEW_TOKENS)


# LoopSpec ------------------------------------------------------------------------------------


@pytest.mark.parametrize("R,d1", CONFIGS)
@pytest.mark.parametrize("batched", [True, False], ids=["batched", "one-at-a-time"])
@pytest.mark.parametrize("i", range(len(PROMPTS)))
def test_greedy_output_matches_plain_decoding(lms, plain_outputs, R, d1, batched, i):
    out = loopspec_generate(lms[R], torch.tensor(PROMPTS[i]), max_new_tokens=NEW_TOKENS, d1=d1, batched=batched)
    assert out.tokens == plain_outputs[R, i]


@pytest.mark.parametrize("R,d1", CONFIGS)
def test_steps_follow_the_pipeline(lms, R, d1):
    """The first verified token takes R loops. After that, a token takes d1 more loops when the
    previous draft was accepted (its branch was running d1 loops behind) and R after a
    rejection (a fresh branch). One draft is verified per token after the first."""
    verdicts = []
    for prompt in PROMPTS:
        out = loopspec_generate(lms[R], torch.tensor(prompt), max_new_tokens=NEW_TOKENS, d1=d1)
        a = out.accepted
        assert len(a) == len(out.tokens) - 1
        assert out.steps == R + sum(d1 if ok else R for ok in a[:-1])
        assert out.steps <= out.rows <= out.steps * -(-R // d1)  # at most ceil(R / d1) branches
        verdicts += a
    assert 0 < sum(verdicts) < len(verdicts), "both outcomes should occur on these models"


@pytest.mark.parametrize("R,d1", CONFIGS)
def test_perfect_drafts_commit_a_token_every_d1_loops(tiny_nanbeige, R, d1):
    """With the layers' output projections zeroed, the layers do nothing and every loop predicts
    the same token. Every draft is then accepted, and a token is committed every d1 loops."""
    lm = LoopedLM(tiny_nanbeige(vocab=32, loops=R, seed=7, layer_scale=0.0))
    out = loopspec_generate(lm, torch.tensor([5, 9, 3]), max_new_tokens=NEW_TOKENS, d1=d1)
    assert all(out.accepted)
    assert out.steps == R + (len(out.accepted) - 1) * d1
    assert out.gamma == pytest.approx(R / d1)


@pytest.mark.parametrize("n", [1, 2, 3, 13])
def test_stops_at_max_new_tokens(lms, plain_outputs, n):
    out = loopspec_generate(lms[2], torch.tensor(PROMPTS[0]), max_new_tokens=n)
    assert out.tokens == plain_outputs[2, 0][:n]


def test_stops_after_eos(lms, plain_outputs):
    full = plain_outputs[4, 2]
    eos = full[5]
    k = full.index(eos)
    for gen in (looped_generate, loopspec_generate):
        out = gen(lms[4], torch.tensor(PROMPTS[2]), max_new_tokens=NEW_TOKENS, eos_token_id=eos)
        assert out.tokens == full[: k + 1], gen.__name__


def test_records_steps_rows_and_timings(lms):
    out = loopspec_generate(lms[2], torch.tensor(PROMPTS[0]), max_new_tokens=NEW_TOKENS)
    assert out.steps > 0 and out.rows >= out.steps
    assert out.wall_time_s >= out.decode_time_s > 0
    assert 1.0 <= out.gamma <= 2.0
    plain = looped_generate(lms[2], torch.tensor(PROMPTS[0]), max_new_tokens=NEW_TOKENS)
    assert plain.steps == plain.rows == 2 * (NEW_TOKENS - 1)


@pytest.mark.parametrize("R,d1", CONFIGS)
def test_agreement_script_predicts_greedy_acceptance(lms, R, d1):
    """bench/loop_agreement.py's per-token agreement after loop d1 is exactly LoopSpec's greedy
    sequence of verdicts. Its row k is about token k + 1. LoopSpec drafts every token except
    the first, which comes from the prefill."""
    from bench.loop_agreement import measure

    prompt = torch.tensor(PROMPTS[0])
    rows = measure(lms[R], prompt, NEW_TOKENS, temperatures=[], eos=frozenset())
    out = loopspec_generate(lms[R], prompt, max_new_tokens=NEW_TOKENS, d1=d1)
    assert [row["token"] for row in rows] == out.tokens
    assert [row["agree"][d1 - 1] for row in rows[1:]] == out.accepted


@pytest.mark.parametrize("R,d1", [(2, 2), (2, 0), (4, 4), (4, 5)])
def test_rejects_bad_draft_depths(lms, R, d1):
    with pytest.raises(ValueError):
        loopspec_generate(lms[R], torch.tensor([5]), max_new_tokens=4, d1=d1)


# Exactness -----------------------------------------------------------------------------------


def test_verify_greedy_cases():
    one = lambda i: torch.nn.functional.one_hot(torch.tensor(i), 6).double()  # noqa: E731
    assert verify(2, one(2), one(2)) == (True, 2)
    assert verify(1, one(1), one(3)) == (False, 3)


def test_verify_is_exact():
    """The verified token follows p, and the draft is kept with probability sum_x min(p, q)."""
    g = torch.Generator().manual_seed(0)
    dirichlet = torch.distributions.Dirichlet(torch.ones(6, dtype=torch.float64))
    torch.manual_seed(1)
    p, q = dirichlet.sample(), dirichlet.sample()
    runs = 20_000
    counts = torch.zeros(6)
    kept = 0
    for _ in range(runs):
        ok, token = verify(int(sample(q, g)), q, p, g)
        counts[token] += 1
        kept += ok
    assert chi2_pvalue(counts, runs * p) > 1e-3
    alpha = float(torch.minimum(p, q).sum())
    assert abs(kept / runs - alpha) < 4 * (alpha * (1 - alpha) / runs) ** 0.5


@pytest.mark.parametrize("R,d1", [(2, 1)])  # (4, 2) catches nothing more and takes a minute
@torch.no_grad()
def test_sampling_matches_target_distribution(tiny_nanbeige, R, d1):
    """The first three sampled tokens follow the model's exact joint distribution. They are the
    prefill's token, then two verified drafts. The second of those runs on a branch the
    pipeline started early, or on a restart after a rejection."""
    model = tiny_nanbeige(vocab=5, loops=R, seed=11, layer_scale=150.0, sharpness=8.0)
    lm = LoopedLM(model)
    prompt, temperature, n = [1, 3], 0.8, 3

    def dist(ids):
        return logits_to_probs(model(torch.tensor([ids]), use_cache=False).logits[0, -1].double(), temperature)

    exact = torch.zeros([5] * n, dtype=torch.float64)
    for seq in itertools.product(range(5), repeat=n):
        prob, ids = 1.0, list(prompt)
        for t in seq:
            prob *= float(dist(ids)[t])
            ids.append(t)
        exact[seq] = prob

    runs = 3000
    g = torch.Generator().manual_seed(R)
    counts = torch.zeros([5] * n)
    accepted = []
    for _ in range(runs):
        out = loopspec_generate(lm, torch.tensor(prompt), max_new_tokens=n, d1=d1, temperature=temperature, generator=g)
        counts[tuple(out.tokens)] += 1
        accepted += out.accepted
    assert 0.3 < sum(accepted) / len(accepted) < 0.9, "both outcomes should be common"
    assert chi2_pvalue(counts, runs * exact) > 1e-3
