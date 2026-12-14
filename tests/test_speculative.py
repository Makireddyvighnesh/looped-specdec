"""Tests for specdec/speculative.py, on tiny float64 models (see conftest.py).

Most checks are exact. Greedy output must equal autoregressive output token for token, and
every accept/reject decision must equal a slow cache-free reference. Sampling is checked
against exactly enumerated distributions with chi-square tests.
"""

from __future__ import annotations

import pytest
import torch

from specdec.autoregressive import autoregressive_generate
from specdec.sampling import logits_to_probs

PROMPTS = [torch.tensor([1, 5, 9]), torch.tensor([3]), torch.tensor([7, 2, 2, 30, 11, 4])]
NEW_TOKENS = 24


# Helpers ----------------------------------------------------------------------------------


def chi2_pvalue(observed: torch.Tensor, expected: torch.Tensor, min_expected: float = 5.0) -> float:
    """Pearson chi-square goodness-of-fit p-value. Cells expected to hold fewer than
    `min_expected` samples are pooled into one, so the chi-square approximation holds."""
    observed, expected = observed.double().flatten(), expected.double().flatten()
    if ((expected == 0) & (observed > 0)).any():
        return 0.0  # a token the target can never produce
    small = expected < min_expected
    if small.any():
        observed = torch.cat([observed[~small], observed[small].sum().reshape(1)])
        expected = torch.cat([expected[~small], expected[small].sum().reshape(1)])
    keep = expected > 0
    observed, expected = observed[keep], expected[keep]
    stat = ((observed - expected) ** 2 / expected).sum()
    half_dof = torch.tensor((len(expected) - 1) / 2, dtype=torch.float64)
    return float(torch.special.gammaincc(half_dof, stat / 2))


def onehot(ids: list[int], vocab: int) -> torch.Tensor:
    return torch.nn.functional.one_hot(torch.tensor(ids), vocab).double()


def ints(pair) -> tuple[int, int]:
    n, token = pair
    return int(n), int(token)


def cache_free_greedy(target, draft, prompt, max_new_tokens: int, gamma: int):
    """Greedy speculative decoding done the slow way: no KV caches, every forward pass from
    scratch. Returns the tokens and per-cycle accept counts that a correct implementation
    must reproduce exactly."""
    out: list[int] = []
    cycles: list[int] = []
    with torch.inference_mode():
        while len(out) < max_new_tokens:
            seq = prompt.tolist() + out
            drafts: list[int] = []
            for _ in range(gamma):
                drafts.append(int(draft(torch.tensor([seq + drafts])).logits[0, -1].argmax()))
            choices = target(torch.tensor([seq + drafts])).logits[0, len(seq) - 1 :].argmax(-1).tolist()
            n = 0
            while n < gamma and drafts[n] == choices[n]:
                n += 1
            cycles.append(n)
            out += (drafts[:n] + [choices[n]])[: max_new_tokens - len(out)]
    return out, cycles


def exact_distribution(target, prompt, num_tokens: int, temperature: float) -> torch.Tensor:
    """The target's exact distribution over its next `num_tokens` sampled tokens, found by
    enumerating every continuation. Shape [V] * num_tokens."""

    def expand(seq: list[int], depth: int) -> torch.Tensor:
        probs = logits_to_probs(target(torch.tensor([seq])).logits[0, -1], temperature)
        if depth == 1:
            return probs
        return torch.stack([probs[x] * expand(seq + [x], depth - 1) for x in range(len(probs))])

    with torch.inference_mode():
        return expand(prompt.tolist(), num_tokens)


@pytest.fixture(scope="module")
def ar_outputs(models) -> list[list[int]]:
    return [autoregressive_generate(models["target"], p, max_new_tokens=NEW_TOKENS).tokens for p in PROMPTS]


# accept_reject on its own -----------------------------------------------------------------


def test_accept_reject_greedy(impl):
    """One-hot rows (temperature 0): keep drafts while they match the target's argmax."""
    target = onehot([1, 2, 3, 4], 6)  # the target's choice at 3 draft positions, then the bonus position
    assert ints(impl.accept_reject(torch.tensor([1, 2, 3]), onehot([1, 2, 3], 6), target)) == (3, 4)
    assert ints(impl.accept_reject(torch.tensor([1, 0, 3]), onehot([1, 0, 3], 6), target)) == (1, 2)
    assert ints(impl.accept_reject(torch.tensor([5, 2, 3]), onehot([5, 2, 3], 6), target)) == (0, 1)


def test_accept_reject_is_exact(impl):
    """Random p and q, gamma = 3. Among runs that reach position i, the token emitted there
    must follow p_i, and draft i must be kept with probability sum_x min(p_i(x), q_i(x))."""
    torch.manual_seed(0)
    vocab, gamma, runs = 6, 3, 20_000
    dirichlet = torch.distributions.Dirichlet(torch.ones(vocab, dtype=torch.float64))
    p, q = dirichlet.sample((gamma + 1,)), dirichlet.sample((gamma,))
    g = torch.Generator().manual_seed(0)
    emitted = torch.zeros(gamma + 1, vocab)  # token counts at positions 1..gamma+1
    reached = torch.zeros(gamma + 1)  # runs that got as far as each position
    for _ in range(runs):
        drafts = torch.multinomial(q, 1, generator=g).squeeze(1)
        n, token = ints(impl.accept_reject(drafts, q, p, generator=g))
        assert 0 <= n <= gamma
        for i in range(n):
            emitted[i, drafts[i]] += 1
        emitted[n, token] += 1
        reached[: n + 1] += 1
    for i in range(gamma + 1):
        assert chi2_pvalue(emitted[i], reached[i] * p[i]) > 1e-3, f"wrong token distribution at position {i + 1}"
    alpha = torch.minimum(p[:gamma], q).sum(-1)
    kept = reached[1:] / reached[:gamma]
    tolerance = 4 * (alpha * (1 - alpha) / reached[:gamma]).sqrt()
    assert ((kept - alpha).abs() < tolerance).all(), f"acceptance rates {kept.tolist()}, expected {alpha.tolist()}"


# Greedy decoding end to end ---------------------------------------------------------------


@pytest.mark.parametrize("drafter", ["same", "near", "far"])
@pytest.mark.parametrize("gamma", [1, 3, 6])
def test_greedy_output_matches_autoregressive(impl, models, ar_outputs, drafter, gamma):
    for prompt, want in zip(PROMPTS, ar_outputs):
        got = impl.speculative_generate(
            models["target"], models[drafter], prompt, max_new_tokens=NEW_TOKENS, gamma=gamma
        )
        assert got.tokens == want, f"prompt {prompt.tolist()}: output differs from autoregressive decoding"


@pytest.mark.parametrize("drafter", ["near", "far"])
@pytest.mark.parametrize("gamma", [2, 5])
def test_greedy_cycles_match_cache_free_reference(impl, models, drafter, gamma):
    """Checks every accept/reject decision. This also catches a drafter cache that has drifted
    out of step with the committed tokens: the output stays right then, but drafts get worse."""
    target, draft = models["target"], models[drafter]
    for prompt in PROMPTS:
        want_tokens, want_cycles = cache_free_greedy(target, draft, prompt, NEW_TOKENS, gamma)
        got = impl.speculative_generate(target, draft, prompt, max_new_tokens=NEW_TOKENS, gamma=gamma)
        assert got.tokens == want_tokens
        assert got.accepted_per_cycle == want_cycles, f"prompt {prompt.tolist()}: accept/reject decisions differ"


def test_target_as_its_own_drafter_keeps_every_draft(impl, models):
    got = impl.speculative_generate(
        models["target"], models["same"], PROMPTS[0], max_new_tokens=NEW_TOKENS, gamma=3
    )
    assert got.accepted_per_cycle == [3] * (NEW_TOKENS // 4)


# Stopping and bookkeeping -----------------------------------------------------------------


@pytest.mark.parametrize("max_new_tokens", [1, 2, 5, 13])
def test_stops_at_max_new_tokens(impl, models, max_new_tokens):
    got = impl.speculative_generate(
        models["target"], models["near"], PROMPTS[0], max_new_tokens=max_new_tokens, gamma=4
    )
    assert len(got.tokens) == max_new_tokens


def test_stops_after_eos(impl, models, ar_outputs):
    target, prompt, full = models["target"], PROMPTS[2], ar_outputs[2]
    # An eos id that first shows up a few tokens into the greedy output.
    eos = next(tok for i, tok in enumerate(full) if i >= 4 and tok not in full[:i])
    want = autoregressive_generate(target, prompt, max_new_tokens=NEW_TOKENS, eos_token_id=eos).tokens
    got = impl.speculative_generate(
        target, models["near"], prompt, max_new_tokens=NEW_TOKENS, gamma=4, eos_token_id=eos
    )
    assert want[-1] == eos and got.tokens == want


def test_records_cycles_and_timings(impl, models):
    got = impl.speculative_generate(
        models["target"], models["near"], PROMPTS[2], max_new_tokens=NEW_TOKENS, gamma=3
    )
    cycles = got.accepted_per_cycle
    assert cycles and all(0 <= n <= 3 for n in cycles)
    committed = [n + 1 for n in cycles]  # tokens each cycle adds before trimming
    assert sum(committed[:-1]) < len(got.tokens) <= sum(committed), "one entry per cycle, none after the output is done"
    assert got.draft_time_s > 0 and got.verify_time_s > 0
    assert got.wall_time_s >= got.draft_time_s + got.verify_time_s


# Sampling end to end ----------------------------------------------------------------------


def test_sampling_matches_target_distribution(impl, small_vocab_models):
    """gamma = 1 and 2 new tokens. Whenever the first draft is rejected, the second token comes
    from a second cycle, so this also checks the cache rollback under sampling."""
    target, draft = small_vocab_models
    prompt, temperature, runs = torch.tensor([1, 4, 2]), 0.8, 2000
    exact = exact_distribution(target, prompt, 2, temperature)
    g = torch.Generator().manual_seed(0)
    counts = torch.zeros_like(exact)
    for _ in range(runs):
        first, second = impl.speculative_generate(
            target, draft, prompt, max_new_tokens=2, gamma=1, temperature=temperature, generator=g
        ).tokens
        counts[first, second] += 1
    assert chi2_pvalue(counts, runs * exact) > 1e-3
