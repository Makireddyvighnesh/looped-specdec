# looped-specdec

Speculative decoding from scratch on a laptop CPU, building up to self-speculative decoding for
looped transformers (Ouro). Week of 14–20 December 2026.

## Setup

Needs Python 3.11 and [uv](https://docs.astral.sh/uv/).

    uv sync

This installs torch 2.14.1 and transformers 5.19.0, the versions the LoopMax repo pins. The
benchmark downloads SmolLM2-1.7B-Instruct (3.4 GB) and SmolLM2-135M-Instruct (0.27 GB) from
Hugging Face on first use. The two share a tokenizer.

## Monday: vanilla speculative decoding

Implement `accept_reject` and `speculative_generate` in
[specdec/speculative.py](specdec/speculative.py). Their docstrings give the contract, and the
rest of the package is done.

    uv run pytest -q                  # 26 tests, about 30 s; all pass when you're done
    uv run pytest -q -x -k greedy     # a faster loop while debugging

The tests run on tiny random float64 Llama models, so they need no downloads. They check:

- `accept_reject` on its own: greedy cases, and on random distributions, that every emitted
  token follows the target's distribution and each draft is kept with probability
  sum_x min(p(x), q(x)).
- Greedy decoding: output identical to autoregressive decoding with three drafters (the target
  itself, a noisy copy of it, an unrelated model) and several draft lengths, and every
  accept/reject decision identical to a slow reference that uses no KV cache.
- Stopping at `max_new_tokens` and at eos, and the per-cycle statistics.
- Sampling: the joint distribution of two sampled tokens matches the target's exactly
  enumerated distribution (chi-square test).

Then benchmark it:

    uv run python -m bench.run_bench --num-prompts 2 --max-new-tokens 64   # quick, about 4 min
    uv run python -m bench.run_bench                                       # 8 prompts, about 25 min
    uv run python -m bench.run_bench --methods spec --gammas 1,2,3,4       # sweep the draft length

By default it compares `ar` (the baseline), your `spec` and Hugging Face's assisted generation
(`hf_spec`), at draft lengths 2 and 4. Results are printed and saved to runs/.

## Layout

    specdec/
      speculative.py     your decoder (skeleton)
      autoregressive.py  the baseline decoder
      sampling.py        logits to probabilities (temperature 0 gives one-hot rows), sampling, eos ids
      cache.py           keep_first(), the KV-cache rollback
      metrics.py         GenerationResult and acceptance statistics
      models.py          model and tokenizer loading, chat prompts
    tests/               the tests; conftest.py builds the tiny models
    bench/               the benchmark and its prompts; results are saved to runs/

## Hardware

Intel Core i5-1155G7 (4 cores), 16 GB RAM, no GPU. On this CPU float32 runs faster than
bfloat16, because the CPU has no native bfloat16 support.

## Results

| date | target / drafter | method | gamma | tokens/s | speedup | tau |
|---|---|---|---|---|---|---|
