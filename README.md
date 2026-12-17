# looped-specdec

Speculative decoding from scratch, then LoopSpec (self-speculative decoding for looped
transformers) on Nanbeige4.3-3B and Inkling-2-Mini. Week of 14–20 December 2026.

## Setup

Needs Python 3.11 and [uv](https://docs.astral.sh/uv/).

    uv sync

This installs torch 2.14.1 and transformers 5.27.1, a release that runs Inkling-2-Mini.
The Monday benchmark downloads SmolLM2-1.7B-Instruct (3.4 GB) and SmolLM2-135M-Instruct (0.27 GB)
from Hugging Face on first use. The two share a tokenizer.

## Monday: vanilla speculative decoding

Implement `accept_reject` and `speculative_generate` in
[specdec/speculative.py](specdec/speculative.py). Their docstrings give the contract, and the
rest of the package is done.

    uv run pytest -q tests/test_speculative.py      # 23 tests, about 30 s; all pass when you're done
    uv run pytest -q -x -k greedy tests/test_speculative.py    # a faster loop while debugging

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

## Wednesday: LoopSpec on Nanbeige4.3-3B

[LoopSpec](https://arxiv.org/abs/2609.17184) is self-speculative decoding for looped models,
which run every token through the same stack of layers R times.

- **Drafting:** it reads a draft of the next token out of an early loop d1, and starts computing
  that draft while the current token finishes its remaining loops. Both computations run in one
  batched pass, because the layers are shared.
- **Verifying:** when the current token finishes loop R, it checks the draft with the usual
  speculative sampling rule, so the output distribution doesn't change.
- **The gain:** while every draft is accepted, a token is committed every d1 loops instead of
  every R loops.

[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) runs 22 layers twice (R = 2).
The paper's second proposal needs d1 < d2 < R, so only its single-proposal pipeline applies here,
with drafts read after loop 1. That caps the speedup near 2×. The real limit is how often loop 1
agrees with loop 2.

- `specdec/looped.py` drives the model one loop at a time:
  - it reads out a prediction after any loop,
  - it runs tokens that are at different loops in one batched pass, each reading its own loop's
    KV cache,
  - it rolls back each loop's cache separately.
- `specdec/loopspec.py` has plain looped decoding and LoopSpec. It is written from the paper,
  because the official code has no license.

    uv run pytest -q tests/test_loopspec.py      # 59 tests, about 50 s

The tests build tiny random Nanbeige models from the model's own code. The first run downloads
its two Python files. The tests check that:

- greedy LoopSpec reproduces plain decoding, and a reference that uses no cache, token for token;
- the number of passes follows the pipeline;
- sampled output follows the exact joint distribution;
- `bench/loop_agreement.py` predicts the accept/reject sequence exactly.

In a mutation run, they caught all 16 planted bugs.

The real model (8.4 GB in bf16) runs on a free Kaggle GPU:

    python jobs/kaggle_job.py --user <kaggle-username> --name agreement -- \
        python -m bench.loop_agreement --out runs/agreement.json
    python jobs/kaggle_job.py --user <kaggle-username> --name bench -- \
        python -m bench.run_loopspec --out runs/loopspec.json

### Results (Kaggle T4, 16 December)

How often loop 1's top token matches the final one, from 8 prompts in thinking and non-thinking
mode, 128 tokens each, in bf16 (`runs/kaggle/loopspec-t4/runs/agreement_bf16.json`):

| | all | non-thinking | thinking | math | code | rewrite | chat |
|---|---|---|---|---|---|---|---|
| greedy agreement | 0.39 | 0.46 | 0.33 | 0.50 | 0.39 | 0.38 | 0.28 |

Under sampling, loop 1's distribution barely overlaps the final one. The expected acceptance is
0.07 at T = 0.6 and 0.01 at T = 1.0. Nanbeige's 4.2 report describes plain two-pass training,
so loop 1 was never trained to be read out. Agreement of 0.39 bounds the greedy gain at
2 / (2 - 0.39) = 1.24× in loop steps.

Decode speed with greedy decoding, from 4 prompts × 2 modes, 128 tokens each
(`runs/kaggle/loopspec-t4/runs/loopspec_*.json`):

| dtype | plain (tok/s) | LoopSpec | LoopSpec, branches one at a time | HF generate |
|---|---|---|---|---|
| fp16 | 14.2 | 14.6 (1.02×) | 9.9 (0.69×) | 13.7 |
| bf16 | 13.7 | 4.5 (0.33×) | 9.7 (0.70×) | 13.1 |

LoopSpec accepted 40% of drafts, which is what the agreement predicts, and committed 1.27
tokens per 2 loops, against a ceiling of 2.

- **Plain decoding is right on the real model.** It matches the model's own `generate()` token
  for token in all 16 runs.
- **fp16 breaks even.** Besides low acceptance, each draft needs a readout through the
  166k-token LM head. That head has 0.5B parameters, about 16% of one loop's weights.
- **bf16 on a T4 backfires.** The T4 has no native bf16, so a 2-row pass costs about 4× a 1-row
  pass, and batching makes things slower.
- **Batched bf16 also rounds differently.** Its greedy output matched plain decoding in only 2
  of 8 sequences. In fp16, and in the one-at-a-time variant, all 8 matched.

## Thursday: LoopSpec on Inkling-2-Mini

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0) is a looped
mixture-of-experts model with 26.4B parameters, 3.4B of them active. Its 24 layers form:

- a 6-layer prelude, run once;
- a 12-layer core that runs 3 times (R = 3);
- a 6-layer coda, run once before the LM head.

Each pass restarts from the prelude's output. The previous pass reaches it through gated
"messages".

[specdec/inkling.py](specdec/inkling.py) maps LoopSpec onto it:

- **A draft after pass d runs the coda on the pass-d state.** That is exactly the model's
  prediction when it runs with d passes, so the draft has a precise meaning and a reference to
  test against. The coda keeps one cache per readout depth.
- **Caches are indexed by position.** They hold the keys, the values, and the inputs of the
  short convolutions. Rows at different passes then share one batched call per layer, and a
  rollback costs nothing.
- **R = 3 allows two draft depths.** A draft after pass 1 can commit up to 3 tokens per 3
  passes; one after pass 2, up to 1.5.

LoopSpec itself is unchanged. Both adapters offer the same small interface (see
[specdec/looped.py](specdec/looped.py)).

    uv run pytest -q tests/test_inkling.py      # 28 tests, about 2 min

The tests build tiny random Inkling models from transformers' own code. They compare every
readout after every pass with transformers' forward pass run with that many passes, on sequences
longer than the attention window. They also check that:

- plain decoding matches a reference that uses no cache;
- greedy LoopSpec reproduces plain decoding, with drafts after pass 1 or 2, batched or not;
- `bench/loop_agreement.py` predicts LoopSpec's verdicts exactly.

A mutation run planted 18 bugs. The tests caught all 17 that change the output. The 18th
reorders the blocks fed to the coda, which is harmless: the model attends over those blocks
without positions.

The real model runs on Hugging Face Jobs. Its 20 GB NVFP4/MXFP8 checkpoint expands to 53 GB of
bf16 on load. `bench/suite.py` loads it once for both benchmarks:

    python jobs/hf_job.py --name inkling --flavor rtx-pro-6000 --timeout 40m --token-file <file> \
        --cmd 'python -m bench.suite --model inkling
               --agreement "--hf-check --max-new-tokens 96 --out runs/agreement_inkling.json"
               --speed "--methods hf,plain,loopspec_d1,loopspec_d2,loopspec_seq_d1 --num-prompts 2
                        --max-new-tokens 96 --out runs/loopspec_inkling.json"'

(The `--cmd` value goes on one line.)

### Results (RTX PRO 6000, 17 December)

The run used one RTX PRO 6000 Blackwell (96 GB), bf16, and transformers' eager attention. The job
took 16 minutes of GPU time, about $0.75.

How often the top token after pass d matches the one after pass 3, from 8 prompts in thinking
and non-thinking mode, 96 tokens each (`runs/hf/inkling-rtx6000/runs/agreement_inkling.json`):

| draft after | greedy | non-thinking | thinking | math | code | rewrite | chat | sampling, T = 0.6 | T = 1.0 |
|---|---|---|---|---|---|---|---|---|---|
| pass 1 | 0.68 | 0.66 | 0.71 | 0.78 | 0.67 | 0.70 | 0.58 | 0.66 | 0.62 |
| pass 2 | 0.74 | 0.72 | 0.75 | 0.81 | 0.69 | 0.81 | 0.64 | 0.74 | 0.72 |

The sampling columns give the expected acceptance, sum_x min(p_d(x), p_3(x)). At every depth,
the adapter's readouts match transformers' forward pass over the whole sequence at 98–99% of
positions. The rest are bf16 near-ties, because decoding one token at a time rounds differently
from one pass over the sequence.

Decode speed with greedy decoding, from 2 prompts × 2 modes, 96 tokens each
(`runs/hf/inkling-rtx6000/runs/loopspec_inkling.json`):

| method | tok/s | vs plain | acceptance | tokens per 3 passes | same tokens as plain |
|---|---|---|---|---|---|
| plain | 5.6 | 1.00× | | 1 | |
| LoopSpec, drafts after pass 1 | 6.9 | 1.22× | 0.70 | 1.90 | 3/4 |
| LoopSpec, drafts after pass 2 | 5.6 | 0.99× | 0.74 | 1.33 | 3/4 |
| LoopSpec after pass 1, branches one at a time | 3.8 | 0.68× | 0.70 | 1.91 | 4/4 |
| HF generate | 6.7 (prefill included) | | | | 4/4 |

- **Inkling's early passes are good drafters.** Pass 1 agrees with pass 3 on 68% of tokens,
  against 39% for Nanbeige's loop 1. Under sampling the distributions stay close: expected
  acceptance is 0.66 at T = 0.6, against 0.07. A plausible reason is that every pass starts from
  the prelude's output and ends in the same coda. The one-pass model is then a complete 24-layer
  model, not a half-finished hidden state.
- **LoopSpec is 1.22× faster than plain decoding** on the same per-pass code. That is well below
  its 1.9 tokens per 3 passes, for two reasons:
  - Each row in a batched pass picks its own 8 experts, and transformers runs the experts one
    at a time. So a step with 2.4 rows costs more than a 1-row step.
  - The draft readouts through the coda, and the restarts after rejections, add work.
- **Against transformers' `generate()`, it about breaks even.** `generate()` runs 20% faster than
  our plain decoding, which does its per-pass bookkeeping in Python.
- **Drafting after pass 2 gains nothing.** It can save at most one pass in three.
- **Exactness holds up to bf16 rounding.** Plain decoding matches `generate()` in all 4
  sequences, and so does LoopSpec run one branch at a time. Batched LoopSpec diverged in 1 of 4
  sequences, at token 56, because a pass with 2 or 3 rows rounds differently from a 1-row one.

Python dispatch, not the GPU, sets the speed. At batch size 1, an eager transformers forward
launches hundreds of small kernels per layer. An engine with CUDA graphs and grouped expert
kernels, like the paper's SGLang setup, should move the speedup toward the 1.9 ceiling.

## Layout

    specdec/
      speculative.py     your decoder (skeleton)
      autoregressive.py  the baseline decoder
      looped.py          LoopedLM: run a looped model one loop at a time (Nanbeige); the shared interface
      inkling.py         InklingLM: the same for Inkling-2-Mini (prelude, 3 passes of the core, coda)
      loopspec.py        plain looped decoding and LoopSpec
      sampling.py        logits to probabilities (temperature 0 gives one-hot rows), sampling, eos ids
      cache.py           keep_first(), the KV-cache rollback
      metrics.py         GenerationResult and acceptance statistics
      models.py          model and tokenizer loading, chat prompts
    tests/               the tests; conftest.py builds the tiny models
    bench/               benchmarks, the loop-agreement measurement and their prompts; results go to runs/
                         (suite.py runs both looped benchmarks on one loaded model)
    jobs/kaggle_job.py   run a command from this repo on a Kaggle GPU and download its runs/
    jobs/hf_job.py       the same on Hugging Face Jobs, with a hard timeout that caps the cost

## Hardware

Monday's work runs on an Intel Core i5-1155G7 laptop (4 cores, 16 GB RAM, no GPU). On this CPU,
float32 runs faster than bfloat16, because the CPU has no native bfloat16 support. Nanbeige4.3-3B
runs on Kaggle's free "GPU T4 x2" machines, using one T4 (16 GB). Inkling-2-Mini runs on Hugging
Face Jobs, on one RTX PRO 6000 Blackwell (96 GB, $2.75/h).

## Results

| date | target / drafter | method | gamma | tokens/s | speedup | tau |
|---|---|---|---|---|---|---|
