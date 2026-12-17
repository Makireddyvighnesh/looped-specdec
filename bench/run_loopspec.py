"""Benchmark LoopSpec against plain decoding on a looped model (a GPU job, see jobs/).

Methods:
  hf               the model's own generate() (greedy), as a reference
  plain            plain looped decoding on our per-loop code, the baseline LoopSpec is timed against
  loopspec_d<k>    LoopSpec with drafts after loop k, branches batched into one pass
  loopspec_seq_d<k> the same decisions, but branches run one at a time: shows what batching buys
("loopspec" and "loopspec_seq" mean k = 1.)

Speed is decode tokens/s, measured after the prefill and the first token, as in the paper.
Greedy LoopSpec should reproduce plain decoding token for token. In bf16 a few tokens can still
differ, because a batched pass rounds slightly differently from a single-row one.

Usage:
    python -m bench.run_loopspec --model nanbeige --out runs/loopspec.json
    python -m bench.run_loopspec --model inkling --methods hf,plain,loopspec_d1,loopspec_d2,loopspec_seq_d1
    python -m bench.run_loopspec --num-prompts 2 --max-new-tokens 64     # quick
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch
import transformers

from bench.looped_models import MODELS, load_looped
from bench.prompts import PROMPTS
from specdec.loopspec import looped_generate, loopspec_generate
from specdec.models import chat_prompt_ids

METHODS = ("hf", "plain", "loopspec", "loopspec_seq")


def parse_method(method: str) -> tuple[str, int | None]:
    """'loopspec_seq_d2' -> ('loopspec_seq', 2); 'loopspec' -> ('loopspec', 1); 'plain' -> ('plain', None)."""
    base, _, depth = method.rpartition("_d")
    if base in ("loopspec", "loopspec_seq") and depth.isdigit():
        return base, int(depth)
    if method in ("loopspec", "loopspec_seq"):
        return method, 1
    if method in ("hf", "plain"):
        return method, None
    raise ValueError(f"unknown method {method!r}")


def run_one(method: str, lm, ids: torch.Tensor, max_new_tokens: int, eos) -> dict:
    """One greedy generation. Returns the tokens and timings, plus LoopSpec statistics."""
    if method == "hf":
        model = lm.model
        if lm.device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        pad = getattr(model.generation_config, "pad_token_id", None)
        with torch.inference_mode():
            out = model.generate(
                ids[None].to(lm.device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=sorted(eos) or None,
                pad_token_id=pad if pad is not None else min(eos, default=None),
            )
        if lm.device.type == "cuda":
            torch.cuda.synchronize()
        tokens = out[0, len(ids) :].tolist()
        return {"tokens": tokens, "wall_s": time.perf_counter() - t, "decode_s": None}
    base, d1 = parse_method(method)
    if base == "plain":
        res = looped_generate(lm, ids, max_new_tokens=max_new_tokens, eos_token_id=eos)
    else:
        assert d1 is not None
        res = loopspec_generate(lm, ids, max_new_tokens=max_new_tokens, eos_token_id=eos, d1=d1, batched=(base == "loopspec"))
    record = {"tokens": res.tokens, "wall_s": res.wall_time_s, "decode_s": res.decode_time_s, "steps": res.steps, "rows": res.rows}
    if res.d1 is not None:
        record.update(accepted=res.accepted, gamma=res.gamma)
    return record


def decode_tps(r: dict) -> float:
    n = len(r["tokens"]) - 1
    return n / r["decode_s"] if r.get("decode_s") and n > 0 else float("nan")


def wall_tps(r: dict) -> float:
    return len(r["tokens"]) / r["wall_s"] if r["wall_s"] > 0 else float("nan")


def summarize(runs: list[dict], methods) -> list[dict]:
    rows = []
    for m in methods:
        rs = [run[m] for run in runs]
        row = {
            "method": m,
            "wall_tokens_per_s": sum(len(r["tokens"]) for r in rs) / sum(r["wall_s"] for r in rs),
            "decode_tokens_per_s": statistics.fmean(decode_tps(r) for r in rs) if m != "hf" else float("nan"),
        }
        if "plain" in methods:
            plain = [run["plain"] for run in runs]
            if m != "hf":
                row["decode_speedup_vs_plain"] = sum(r["decode_s"] for r in plain) / sum(r["decode_s"] for r in rs) * (
                    sum(len(r["tokens"]) - 1 for r in rs) / sum(len(r["tokens"]) - 1 for r in plain)
                )
            row["same_tokens_as_plain"] = sum(r["tokens"] == p["tokens"] for r, p in zip(rs, plain))
        if m.startswith("loopspec"):
            verdicts = [a for r in rs for a in r["accepted"]]
            row["acceptance"] = sum(verdicts) / len(verdicts) if verdicts else float("nan")
            row["gamma"] = statistics.fmean(r["gamma"] for r in rs)
            row["rows_per_step"] = sum(r["rows"] for r in rs) / sum(r["steps"] for r in rs)
        rows.append(row)
    return rows


def main(argv: list[str] | None = None, loaded=None) -> None:
    """`loaded`: a model from bench.looped_models.load_looped, to skip loading it again."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="nanbeige", choices=MODELS)
    ap.add_argument("--deadline-min", type=float, default=None, help="start no new prompt after this")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--num-prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--modes", default="non_thinking,thinking")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--out", default="runs/loopspec.json")
    args = ap.parse_args(argv)
    methods = [m for m in args.methods.split(",") if m]
    for m in methods:
        parse_method(m)

    loaded = loaded or load_looped(args.model, dtype=getattr(torch, args.dtype), device=args.device)
    lm, eos = loaded.lm, loaded.eos

    prompts = [
        (p["category"], mode, chat_prompt_ids(loaded.tokenizer, p["text"], **loaded.template_kwargs(mode)))
        for p in PROMPTS[: args.num_prompts]
        for mode in args.modes.split(",")
    ]
    for m in methods:  # warm-up: kernels, allocator
        run_one(m, lm, prompts[0][2], 8, eos)

    runs = []
    start = time.perf_counter()
    for category, mode, ids in prompts:
        if args.deadline_min is not None and time.perf_counter() - start > 60 * args.deadline_min:
            print(f"deadline reached after {len(runs)} prompts, stopping early", flush=True)
            break
        run = {"category": category, "mode": mode, "prompt_tokens": len(ids)}
        for m in methods:  # interleaved, so drift in clocks hits every method alike
            run[m] = run_one(m, lm, ids, args.max_new_tokens, eos)
        line = "  ".join(f"{m} {decode_tps(run[m]) if m != 'hf' else wall_tps(run[m]):6.1f}" for m in methods)
        print(f"{category:8s} {mode:12s} tok/s: {line}", flush=True)
        runs.append(run)

    table = summarize(runs, methods)
    for row in table:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    record = {
        "config": {**vars(args), "repo": loaded.repo, "revision": loaded.revision},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version()},
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "summary": table,
        "runs": runs,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
