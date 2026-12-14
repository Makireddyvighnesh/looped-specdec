"""Benchmark decoders on real models: tokens/s, speedup, acceptance, and greedy output checks.

The defaults fit a laptop CPU: SmolLM2-1.7B-Instruct as the target and SmolLM2-135M-Instruct as
the drafter (same tokenizer), float32, all 8 prompts, 128 new tokens each.

    uv run python -m bench.run_bench --num-prompts 2 --max-new-tokens 64   # quick check, about 4 min
    uv run python -m bench.run_bench                                       # about 25 min on a 4-core laptop
    uv run python -m bench.run_bench --methods spec --gammas 1,2,3,4       # sweep the draft length

Methods (`ar` always runs: it is the reference for speed and for greedy outputs):
    ar       specdec.autoregressive: one target forward pass per token
    spec     specdec.speculative: your speculative decoder
    hf_ar    Hugging Face generate() without a drafter
    hf_spec  Hugging Face assisted generation with a fixed draft length, as a reference point.
             Its speedup is measured against hf_ar when hf_ar runs too, otherwise against ar.

Results are printed as markdown and saved to runs/bench-<timestamp>.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import platform
import time

import torch
import transformers

from specdec import speculative
from specdec.autoregressive import autoregressive_generate
from specdec.metrics import GenerationResult, acceptance_by_position
from specdec.models import chat_prompt_ids, check_same_vocab, load_model, load_tokenizer
from specdec.sampling import eos_ids

from .prompts import PROMPTS

METHODS = ("ar", "spec", "hf_ar", "hf_spec")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    parser.add_argument("--draft", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--methods", default="ar,spec,hf_spec", help="comma-separated, from: " + ", ".join(METHODS))
    parser.add_argument("--gammas", default="2,4", help="comma-separated draft lengths for spec and hf_spec")
    parser.add_argument("--num-prompts", type=int, default=len(PROMPTS))
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (outputs are then checked against ar)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads; 0 keeps torch's default")
    parser.add_argument("--out", default="runs", help="directory for the JSON results")
    return parser.parse_args()


def hf_generate(target, prompt_ids, *, max_new_tokens, temperature, eos, pad, assistant=None, gamma=None):
    kwargs: dict = {"do_sample": False}
    if temperature > 0:
        kwargs = {"do_sample": True, "temperature": temperature, "top_k": 0, "top_p": 1.0}
    if assistant is not None:
        config = assistant.generation_config
        config.num_assistant_tokens = gamma
        config.num_assistant_tokens_schedule = "constant"
        config.assistant_confidence_threshold = 0.0  # 0 turns off stopping a draft early on low confidence
        kwargs["assistant_model"] = assistant
    start = time.perf_counter()
    out = target.generate(
        prompt_ids[None],
        attention_mask=torch.ones_like(prompt_ids)[None],
        max_new_tokens=max_new_tokens,
        eos_token_id=eos,
        pad_token_id=pad,
        **kwargs,
    )
    return GenerationResult(tokens=out[0, len(prompt_ids) :].tolist(), wall_time_s=time.perf_counter() - start)


def run(method, gamma, target, draft, prompt_ids, *, max_new_tokens, args, eos, pad, generator) -> GenerationResult:
    if method == "ar":
        return autoregressive_generate(
            target, prompt_ids, max_new_tokens=max_new_tokens, temperature=args.temperature,
            eos_token_id=eos, generator=generator,
        )
    if method == "spec":
        return speculative.speculative_generate(
            target, draft, prompt_ids, max_new_tokens=max_new_tokens, gamma=gamma,
            temperature=args.temperature, eos_token_id=eos, generator=generator,
        )
    return hf_generate(
        target, prompt_ids, max_new_tokens=max_new_tokens, temperature=args.temperature, eos=eos, pad=pad,
        assistant=draft if method == "hf_spec" else None, gamma=gamma,
    )


def label(method: str, gamma: int | None) -> str:
    return method if gamma is None else f"{method}(gamma={gamma})"


def summarize(records: list[dict], configs: list[tuple[str, int | None]], greedy: bool) -> list[dict]:
    reference = {r["prompt"]: r["tokens"] for r in records if r["method"] == "ar"}

    def select(method, gamma):
        return [r for r in records if r["method"] == method and r["gamma"] == gamma]

    def tokens_per_s(rs):
        return sum(len(r["tokens"]) for r in rs) / sum(r["wall_time_s"] for r in rs)

    speed = {config: tokens_per_s(select(*config)) for config in configs}
    rows = []
    for method, gamma in configs:
        rs = select(method, gamma)
        baseline = ("hf_ar", None) if method == "hf_spec" and ("hf_ar", None) in speed else ("ar", None)
        cycles = [n for r in rs for n in r["accepted_per_cycle"]]
        draft_s = sum(r["draft_time_s"] for r in rs)
        verify_s = sum(r["verify_time_s"] for r in rs)
        rows.append({
            "method": method,
            "gamma": gamma,
            "tokens": sum(len(r["tokens"]) for r in rs),
            "time_s": round(sum(r["wall_time_s"] for r in rs), 2),
            "tokens_per_s": round(speed[(method, gamma)], 2),
            "speedup": round(speed[(method, gamma)] / speed[baseline], 3),
            "speedup_vs": baseline[0],
            "tau": round(1 + sum(cycles) / len(cycles), 2) if cycles else None,
            "acceptance_by_position": (
                [round(a, 2) for a in acceptance_by_position(cycles, gamma)] if cycles and gamma else None
            ),
            "draft_time_share": round(draft_s / (draft_s + verify_s), 3) if cycles else None,
            "same_output_as_ar": f"{sum(r['tokens'] == reference[r['prompt']] for r in rs)}/{len(rs)}" if greedy else None,
            "tau_by_category": {
                cat: round(1 + sum(c) / len(c), 2)
                for cat in sorted({r["category"] for r in rs})
                if (c := [n for r in rs if r["category"] == cat for n in r["accepted_per_cycle"]])
            } or None,
        })
    return rows


def markdown(rows: list[dict]) -> str:
    dash = "-"
    lines = [
        "| method | gamma | tokens/s | speedup | tau | acceptance by draft position | draft time | same output as ar |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        cells = [
            r["method"],
            str(r["gamma"]) if r["gamma"] is not None else dash,
            f"{r['tokens_per_s']:.2f}",
            "1.00x" if r["method"] == "ar" else f"{r['speedup']:.2f}x vs {r['speedup_vs']}",
            f"{r['tau']:.2f}" if r["tau"] is not None else dash,
            " ".join(f"{a:.2f}" for a in r["acceptance_by_position"]) if r["acceptance_by_position"] else dash,
            f"{r['draft_time_share']:.0%}" if r["draft_time_share"] is not None else dash,
            r["same_output_as_ar"] or dash,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    for r in rows:
        if r["tau_by_category"]:
            per_cat = ", ".join(f"{cat} {tau:.2f}" for cat, tau in r["tau_by_category"].items())
            lines.append(f"\ntau by category, {label(r['method'], r['gamma'])}: {per_cat}")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    methods = ["ar"] + [m for m in args.methods.split(",") if m and m != "ar"]
    if unknown := set(methods) - set(METHODS):
        raise SystemExit(f"unknown methods {sorted(unknown)}; choose from {', '.join(METHODS)}")
    gammas = [int(g) for g in args.gammas.split(",")]

    print(f"Loading {args.target} (target) and {args.draft} (drafter) in {args.dtype} ...", flush=True)
    tokenizer = load_tokenizer(args.target)
    check_same_vocab(tokenizer, load_tokenizer(args.draft))
    dtype = getattr(torch, args.dtype)
    target, draft = load_model(args.target, dtype), load_model(args.draft, dtype)
    eos = target.generation_config.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else min(eos_ids(eos))
    prompts = PROMPTS[: args.num_prompts]
    prompt_ids = [chat_prompt_ids(tokenizer, p["text"]) for p in prompts]
    configs: list[tuple[str, int | None]] = [(m, None) for m in methods if m in ("ar", "hf_ar")]
    configs += [(m, g) for m in methods if m in ("spec", "hf_spec") for g in gammas]
    generator = torch.Generator().manual_seed(args.seed)
    torch.manual_seed(args.seed)  # Hugging Face sampling uses the global generator
    common = dict(args=args, eos=eos, pad=pad, generator=generator)

    if ("spec", gammas[0]) in configs:
        try:
            run("spec", gammas[0], target, draft, prompt_ids[0], max_new_tokens=2, **common)
        except NotImplementedError:
            print("Skipping spec: specdec/speculative.py isn't implemented yet.", flush=True)
            configs = [c for c in configs if c[0] != "spec"]
    for method, gamma in configs:  # warm-up: first calls pay for lazy initialisation
        run(method, gamma, target, draft, prompt_ids[0], max_new_tokens=4, **common)

    records = []
    for i, (prompt, ids) in enumerate(zip(prompts, prompt_ids)):
        cells = []
        for method, gamma in configs:
            result = run(method, gamma, target, draft, ids, max_new_tokens=args.max_new_tokens, **common)
            records.append({
                "prompt": i,
                "category": prompt["category"],
                "method": method,
                "gamma": gamma,
                "prompt_tokens": len(ids),
                "tokens": result.tokens,
                "wall_time_s": result.wall_time_s,
                "accepted_per_cycle": result.accepted_per_cycle,
                "draft_time_s": result.draft_time_s,
                "verify_time_s": result.verify_time_s,
            })
            cells.append(f"{label(method, gamma)} {result.tokens_per_s:.1f}")
        print(f"[{i + 1}/{len(prompts)}] {prompt['category']:<7} tokens/s: " + ", ".join(cells), flush=True)

    rows = summarize(records, configs, greedy=args.temperature == 0)
    print("\n" + markdown(rows))
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"bench-{dt.datetime.now():%Y%m%d-%H%M%S}.json"
    config = {
        **vars(args),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "threads_used": torch.get_num_threads(),
        "processor": platform.processor(),
        "platform": platform.platform(),
    }
    path.write_text(json.dumps({"config": config, "summary": rows, "records": records}, indent=1), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
