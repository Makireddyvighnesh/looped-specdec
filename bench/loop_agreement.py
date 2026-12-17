"""How often does a looped model's early-loop prediction match its final one?

That is LoopSpec's draft acceptance rate. For a draft read out after loop r:
- greedy decoding keeps it when the argmax after loop r equals the argmax after the last loop;
- sampling at temperature T keeps it with probability sum_x min(p_r(x), p_R(x)) = 1 - TV(p_r, p_R).

The script decodes each prompt greedily through all loops and reads out a prediction after every
loop at every step. That measures agreement on the model's own output, which is what LoopSpec
sees. Each prompt runs in thinking and in non-thinking mode.

From the agreement a, it predicts LoopSpec's gain in loop steps, R / (a * d1 + (1 - a) * R).
That's an upper bound: it assumes a batched pass costs no more than a single-row one, and it
ignores the extra readouts.

With --hf-check (Inkling only), it also runs transformers' own forward pass over each finished
sequence with 1..R passes, and reports how often its argmax matches the adapter's readouts.

Usage (the real models need a GPU; see jobs/):
    python -m bench.loop_agreement --model nanbeige --out runs/agreement.json
    python -m bench.loop_agreement --model inkling --hf-check --out runs/agreement_inkling.json
    python -m bench.loop_agreement --num-prompts 2 --max-new-tokens 32      # quick check
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch
import transformers

from bench.looped_models import MODELS, MODES, load_looped
from bench.prompts import PROMPTS
from specdec.models import chat_prompt_ids
from specdec.sampling import logits_to_probs


@torch.inference_mode()
def measure(lm, prompt_ids: torch.Tensor, max_new_tokens: int, temperatures, eos) -> list[dict]:
    """Greedy decoding through every loop. For each generated token, records whether each early
    loop's argmax matches the final one, and the expected acceptance at each temperature."""
    caches = lm.new_caches()
    pos = len(prompt_ids)
    logits = lm.prefill_logits(prompt_ids, caches)  # last prompt token's logits after each loop
    rows = []
    for _ in range(max_new_tokens):
        argmax = [int(x.argmax()) for x in logits]
        token = argmax[-1]
        row = {"token": token, "argmax": argmax, "agree": [a == token for a in argmax[:-1]]}
        for t in temperatures:
            p_final = logits_to_probs(logits[-1], t)
            row[f"accept_T{t}"] = [float(torch.minimum(logits_to_probs(x, t), p_final).sum()) for x in logits[:-1]]
        rows.append(row)
        if token in eos:
            break
        h = lm.start(token, pos, caches)
        logits = []
        for r in range(lm.num_loops):
            h = lm.step([h], [pos], [r], caches)[0]
            logits.append(lm.readout([h], [pos], [r + 1], caches)[0])
        pos += 1
    return rows


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(runs: list[dict], num_loops: int, temperatures) -> dict:
    rows = [row for run in runs for row in run["rows"]]
    by_loop: dict[str, dict] = {}
    out = {"tokens": len(rows), "by_loop": by_loop}
    for r in range(1, num_loops):
        a = mean(row["agree"][r - 1] for row in rows)
        entry: dict[str, object] = {
            "greedy_agreement": a,
            "predicted_gain_bound_greedy": num_loops / (a * r + (1 - a) * num_loops),
        }
        for t in temperatures:
            entry[f"expected_acceptance_T{t}"] = mean(row[f"accept_T{t}"][r - 1] for row in rows)
        by_mode = {}
        for mode in ("thinking", "non_thinking"):
            sub = [row for run in runs if run["mode"] == mode for row in run["rows"]]
            by_mode[mode] = mean(row["agree"][r - 1] for row in sub)
        entry["greedy_agreement_by_mode"] = by_mode
        by_cat = {}
        for run in runs:
            by_cat.setdefault(run["category"], []).extend(row["agree"][r - 1] for row in run["rows"])
        entry["greedy_agreement_by_category"] = {k: mean(v) for k, v in by_cat.items()}
        by_loop[f"loop_{r}_of_{num_loops}"] = entry
    return out


@torch.inference_mode()
def hf_check(model, prompt_ids: torch.Tensor, rows: list[dict], num_loops: int) -> list[float]:
    """For each depth, the fraction of generated positions where transformers' own forward pass
    (run with that many passes) has the same argmax as the adapter's readout."""
    from specdec.inkling import reference_logits

    ids = torch.cat([prompt_ids, torch.tensor([row["token"] for row in rows[:-1]], dtype=prompt_ids.dtype)])
    first = len(prompt_ids) - 1  # this position predicts the first generated token
    out = []
    for d in range(1, num_loops + 1):
        ref = reference_logits(model, ids, d)[first:].argmax(-1).tolist()
        out.append(mean(a == row["argmax"][d - 1] for a, row in zip(ref, rows)))
    return out


def main(argv: list[str] | None = None, loaded=None) -> None:
    """`loaded`: a model from bench.looped_models.load_looped, to skip loading it again."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="nanbeige", choices=MODELS)
    ap.add_argument("--hf-check", action="store_true", help="compare with transformers' forward (inkling)")
    ap.add_argument("--deadline-min", type=float, default=None, help="start no new prompt after this")
    ap.add_argument("--num-prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--temperatures", default="0.6,1.0", help="for expected sampling acceptance")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--out", default="runs/agreement.json")
    args = ap.parse_args(argv)
    temperatures = [float(t) for t in args.temperatures.split(",") if t]

    t0 = time.perf_counter()
    m = loaded or load_looped(args.model, dtype=getattr(torch, args.dtype), device=args.device)
    lm, tokenizer = m.lm, m.tokenizer
    print(f"loaded {m.repo} in {time.perf_counter() - t0:.0f}s: {lm.num_loops} loops", flush=True)
    if args.hf_check and args.model != "inkling":
        raise SystemExit("--hf-check is implemented for inkling only")

    runs = []
    start = time.perf_counter()
    for prompt, mode in [(p, mode) for p in PROMPTS[: args.num_prompts] for mode in MODES]:
        if args.deadline_min is not None and time.perf_counter() - start > 60 * args.deadline_min:
            print(f"deadline reached after {len(runs)} runs, stopping early", flush=True)
            break
        ids = chat_prompt_ids(tokenizer, prompt["text"], **m.template_kwargs(mode))
        t = time.perf_counter()
        rows = measure(lm, ids, args.max_new_tokens, temperatures, m.eos)
        run = {"category": prompt["category"], "mode": mode, "prompt_tokens": len(ids), "seconds": time.perf_counter() - t}
        agree = " ".join(f"{mean(row['agree'][r] for row in rows):.2f}" for r in range(lm.num_loops - 1))
        line = f"{prompt['category']:8s} {mode:12s} {len(rows):4d} tokens  agreement by depth {agree}  ({run['seconds']:.0f}s)"
        if args.hf_check:
            run["hf_check"] = hf_check(m.model, ids, rows, lm.num_loops)
            line += "  hf argmax match " + " ".join(f"{x:.3f}" for x in run["hf_check"])
        print(line, flush=True)
        run.update(text=tokenizer.decode([r["token"] for r in rows]), rows=rows)
        runs.append(run)

    summary = summarize(runs, lm.num_loops, temperatures)
    if args.hf_check:
        checked = [run["hf_check"] for run in runs]
        summary["hf_argmax_match_by_depth"] = [mean(c[d] for c in checked) for d in range(lm.num_loops)]
    print(json.dumps({k: v for k, v in summary.items() if k != "tokens"}, indent=2))
    record = {
        "config": {**vars(args), "repo": m.repo, "revision": m.revision},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version()},
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "summary": summary,
        "runs": runs,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
