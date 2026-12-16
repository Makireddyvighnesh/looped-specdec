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

Usage (Nanbeige4.3-3B needs a GPU; see kaggle/launch.py):
    python -m bench.loop_agreement --out runs/agreement.json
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

from bench.prompts import PROMPTS
from specdec.looped import NANBEIGE_REPO, NANBEIGE_REVISION, LoopedLM, load_nanbeige
from specdec.models import chat_prompt_ids
from specdec.sampling import eos_ids, logits_to_probs


@torch.inference_mode()
def measure(lm: LoopedLM, prompt_ids: torch.Tensor, max_new_tokens: int, temperatures, eos) -> list[dict]:
    """Greedy decoding through every loop. For each generated token, records whether each early
    loop's argmax matches the final one, and the expected acceptance at each temperature."""
    caches = lm.new_caches()
    pos = len(prompt_ids)
    states = lm.prefill(prompt_ids, caches)  # last token's state after each loop
    rows = []
    for _ in range(max_new_tokens):
        logits = [lm.readout(h) for h in states]
        token = int(logits[-1].argmax())
        row = {"token": token, "agree": [int(x.argmax()) == token for x in logits[:-1]]}
        for t in temperatures:
            p_final = logits_to_probs(logits[-1], t)
            row[f"accept_T{t}"] = [float(torch.minimum(logits_to_probs(x, t), p_final).sum()) for x in logits[:-1]]
        rows.append(row)
        if token in eos:
            break
        h = lm.embed_token(token)
        states = []
        for r in range(lm.num_loops):
            h = lm.step([h], [pos], [r], caches)[0]
            states.append(h)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--temperatures", default="0.6,1.0", help="for expected sampling acceptance")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--out", default="runs/agreement.json")
    args = ap.parse_args()
    temperatures = [float(t) for t in args.temperatures.split(",") if t]

    t0 = time.perf_counter()
    model, tokenizer = load_nanbeige(dtype=getattr(torch, args.dtype), device=args.device)
    lm = LoopedLM(model)
    eos = eos_ids(model.config.eos_token_id)
    print(f"loaded {NANBEIGE_REPO} in {time.perf_counter() - t0:.0f}s: {lm.num_layers} layers x {lm.num_loops} loops")

    runs = []
    for prompt in PROMPTS[: args.num_prompts]:
        for mode in ("non_thinking", "thinking"):
            ids = chat_prompt_ids(tokenizer, prompt["text"], enable_thinking=(mode == "thinking"))
            t = time.perf_counter()
            rows = measure(lm, ids, args.max_new_tokens, temperatures, eos)
            agree = mean(row["agree"][0] for row in rows)
            print(f"{prompt['category']:8s} {mode:12s} {len(rows):4d} tokens  loop-1 agreement {agree:.2f}  ({time.perf_counter() - t:.0f}s)")
            runs.append({"category": prompt["category"], "mode": mode, "text": tokenizer.decode([r["token"] for r in rows]), "rows": rows})

    summary = summarize(runs, lm.num_loops, temperatures)
    print(json.dumps(summary["by_loop"], indent=2))
    record = {
        "config": {**vars(args), "model": NANBEIGE_REPO, "revision": NANBEIGE_REVISION},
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
