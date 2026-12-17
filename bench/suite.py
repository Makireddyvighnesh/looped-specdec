"""Load a looped model once, then run the agreement and speed benchmarks on it.

Loading Inkling-2-Mini takes minutes (its 20 GB checkpoint is expanded to 53 GB of bf16), so a
GPU job loads it once. Each benchmark gets its own arguments, as one quoted string.

Usage:
    python -m bench.suite --model inkling \\
        --agreement "--hf-check --out runs/agreement_inkling.json" \\
        --speed "--methods hf,plain,loopspec_d1 --num-prompts 2 --out runs/loopspec_inkling.json"
"""

from __future__ import annotations

import argparse
import shlex
import time

import torch

from bench import loop_agreement, run_loopspec
from bench.looped_models import MODELS, load_looped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--agreement", default=None, help="arguments for bench.loop_agreement (skipped if absent)")
    ap.add_argument("--speed", default=None, help="arguments for bench.run_loopspec (skipped if absent)")
    args = ap.parse_args()

    t = time.perf_counter()
    loaded = load_looped(args.model, dtype=getattr(torch, args.dtype), device=args.device)
    print(f"loaded {loaded.repo} in {time.perf_counter() - t:.0f}s", flush=True)
    if torch.cuda.is_available():
        print(f"GPU memory in use: {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    common = ["--model", args.model, "--device", args.device, "--dtype", args.dtype]
    if args.agreement is not None:
        loop_agreement.main(shlex.split(args.agreement) + common, loaded=loaded)
    if args.speed is not None:
        run_loopspec.main(shlex.split(args.speed) + common, loaded=loaded)


if __name__ == "__main__":
    main()
