"""Run a command from this repo on a free Kaggle GPU, then download what it wrote.

The Kaggle kernel (private) clones this repository at the current commit, so push first. It
installs the pinned transformers and runs the command from the repo root. Whatever the command
writes under runs/ comes back, together with the kernel log, in runs/kaggle/<name>/.

Give the command repo-relative paths (runs/...). Git Bash rewrites absolute POSIX paths such as
/kaggle/working/... into Windows paths before they reach this script.

Needs the Kaggle CLI, logged in (`kaggle auth login`, or a token in ~/.kaggle/access_token).
Free accounts get "GPU T4 x2" (NvidiaTeslaT4). A request for another GPU may silently fall back
to it, so check the first lines of the log.

Usage:
    python jobs/kaggle_job.py --user <kaggle-username> --name loop-agreement -- \
        python -m bench.loop_agreement --out runs/agreement.json
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RUNNER = """\
import os, shutil, subprocess

def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("pip install -q transformers=={transformers}")
sh("git clone -q {repo} /kaggle/working/src")
os.chdir("/kaggle/working/src")
sh("git checkout -q {commit}")
try:
    sh({command!r})
finally:
    # Keep only what the command wrote under runs/ as the kernel's output.
    if os.path.isdir("runs"):
        shutil.copytree("runs", "/kaggle/working/runs", dirs_exist_ok=True)
    os.chdir("/kaggle/working")
    shutil.rmtree("/kaggle/working/src", ignore_errors=True)
"""

DONE = ("complete", "error", "cancel")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def kaggle(*args: str, check: bool = True) -> str:
    out = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    if check and out.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{out.stdout}{out.stderr}")
    return out.stdout + out.stderr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", default=os.environ.get("KAGGLE_USERNAME"), help="your Kaggle username")
    ap.add_argument("--name", required=True, help="short job name, e.g. loop-agreement")
    ap.add_argument("--gpu", default="NvidiaTeslaT4", help="Kaggle machine shape (NvidiaTeslaT4 is GPU T4 x2)")
    ap.add_argument("--transformers", default="5.19.0", help="version installed on the kernel")
    ap.add_argument("--poll", type=int, default=30, help="seconds between status checks")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="-- then the command to run")
    args = ap.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not args.user:
        sys.exit("give --user (or set KAGGLE_USERNAME)")
    if not command:
        sys.exit("give the command to run after --")

    commit = git("rev-parse", "HEAD")
    git("fetch", "-q", "origin")
    if not git("branch", "-r", "--contains", commit):
        sys.exit(f"commit {commit[:8]} isn't on GitHub yet: push it first")
    if git("status", "--porcelain", "--untracked-files=no"):
        print("note: uncommitted changes are not part of the run")
    repo = git("remote", "get-url", "origin")
    if repo.startswith("git@github.com:"):
        repo = "https://github.com/" + repo.split(":", 1)[1]

    slug = f"looped-specdec-{args.name}"
    kernel = f"{args.user}/{slug}"
    with tempfile.TemporaryDirectory() as tmp:
        runner = RUNNER.format(transformers=args.transformers, repo=repo, commit=commit, command=shlex.join(command))
        (Path(tmp) / "run.py").write_text(runner, encoding="utf-8")
        meta = {
            "id": kernel,
            "title": slug,
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "machine_shape": args.gpu,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (Path(tmp) / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(kaggle("kernels", "push", "-p", tmp).strip())

    start = time.time()
    while True:
        status = kaggle("kernels", "status", kernel, check=False).strip()
        print(f"[{(time.time() - start) / 60:5.1f} min] {status}", flush=True)
        if any(word in status.lower() for word in DONE):
            break
        time.sleep(args.poll)

    dest = ROOT / "runs" / "kaggle" / args.name
    dest.mkdir(parents=True, exist_ok=True)
    print(kaggle("kernels", "output", kernel, "-p", str(dest)).strip())
    print(f"outputs in {dest}")


if __name__ == "__main__":
    main()
