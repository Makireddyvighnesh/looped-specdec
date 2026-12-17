"""Run commands from this repo on a Hugging Face Jobs GPU, then collect what they wrote.

The job downloads this repository at the current commit from GitHub, so push first. It
installs the pinned transformers on top of a PyTorch image and runs each --cmd from the repo
root, in order. Every new or changed file under runs/ is printed into the job log (gzip +
base64) within 30 s of being written, and again after each command. This script waits for the
job, reads the log, and writes the latest version of each file, plus the log itself, to
runs/hf/<name>/. So results survive a later failure or the timeout.

The job stops at --timeout whatever happens, so the cost is capped at timeout x hourly price
(`hf jobs hardware` lists prices; rtx-pro-6000 is $2.75/h). Give commands repo-relative paths
(runs/...).

Needs a token that may run Jobs (the "Jobs" permission of a fine-grained token): pass
--token-file, or set HF_TOKEN. The same token goes to the job as a secret, for downloads.

Usage:
    python jobs/hf_job.py --name inkling --flavor rtx-pro-6000 --timeout 40m \\
        --cmd "python -m bench.loop_agreement --model inkling --out runs/agreement_inkling.json"
    python jobs/hf_job.py --name inkling --collect <job id>     # fetch a finished job's results again
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime"  # torch matches pyproject.toml; CUDA 13 runs on Blackwell
BEGIN, END = "=====RESULT-BEGIN", "=====RESULT-END"

RUNNER = r'''
import base64, gzip, io, os, subprocess, sys, tarfile, threading, time, urllib.request

BEGIN, END = {begin!r}, {end!r}
lock = threading.Lock()  # one writer at a time, so result blocks never interleave with output

def say(line):
    with lock:
        print(line, flush=True)

def sh(cmd):
    say("$ " + cmd)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in p.stdout:
        say(line.rstrip("\n"))
    return p.wait()

def dump(seen):
    """Print every new or changed file under runs/ into the log."""
    with lock:
        for dirpath, _, files in os.walk("runs"):
            for f in sorted(files):
                path = os.path.join(dirpath, f)
                stamp = os.path.getmtime(path)
                if seen.get(path) == stamp:
                    continue
                seen[path] = stamp
                data = base64.b64encode(gzip.compress(open(path, "rb").read())).decode()
                print(f"{{BEGIN}} {{path}}")
                for i in range(0, len(data), 1000):
                    print(data[i : i + 1000])
                print(END, flush=True)

def watch(seen, stop):
    """Results reach the log within 30 s of being written, even if the job is then stopped."""
    while not stop.wait(30):
        dump(seen)

t0 = time.time()
sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
if sh("pip install -q --root-user-action=ignore --break-system-packages transformers=={transformers} accelerate"):
    sys.exit("pip install failed")
print(f"setup done after {{time.time() - t0:.0f}}s", flush=True)
tar = urllib.request.urlopen("{tarball}").read()
tarfile.open(fileobj=io.BytesIO(tar)).extractall("/src", filter="data")
os.chdir(os.path.join("/src", os.listdir("/src")[0]))
os.makedirs("runs", exist_ok=True)
# Files already in the repo are not results.
seen = {{os.path.join(d, f): os.path.getmtime(os.path.join(d, f)) for d, _, fs in os.walk("runs") for f in fs}}
status, stop = 0, threading.Event()
threading.Thread(target=watch, args=(seen, stop), daemon=True).start()
for cmd in {commands!r}:
    t = time.time()
    code = sh(cmd)
    say(f"exit {{code}} after {{time.time() - t:.0f}}s (job time {{time.time() - t0:.0f}}s)")
    dump(seen)
    status = status or code
stop.set()
sys.stdout.flush()
os._exit(status)  # a plain exit once left the job running (and billed) for minutes
'''


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def hf(*args: str, token: str, check: bool = True) -> str:
    # UTF-8, or the CLI dies printing progress bars into a pipe on Windows (cp1252).
    env = {**os.environ, "HF_TOKEN": token, "MSYS_NO_PATHCONV": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    out = subprocess.run(["hf", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    if check and out.returncode != 0:
        sys.exit(f"hf {' '.join(args[:3])} ... failed:\n{out.stdout}{out.stderr}")
    return out.stdout


def extract(log: str, dest: Path) -> list[Path]:
    """Write the files the runner printed into the log."""
    written = []
    for m in re.finditer(rf"^{BEGIN} (\S+)\n(.*?)^{END}", log, flags=re.M | re.S):
        rel, body = m.group(1), "".join(m.group(2).split())
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.decompress(base64.b64decode(body)))
        written.append(path)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="short job name, e.g. inkling")
    ap.add_argument("--cmd", action="append", help="command to run in the repo root (repeatable)")
    ap.add_argument("--collect", metavar="JOB_ID", help="don't launch: fetch this job's log and results")
    ap.add_argument("--flavor", default="rtx-pro-6000")
    ap.add_argument("--timeout", default="40m", help="the job is stopped after this (caps the cost)")
    ap.add_argument("--scheduling-timeout", default="30m", help="give up if no GPU is free by then")
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--transformers", default="5.27.1", help="version installed in the job")
    ap.add_argument("--token-file", default=None, help="file holding an HF token with the Jobs permission")
    ap.add_argument("--poll", type=int, default=30, help="seconds between status checks")
    args = ap.parse_args()
    token = Path(args.token_file).expanduser().read_text().strip() if args.token_file else os.environ.get("HF_TOKEN", "")
    if not token:
        sys.exit("give --token-file or set HF_TOKEN")
    if args.collect:
        collect(args.collect, args.name, token)
        return
    if not args.cmd:
        sys.exit("give at least one --cmd")

    commit = git("rev-parse", "HEAD")
    git("fetch", "-q", "origin")
    if not git("branch", "-r", "--contains", commit):
        sys.exit(f"commit {commit[:8]} isn't on GitHub yet: push it first")
    if git("status", "--porcelain", "--untracked-files=no"):
        print("note: uncommitted changes are not part of the run")
    repo = git("remote", "get-url", "origin").removesuffix(".git")
    if repo.startswith("git@github.com:"):
        repo = "https://github.com/" + repo.split(":", 1)[1]
    tarball = f"{repo}/archive/{commit}.tar.gz"

    runner = RUNNER.format(begin=BEGIN, end=END, transformers=args.transformers, tarball=tarball, commands=args.cmd)
    encoded = base64.b64encode(runner.encode()).decode()
    launch = [
        "jobs", "run", "--detach", "--format", "json",
        "--name", f"looped-specdec-{args.name}",
        "--flavor", args.flavor,
        "--timeout", args.timeout,
        "--scheduling-timeout", args.scheduling_timeout,
        "--secrets", "HF_TOKEN",
        "--env", "HF_XET_HIGH_PERFORMANCE=1",
        "--env", "PYTHONUNBUFFERED=1",
        args.image,
        "python", "-c", f"import base64; exec(base64.b64decode('{encoded}'))",
    ]  # fmt: skip
    out = hf(*launch, token=token)
    try:
        job_id = json.loads(out)["id"]
    except (json.JSONDecodeError, KeyError, TypeError):
        job_id = out.strip().split()[-1]
    print(f"job {job_id} on {args.flavor}, commit {commit[:8]}, timeout {args.timeout}", flush=True)

    start, last = time.time(), None
    while True:
        info = json.loads(hf("jobs", "inspect", job_id, "--format", "json", token=token))
        info = info[0] if isinstance(info, list) else info
        stage = (info.get("status") or {}).get("stage", "?")
        if stage != last:
            print(f"[{(time.time() - start) / 60:5.1f} min] {stage}", flush=True)
            last = stage
        if stage in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
            break
        time.sleep(args.poll)
    print(f"job ended: {stage}")
    collect(job_id, args.name, token)


def collect(job_id: str, name: str, token: str) -> None:
    log = hf("jobs", "logs", job_id, token=token, check=False)
    dest = ROOT / "runs" / "hf" / name
    dest.mkdir(parents=True, exist_ok=True)
    # The log without the result blocks, and without progress-bar redraws.
    text = re.sub(rf"^{BEGIN}.*?^{END}\n?", "", log.replace("\r", "\n"), flags=re.M | re.S)
    (dest / "job.log").write_text("\n".join(line for line in text.splitlines() if line.strip()) + "\n", encoding="utf-8")
    files = extract(log, dest)
    print(f"{len(files)} result file(s) and the log in {dest}")
    for f in files:
        print("  ", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
