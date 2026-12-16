"""Run many training configs concurrently on one GPU, N at a time.

    python scripts/run_queue.py --parallel 4 configs/lr_sweep/*.yaml
Run this itself inside tmux (scripts/queue.sh does that). Every job gets --resume, so re-running the
same queue after a crash continues unfinished runs from their latest checkpoint; finished runs
(runs/<id>/DONE exists) are skipped.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# GPU memory per training process (GB) incl. CUDA context and the on-GPU copy of train.bin.
# XL measured at 6.07 GB on the L4 (2026-12-16); the rest are scaled conservatively.
MEM_GB = {128: 2.5, 160: 3.0, 192: 3.5, 256: 4.5, 384: 6.5, 512: 12.0}


def mem_estimate(cfg_path: str) -> float:
    d = yaml.safe_load(Path(cfg_path).read_text())["model"]["d_model"]
    return MEM_GB.get(d, 8.0)


def running_elsewhere(rid: str) -> bool:
    """True if another queue process is training this run right now (runs/<id>/RUNNING holds a live pid)."""
    lock = ROOT / "runs" / rid / "RUNNING"
    if not lock.exists():
        return False
    try:
        os.kill(int(lock.read_text().split()[0]), 0)
        return True
    except (ValueError, ProcessLookupError, PermissionError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--parallel", type=int, default=2, help="max concurrent jobs")
    ap.add_argument("--mem-budget", type=float, default=21.0, help="GB of GPU memory the jobs may use together")
    args = ap.parse_args()

    pending = []
    for c in args.configs:
        rid = yaml.safe_load(Path(c).read_text())["run_id"]
        if (ROOT / "runs" / rid / "DONE").exists():
            print(f"skip {rid} (done)", flush=True)
        else:
            pending.append((c, rid))

    running: list[tuple[subprocess.Popen, str, object, float]] = []
    failed = []
    while pending or running:
        while pending and len(running) < args.parallel:
            used = sum(m for *_, m in running)
            fit = [i for i, (c, _) in enumerate(pending) if used + mem_estimate(c) <= args.mem_budget]
            if not fit:
                break
            c, rid = pending.pop(fit[0])
            mem = mem_estimate(c)
            if running_elsewhere(rid):
                # another queue owns this run: wait for it, then skip if it finished
                print(f"{time.strftime('%H:%M:%S')} {rid} is running in another queue; waiting", flush=True)
                while running_elsewhere(rid):
                    time.sleep(30)
                if (ROOT / "runs" / rid / "DONE").exists():
                    print(f"{time.strftime('%H:%M:%S')} skip {rid} (finished elsewhere)", flush=True)
                    continue
            (ROOT / "runs" / rid).mkdir(parents=True, exist_ok=True)
            log = open(ROOT / "runs" / rid / "train.log", "a")
            env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
            p = subprocess.Popen([sys.executable, "-u", "-m", "src.train", "--config", c, "--resume"],
                                 cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
            (ROOT / "runs" / rid / "RUNNING").write_text(f"{p.pid}\n")
            running.append((p, rid, log, mem))
            print(f"{time.strftime('%H:%M:%S')} start {rid} (pid {p.pid}, ~{mem} GB)", flush=True)
        time.sleep(10)
        for item in list(running):
            p, rid, log, _ = item
            if p.poll() is not None:
                log.close()
                running.remove(item)
                (ROOT / "runs" / rid / "RUNNING").unlink(missing_ok=True)
                if p.returncode == 0:
                    (ROOT / "runs" / rid / "DONE").touch()
                    print(f"{time.strftime('%H:%M:%S')} done  {rid}", flush=True)
                else:
                    failed.append(rid)
                    print(f"{time.strftime('%H:%M:%S')} FAIL  {rid} (exit {p.returncode}), see runs/{rid}/train.log",
                          flush=True)
    print("queue finished; failed:", failed or "none", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
