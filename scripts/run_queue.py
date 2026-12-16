"""Run many training configs concurrently on one GPU, N at a time.

    python scripts/run_queue.py --parallel 4 configs/lr_sweep/*.yaml
Run this itself inside tmux (scripts/queue.sh does that). Every job gets --resume, so re-running the
same queue after a crash continues unfinished runs from their latest checkpoint; finished runs
(runs/<id>/DONE exists) are skipped.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--parallel", type=int, default=2)
    args = ap.parse_args()

    pending = []
    for c in args.configs:
        rid = yaml.safe_load(Path(c).read_text())["run_id"]
        if (ROOT / "runs" / rid / "DONE").exists():
            print(f"skip {rid} (done)", flush=True)
        else:
            pending.append((c, rid))

    running: list[tuple[subprocess.Popen, str, object]] = []
    failed = []
    while pending or running:
        while pending and len(running) < args.parallel:
            c, rid = pending.pop(0)
            (ROOT / "runs" / rid).mkdir(parents=True, exist_ok=True)
            log = open(ROOT / "runs" / rid / "train.log", "a")
            p = subprocess.Popen([sys.executable, "-u", "-m", "src.train", "--config", c, "--resume"],
                                 cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            running.append((p, rid, log))
            print(f"{time.strftime('%H:%M:%S')} start {rid} (pid {p.pid})", flush=True)
        time.sleep(10)
        for item in list(running):
            p, rid, log = item
            if p.poll() is not None:
                log.close()
                running.remove(item)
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
