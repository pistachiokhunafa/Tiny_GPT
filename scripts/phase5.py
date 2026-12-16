"""Unattended Phase 5: wait for the final XL model, calibrate L1 lambdas, train all SAEs on one stream, evaluate.

    python -u scripts/phase5.py
Steps (each skipped if already done, so the script can be re-run after a crash):
  1. wait for results/lr_choice.json and the XL main run (xl_baseline if the sweep picked 2e-3, else main_xl)
  2. L1 calibration: 8 lambdas, 10M tokens each (shared stream) -> lambdas for target L0 {10, 30, 70, 150}
  3. main: 4 L1 + TopK k in {16, 32, 64, 128} (+ one BatchTopK k=32, the bonus SAE), 100M tokens, shared stream
  4. eval on the held-out train slice -> results/sae_sweep.csv, results/sae_l0_vs_ce.png
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(ROOT / "runs" / "phase5.log", "a") as f:
        f.write(line + "\n")


def run(args: list[str], retries: int = 2) -> None:
    """Run a step; on failure retry (training steps use --resume, so they continue from the last checkpoint)."""
    for attempt in range(retries + 1):
        log(f"run (attempt {attempt + 1}): " + " ".join(args))
        rc = subprocess.call([sys.executable, "-u", *args], cwd=ROOT,
                             env={**__import__("os").environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        if rc == 0:
            return
        log(f"step failed with exit {rc}")
        time.sleep(30)
    log("STOP: step failed after retries")
    sys.exit(1)


def xl_run_id() -> str:
    choice = ROOT / "results" / "lr_choice.json"
    while not choice.exists():
        time.sleep(60)
    lr = json.loads(choice.read_text())["lr_used"]["xl"]
    return "xl_baseline" if math.isclose(lr, 2e-3) else "main_xl"


def write_cfg(path: Path, run_id: str, lm_ckpt: str, saes: list[dict], total_tokens: int, ckpt_every: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({
        "run_id": run_id, "lm_ckpt": lm_ckpt, "layer": 4, "saes": saes, "total_tokens": total_tokens,
        "batch_tokens": 4096, "lr": 3e-4, "warmup_steps": 1000 if total_tokens > 20_000_000 else 200,
        "decay_frac": 0.2, "l1_warmup_frac": 0.05, "buffer_tokens": 1_000_000, "lm_batch": 64, "ctx_len": 256,
        "holdout_frac": 0.025, "norm_sample_tokens": 200_000, "log_every": 200, "ckpt_every": ckpt_every, "seed": 0,
    }, sort_keys=False))


def main():
    xl = xl_run_id()
    log(f"XL model run: {xl}; waiting for it and for the whole Phase 3 autopilot to finish (GPU memory)")
    ap_log = ROOT / "runs" / "autopilot.log"
    while not (ROOT / "runs" / xl / "DONE").exists() or "autopilot finished" not in (ap_log.read_text() if ap_log.exists() else ""):
        time.sleep(60)
    lm_ckpt = f"checkpoints/{xl}/ckpt_latest.pt"
    log(f"XL done; LM checkpoint {lm_ckpt}")

    # XXL (approved by Vishal after the sweep) trains alongside the SAEs; its memory is outside the SAE process
    xxl_proc = None
    if (ROOT / "configs" / "main" / "main_xxl.yaml").exists() and not (ROOT / "runs" / "main_xxl" / "DONE").exists():
        log("starting XXL main run alongside the SAEs")
        xxl_proc = subprocess.Popen([sys.executable, "-u", "scripts/run_queue.py", "--parallel", "1",
                                     "configs/main/main_xxl.yaml"], cwd=ROOT,
                                    stdout=open(ROOT / "runs" / "queue_xxl.log", "a"), stderr=subprocess.STDOUT)

    # Phase 3 + 4 analyses first (minutes); failures are logged but do not block the SAEs
    for step in (["-m", "src.analysis.scaling"],
                 ["-m", "src.analysis.induction", "--runs", f"xl={xl}", "xs=main_xs", "l=main_l", "--main", "xl"]):
        log("analysis: " + " ".join(step))
        rc = subprocess.call([sys.executable, "-u", *step], cwd=ROOT,
                             stdout=open(ROOT / "runs" / "analysis.log", "a"), stderr=subprocess.STDOUT)
        log(f"analysis exit {rc}")

    from src.sae.train_sae import choose_l1_lambdas
    lambdas = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    cal = ROOT / "configs" / "sae" / "l1_calibrate.yaml"
    if not (ROOT / "runs" / "sae_l1_calibrate" / "DONE").exists():
        write_cfg(cal, "sae_l1_calibrate", lm_ckpt,
                  [{"name": f"l1_lam{l:g}", "kind": "l1", "l1_coeff": l, "n_latents": 6144} for l in lambdas],
                  10_000_000, 500)
        run(["-m", "src.sae.train_sae", "--config", str(cal.relative_to(ROOT)), "--resume"])
        (ROOT / "runs" / "sae_l1_calibrate" / "DONE").touch()
    chosen = choose_l1_lambdas("sae_l1_calibrate")
    log(f"L1 lambdas for target L0: {chosen}")

    main_cfg = ROOT / "configs" / "sae" / "main.yaml"
    if not (ROOT / "runs" / "sae_main" / "DONE").exists():
        saes = [{"name": f"l1_L0target{t}", "kind": "l1", "l1_coeff": round(lam, 6), "n_latents": 6144}
                for t, lam in chosen.items()]
        saes += [{"name": f"topk_k{k}", "kind": "topk", "k": k, "n_latents": 6144} for k in (16, 32, 64, 128)]
        saes += [{"name": "batchtopk_k32", "kind": "batchtopk", "k": 32, "n_latents": 6144}]
        write_cfg(main_cfg, "sae_main", lm_ckpt, saes, 100_000_000, 2000)
        run(["-m", "src.sae.train_sae", "--config", str(main_cfg.relative_to(ROOT)), "--resume"])
        (ROOT / "runs" / "sae_main" / "DONE").touch()

    run(["-m", "src.sae.eval_sae", "--run", "sae_main"])
    run(["-m", "src.sae.features", "--run", "sae_main", "--sae", "topk_k32"])
    log("phase 5 training + eval finished")

    if xxl_proc is not None:
        for attempt in range(3):
            rc = xxl_proc.wait()
            log(f"XXL queue exit {rc} (attempt {attempt + 1})")
            if (ROOT / "runs" / "main_xxl" / "DONE").exists():
                break
            xxl_proc = subprocess.Popen([sys.executable, "-u", "scripts/run_queue.py", "--parallel", "1",
                                         "configs/main/main_xxl.yaml"], cwd=ROOT,
                                        stdout=open(ROOT / "runs" / "queue_xxl.log", "a"), stderr=subprocess.STDOUT)
        log("re-running the scaling fit with XXL")
        rc = subprocess.call([sys.executable, "-u", "-m", "src.analysis.scaling"], cwd=ROOT,
                             stdout=open(ROOT / "runs" / "analysis.log", "a"), stderr=subprocess.STDOUT)
        log(f"scaling (with XXL) exit {rc}")
    log("ALL OVERNIGHT GPU WORK FINISHED")


if __name__ == "__main__":
    main()
