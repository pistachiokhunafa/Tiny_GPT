# Experiments

One row per run. Status: planned / running / done / failed. Metrics are measured values only; `TBD` until measured.

| Run id | Phase | Config | Git hash | GPU | Seed | Status | Headline metric | W&B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p1-tokenizer | 1 | configs/tokenizer.yaml | 9f2f9e2 (code as run) | none (CPU, Apple M2) | 0 | done | val bytes/token 3.9506 (HF 3.9506); train 486,015,483 tok, val 4,886,647 tok | n/a (CSV/log) |
| xl_baseline | 2 (+3: XL main) | configs/model_xl.yaml | ffe2e68 | NVIDIA L4 | 0 | done | final val loss 1.4467; 272,037 tok/s (solo median); peak mem 4.907 GB | offline (runs/xl_baseline) |
| main_xs | 3 main | configs/main/main_xs.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 2.01367 (lr 0.004) |
| main_xs_seed1 | 3 main | configs/main/main_xs_seed1.yaml | ffe2e68+fixes | NVIDIA L4 | 1 | done | final val loss 2.00998 (lr 0.004) |
| main_s | 3 main | configs/main/main_s.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 1.75696 (lr 0.00439) |
| main_m | 3 main | configs/main/main_m.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 1.63731 (lr 0.008) |
| main_l | 3 main | configs/main/main_l.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 1.5381 (lr 0.0035) |
| main_l_seed1 | 3 main | configs/main/main_l_seed1.yaml | ffe2e68+fixes | NVIDIA L4 | 1 | done | final val loss 1.53686 (lr 0.0035) |
| sweep_xs_lr1e-3 | 3 sweep | configs/lr_sweep/sweep_xs_lr1e-3.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 2.2919 (20% of a pass) |
| sweep_xs_lr2e-3 | 3 sweep | configs/lr_sweep/sweep_xs_lr2e-3.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 2.18693 (20% of a pass) |
| sweep_xs_lr4e-3 | 3 sweep | configs/lr_sweep/sweep_xs_lr4e-3.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 2.13351 (20% of a pass) |
| sweep_xs_lr8e-3 | 3 sweep | configs/lr_sweep/sweep_xs_lr8e-3.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 2.16504 (20% of a pass) |
| sweep_m_lr1e-3 | 3 sweep | configs/lr_sweep/sweep_m_lr1e-3.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 1.86875 (20% of a pass) |
| sweep_m_lr2e-3 | 3 sweep | configs/lr_sweep/sweep_m_lr2e-3.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 1.81507 (20% of a pass) |
| sweep_m_lr4e-3 | 3 sweep | configs/lr_sweep/sweep_m_lr4e-3.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 1.78641 (20% of a pass) |
| sweep_m_lr8e-3 | 3 sweep | configs/lr_sweep/sweep_m_lr8e-3.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 1.78613 (20% of a pass) |
| sweep_xl_lr1e-3 | 3 sweep | configs/lr_sweep/sweep_xl_lr1e-3.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 1.65275 (20% of a pass) |
| sweep_xl_lr2e-3 | 3 sweep | configs/lr_sweep/sweep_xl_lr2e-3.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 1.62901 (20% of a pass) |
| sweep_xl_lr4e-3 | 3 sweep | configs/lr_sweep/sweep_xl_lr4e-3.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 1.63184 (20% of a pass) |
| sweep_xl_lr8e-3 | 3 sweep | configs/lr_sweep/sweep_xl_lr8e-3.yaml | ffe2e68+fixes | NVIDIA L4 | 0 | done | final val loss 2.94483 (20% of a pass) |
| main_xxl | 3 main | configs/main/main_xxl.yaml | | NVIDIA L4 | 0 | running (paused at step 4000 for the SAEs) | TBD |
