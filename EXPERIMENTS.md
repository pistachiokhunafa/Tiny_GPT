# Experiments

One row per run. Status: planned / running / done / failed. Metrics are measured values only; `TBD` until measured.

| Run id | Phase | Config | Git hash | GPU | Seed | Status | Headline metric | W&B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p1-tokenizer | 1 | configs/tokenizer.yaml | 9f2f9e2 (code as run) | none (CPU, Apple M2) | 0 | done | val bytes/token 3.9506 (HF 3.9506); train 486,015,483 tok, val 4,886,647 tok | n/a (CSV/log) |
| xl_baseline | 2 (+3: XL main) | configs/model_xl.yaml | ffe2e68 | NVIDIA L4 | 0 | done | final val loss 1.4467; 272,037 tok/s (solo median); peak mem 4.907 GB | offline (runs/xl_baseline) |
