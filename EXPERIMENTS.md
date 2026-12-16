# Experiments

One row per run. Status: planned / running / done / failed. Metrics are measured values only; `TBD` until measured.

| Run id | Phase | Config | Git hash | GPU | Seed | Status | Headline metric | W&B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p1-tokenizer | 1 | configs/tokenizer.yaml | 1dd6233 (+ uncommitted fixes, see PR) | none (CPU, Apple M2) | 0 | done | val bytes/token 3.9506 (HF 3.9506); train 486,015,483 tok, val 4,886,647 tok | n/a (CSV/log) |
