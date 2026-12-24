# Environment

## Laptop (tests, tokenizer, data preparation)
- Apple M2, 8 CPU cores, 8 GB RAM, macOS; Python 3.12.5; torch 2.15.0 (CPU)

## GPU node (all training runs)
- 1x NVIDIA L4, 24 GB, on E2E Networks; bf16 autocast
- NVIDIA driver 570 (CUDA 12.8), so the node uses torch 2.11.0+cu128 (see `scripts/setup_node.sh`)
