"""Phase 1: download TinyStories, train the BPE tokenizer, write uint16 token memmaps.

Usage:
    python -m src.data.prepare --config configs/tokenizer.yaml --stage all
Stages: tokenizer (train ours + HF reference, compare compression), encode (write .bin files), all.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.utils import ROOT, git_hash, load_config

os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))  # keep the cache on the project drive

from src.tokenizer.bpe import EOT, BPETokenizer  # noqa: E402


@dataclasses.dataclass
class TokenizerConfig:
    dataset: str = "roneneldan/TinyStories"
    vocab_size: int = 4096
    train_bytes: int = 40_000_000   # size of the training-text slice used to learn merges
    seed: int = 0
    out_dir: str = "checkpoints/tokenizer"
    data_dir: str = "data"
    num_workers: int = 8
    batch_stories: int = 2000


def load_splits(cfg: TokenizerConfig):
    from datasets import load_dataset
    ds = load_dataset(cfg.dataset)
    return ds["train"]["text"], ds["validation"]["text"]


def tokenizer_slice(train_texts, cfg: TokenizerConfig) -> list[str]:
    """Seeded random stories from the TRAIN split until `train_bytes` UTF-8 bytes are collected."""
    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(train_texts))
    out, total = [], 0
    for i in order:
        t = train_texts[int(i)]
        out.append(t)
        total += len(t.encode("utf-8"))
        if total >= cfg.train_bytes:
            break
    return out


def bytes_per_token(texts, encode) -> float:
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    n_tok = sum(len(encode(t)) for t in texts)
    return n_bytes / n_tok


def train_hf_reference(slice_texts, vocab_size: int):
    """Reference only: Hugging Face byte-level BPE trained on the same slice with the same vocab."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=[EOT],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tok.train_from_iterator(slice_texts, trainer=trainer)
    return tok


def hf_vocab_bytes(hf) -> set[bytes]:
    """Decode HF byte-level vocab strings (GPT-2 byte-to-unicode map) back to raw bytes."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    to_byte = {chr(c): b for b, c in zip(bs, cs)}
    return {bytes(to_byte[ch] for ch in t) for t in hf.get_vocab() if t != EOT}


# ---------------------------------------------------------------- parallel encode
_TOK: BPETokenizer | None = None


def _init_worker(path: str) -> None:
    global _TOK
    _TOK = BPETokenizer.load(path)


def _encode_batch(texts: list[str]) -> np.ndarray:
    eot = _TOK.eot_id
    ids: list[int] = []
    for t in texts:
        ids.append(eot)              # <|endoftext|> separates stories
        ids.extend(_TOK.encode_ordinary(t))
    return np.asarray(ids, dtype=np.uint16)


def encode_to_bin(texts, tok_path: Path, out_path: Path, cfg: TokenizerConfig) -> int:
    batches = [texts[i:i + cfg.batch_stories] for i in range(0, len(texts), cfg.batch_stories)]
    tmp = out_path.with_suffix(".bin.tmp")
    n = 0
    t0 = time.time()
    with open(tmp, "wb") as f, Pool(cfg.num_workers, initializer=_init_worker, initargs=(str(tok_path),)) as pool:
        for k, arr in enumerate(pool.imap(_encode_batch, batches)):  # imap keeps story order
            arr.tofile(f)
            n += len(arr)
            if k % 50 == 0:
                print(f"  {out_path.name}: batch {k + 1}/{len(batches)}, {n:,} tokens, {time.time() - t0:.0f}s", flush=True)
    tmp.replace(out_path)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tokenizer.yaml")
    ap.add_argument("--stage", choices=["tokenizer", "encode", "all"], default="all")
    args = ap.parse_args()
    cfg = load_config(ROOT / args.config, TokenizerConfig)

    out_dir, data_dir = ROOT / cfg.out_dir, ROOT / cfg.data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "bpe.json"
    results_path = ROOT / "results" / "tokenizer.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}

    print("loading dataset...", flush=True)
    train_texts, val_texts = load_splits(cfg)
    print(f"train stories {len(train_texts):,}, val stories {len(val_texts):,}", flush=True)

    if args.stage in ("tokenizer", "all"):
        sl = tokenizer_slice(train_texts, cfg)
        sl_bytes = sum(len(t.encode("utf-8")) for t in sl)
        t0 = time.time()
        tok = BPETokenizer.train(sl, cfg.vocab_size, verbose=True)
        train_secs = time.time() - t0
        assert tok.vocab_size == cfg.vocab_size, tok.vocab_size
        tok.save(tok_path)
        print(f"trained ours in {train_secs:.0f}s", flush=True)

        hf = train_hf_reference(sl, cfg.vocab_size)
        hf.save(str(out_dir / "hf_reference.json"))

        # compression measured on the official validation split (measurement only, no tuning)
        ours_bpt = bytes_per_token(val_texts, tok.encode_ordinary)
        hf_bpt = bytes_per_token(val_texts, lambda t: hf.encode(t).ids)
        results.update({
            "git_hash": git_hash(),
            "config": dataclasses.asdict(cfg),
            "slice_stories": len(sl),
            "slice_bytes": sl_bytes,
            "vocab_size": tok.vocab_size,
            "n_merges": len(tok.merges),
            "train_seconds": round(train_secs, 1),
            "val_bytes_per_token_ours": round(ours_bpt, 4),
            "val_bytes_per_token_hf": round(hf_bpt, 4),
            "compression_ratio_ours_over_hf": round(ours_bpt / hf_bpt, 4),
            "hf_vocab_size": hf.get_vocab_size(),
            "vocab_entries_shared_with_hf": len(hf_vocab_bytes(hf) & {v for i, v in tok.vocab.items() if i != tok.eot_id}),
            "first_merges": [tok.token_str(256 + i) for i in range(50)],
            "longest_tokens": sorted((tok.token_str(i) for i in range(256, 256 + len(tok.merges))),
                                     key=len, reverse=True)[:30],
        })
        results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"bytes/token on val: ours {ours_bpt:.4f}, HF {hf_bpt:.4f}", flush=True)

    if args.stage in ("encode", "all"):
        tok = BPETokenizer.load(tok_path)
        n_val = encode_to_bin(val_texts, tok_path, data_dir / "val.bin", cfg)
        n_train = encode_to_bin(train_texts, tok_path, data_dir / "train.bin", cfg)
        meta = {
            "vocab_size": tok.vocab_size,
            "eot_id": tok.eot_id,
            "dtype": "uint16",
            "train_tokens": n_train,
            "val_tokens": n_val,
            "train_stories": len(train_texts),
            "val_stories": len(val_texts),
            "train_bytes_per_token": sum(len(t.encode("utf-8")) for t in train_texts) / (n_train - len(train_texts)),
            "val_bytes_per_token": sum(len(t.encode("utf-8")) for t in val_texts) / (n_val - len(val_texts)),
            "tokenizer": str(tok_path.relative_to(ROOT)),
        }
        (data_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        results.update({"train_tokens": n_train, "val_tokens": n_val})
        results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
