"""Byte-level BPE tokenizer, written from scratch.

Vocabulary layout: ids 0..255 are raw bytes, 256..256+n_merges-1 are merges in
the order they were learned, and special tokens come last.

Training ties: when several pairs have the same count, the pair with the
smallest (id_a, id_b) tuple is merged first, so training is deterministic.
"""
from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import regex as re

# GPT-2 pre-tokenizer: contractions, letters, numbers, punctuation, whitespace.
GPT2_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
EOT = "<|endoftext|>"


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` (left to right) with `new_id`."""
    a, b = pair
    out: list[int] = []
    i, n = 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _special_regex(specials: Iterable[str]):
    specials = sorted(specials, key=len, reverse=True)
    if not specials:
        return None
    return re.compile("(" + "|".join(re.escape(s) for s in specials) + ")")


class BPETokenizer:
    def __init__(self, merges=None, special_tokens=(EOT,), pattern: str = GPT2_PATTERN):
        self.pattern = pattern
        self._re = re.compile(pattern)
        self.merges: list[tuple[int, int]] = [tuple(m) for m in (merges or [])]
        # pair -> id of the merged token; a lower id means an earlier (higher-priority) merge
        self.ranks: dict[tuple[int, int], int] = {p: 256 + i for i, p in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (a, b), idx in self.ranks.items():
            self.vocab[idx] = self.vocab[a] + self.vocab[b]
        base = 256 + len(self.merges)
        self.special_tokens: dict[str, int] = {s: base + i for i, s in enumerate(special_tokens)}
        for s, i in self.special_tokens.items():
            self.vocab[i] = s.encode("utf-8")
        self._special_re = _special_regex(self.special_tokens)
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def eot_id(self) -> int:
        return self.special_tokens[EOT]

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int, special_tokens=(EOT,),
              pattern: str = GPT2_PATTERN, verbose: bool = False) -> "BPETokenizer":
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError("vocab_size too small for 256 bytes + special tokens")
        rx = re.compile(pattern)
        sp = _special_regex(special_tokens)

        # 1. count pre-tokenized chunks (special tokens never take part in merges)
        chunk_counts: Counter[str] = Counter()
        for text in texts:
            parts = sp.split(text) if sp else [text]
            for part in parts:
                if part in special_tokens:
                    continue
                chunk_counts.update(rx.findall(part))

        words = [list(c.encode("utf-8")) for c in chunk_counts]
        freqs = list(chunk_counts.values())

        # 2. initial pair counts and an index from pair -> words containing it
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, (w, f) in enumerate(zip(words, freqs)):
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                where[p].add(wi)

        # max-heap via negated counts; stale entries are skipped lazily
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []
        while len(merges) < n_merges:
            best = None
            while heap:
                negc, p = heapq.heappop(heap)
                if pair_counts.get(p, 0) == -negc and negc < 0:
                    best = p
                    break
            if best is None:
                break  # nothing left to merge
            new_id = 256 + len(merges)
            best_count = pair_counts[best]
            merges.append(best)

            touched: set[tuple[int, int]] = set()
            for wi in where.pop(best):
                w, f = words[wi], freqs[wi]
                if len(w) < 2:
                    continue
                for q in zip(w, w[1:]):
                    pair_counts[q] -= f
                    touched.add(q)
                nw = merge_pair(w, best, new_id)
                words[wi] = nw
                for q in zip(nw, nw[1:]):
                    pair_counts[q] += f
                    where[q].add(wi)
                    touched.add(q)
            for q in touched:
                c = pair_counts.get(q, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, q))
                else:
                    pair_counts.pop(q, None)
                    where.pop(q, None)
            if verbose and len(merges) % 250 == 0:
                print(f"merge {len(merges)}/{n_merges}: {best} -> {new_id} (count {best_count})")

        return cls(merges=merges, special_tokens=special_tokens, pattern=pattern)

    # ------------------------------------------------------------------ encoding
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        ranks = self.ranks
        while len(ids) >= 2:
            best_rank = None
            best = None
            for p in zip(ids, ids[1:]):
                r = ranks.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best = r, p
            if best is None:
                break
            ids = merge_pair(ids, best, best_rank)
        self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode treating special-token strings as plain text."""
        out: list[int] = []
        for chunk in self._re.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text: str) -> list[int]:
        """Encode, mapping special-token strings to their ids."""
        if self._special_re is None:
            return self.encode_ordinary(text)
        out: list[int] = []
        for part in self._special_re.split(text):
            if not part:
                continue
            sid = self.special_tokens.get(part)
            if sid is not None:
                out.append(sid)
            else:
                out.extend(self.encode_ordinary(part))
        return out

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        return b"".join(self.vocab[int(i)] for i in ids)

    def decode(self, ids: Iterable[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def token_str(self, i: int) -> str:
        return self.vocab[i].decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        obj = {
            "type": "byte-level-bpe",
            "pattern": self.pattern,
            "special_tokens": list(self.special_tokens),
            "merges": [list(m) for m in self.merges],
        }
        path.write_text(json.dumps(obj))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        obj = json.loads(Path(path).read_text())
        assert obj["type"] == "byte-level-bpe"
        return cls(merges=obj["merges"], special_tokens=obj["special_tokens"], pattern=obj["pattern"])
