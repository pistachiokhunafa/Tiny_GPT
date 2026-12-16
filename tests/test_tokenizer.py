import random
from collections import Counter
from pathlib import Path

import pytest
import regex as re

from src.tokenizer.bpe import EOT, GPT2_PATTERN, BPETokenizer, merge_pair

ROOT = Path(__file__).resolve().parents[1]
TRAINED = ROOT / "checkpoints" / "tokenizer" / "bpe.json"

UNICODE_CASES = [
    "Hello, world!",
    "Lily said, \"I'm happy!\" and she'll go.",
    "naïve café — résumé",
    "日本語のテキスト 中文 한국어",
    "emoji 🐶🐱👩‍👩‍👧 and flags 🇮🇳",
    "é combining accent",
    "tabs\tand\r\nwindows newlines\n\n\n  spaces   ",
    "",
    " ",
    f"one story.{EOT}Another story.",
    f"{EOT}{EOT}",
]

CORPUS = [
    "Once upon a time, there was a little girl named Lily. She loved to play outside.",
    "One day, Tim saw a big red ball. He said, \"Can I play?\" His mom said yes.",
    "The cat was sad because it lost its toy. Then the dog found the toy and was happy.",
] * 20


def naive_train(texts, n_merges):
    """Slow reference: recount every pair from scratch each step; same tie rule (smallest pair)."""
    rx = re.compile(GPT2_PATTERN)
    counts = Counter()
    for t in texts:
        counts.update(rx.findall(t))
    words = {tuple(c.encode()): f for c, f in counts.items()}
    words = [(list(w), f) for w, f in words.items()]
    merges = []
    for k in range(n_merges):
        pc = Counter()
        for w, f in words:
            for p in zip(w, w[1:]):
                pc[p] += f
        if not pc:
            break
        best = min(pc, key=lambda p: (-pc[p], p))
        merges.append(best)
        words = [(merge_pair(w, best, 256 + k), f) for w, f in words]
    return merges


def test_merges_hand_checkable():
    # "aaabdaaabac": (a,a) x4 first -> 256; then (a,b)=2 ties (256,a)=2, smaller pair (97,98) wins -> 257;
    # then (256,257) x2 -> 258.
    tok = BPETokenizer.train(["aaabdaaabac"], vocab_size=256 + 3 + 1)
    assert tok.merges == [(97, 97), (97, 98), (256, 257)]
    assert tok.encode("aaabdaaabac") == [258, 100, 258, 97, 99]


def test_fast_training_matches_naive():
    tok = BPETokenizer.train(CORPUS, vocab_size=256 + 120 + 1)
    assert tok.merges == naive_train(CORPUS, 120)


@pytest.mark.parametrize("text", UNICODE_CASES)
def test_roundtrip_small(text):
    tok = BPETokenizer.train(CORPUS, vocab_size=400)
    assert tok.decode(tok.encode(text)) == text


def test_special_token():
    tok = BPETokenizer.train(CORPUS, vocab_size=400)
    assert tok.eot_id == tok.vocab_size - 1 == 256 + len(tok.merges)
    ids = tok.encode(f"a{EOT}b")
    assert ids.count(tok.eot_id) == 1
    assert tok.eot_id not in tok.encode_ordinary(f"a{EOT}b")  # ordinary text never yields the special id
    assert tok.decode(tok.encode_ordinary(EOT)) == EOT


def test_save_load_identical(tmp_path):
    tok = BPETokenizer.train(CORPUS, vocab_size=400)
    p = tmp_path / "tok.json"
    tok.save(p)
    tok2 = BPETokenizer.load(p)
    assert tok2.merges == tok.merges and tok2.special_tokens == tok.special_tokens
    rng = random.Random(0)
    for text in CORPUS[:3] + UNICODE_CASES:
        assert tok2.encode(text) == tok.encode(text)
    noisy = "".join(rng.choice("abc Lily 🐶\n'\"") for _ in range(2000))
    assert tok2.encode(noisy) == tok.encode(noisy)


@pytest.mark.skipif(not TRAINED.exists(), reason="run src.data.prepare --stage tokenizer first")
def test_trained_tokenizer_save_load(tmp_path):
    tok = BPETokenizer.load(TRAINED)
    assert tok.vocab_size == 4096
    p = tmp_path / "copy.json"
    tok.save(p)
    assert BPETokenizer.load(p).encode(" ".join(UNICODE_CASES)) == tok.encode(" ".join(UNICODE_CASES))


@pytest.mark.slow
@pytest.mark.skipif(not TRAINED.exists(), reason="run src.data.prepare --stage tokenizer first")
def test_roundtrip_full_validation_split():
    """decode(encode(x)) == x for every validation story, zero failures."""
    import os
    os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
    from datasets import load_dataset
    tok = BPETokenizer.load(TRAINED)
    val = load_dataset("roneneldan/TinyStories", split="validation")["text"]
    failures = [i for i, t in enumerate(val) if tok.decode(tok.encode(t)) != t]
    assert len(val) > 20000
    assert failures == [], f"{len(failures)} roundtrip failures, first: {failures[:5]}"
    # stories joined with the special token also roundtrip
    joined = EOT.join(val[:500])
    assert tok.decode(tok.encode(joined)) == joined
