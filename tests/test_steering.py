import torch

from src.model.gpt import GPT, GPTConfig
from src.sae.sae import SAE, SAEConfig
from src.steering.steer import FeatureSpec, generate_batch, measure, random_direction, steering_vector
from src.tokenizer.bpe import BPETokenizer

CORPUS = ["Once upon a time there was a girl named Lily. She was sad and cried. The end."] * 30


def setup():
    torch.manual_seed(0)
    tok = BPETokenizer.train(CORPUS, vocab_size=300)
    lm = GPT(GPTConfig(d_model=32, n_layers=3, n_heads=2, ctx_len=64, vocab_size=tok.vocab_size)).eval()
    sae = SAE(SAEConfig(d_in=32, n_latents=64, kind="topk", k=4))
    return tok, lm, sae


def test_alpha_zero_identical_to_unsteered():
    tok, lm, sae = setup()
    plain, _ = generate_batch(lm, tok, "Once upon", 4, 20, 0.8, 50, seed=7)
    zero_vec = steering_vector(sae, 3, 2.0, 1.5, alpha=0.0)
    steered0, _ = generate_batch(lm, tok, "Once upon", 4, 20, 0.8, 50, seed=7, layer=1, vec=zero_vec)
    assert plain == steered0
    big = steering_vector(sae, 3, 2.0, 1.5, alpha=50.0)
    steered, _ = generate_batch(lm, tok, "Once upon", 4, 20, 0.8, 50, seed=7, layer=1, vec=big)
    assert steered != plain


def test_hook_adds_exact_vector_at_layer():
    tok, lm, sae = setup()
    idx = torch.randint(0, tok.vocab_size, (2, 16))
    vec = steering_vector(sae, 5, 2.0, 3.0, alpha=4.0)
    torch.testing.assert_close(vec, 4.0 * 3.0 * sae.W_dec[5].detach() / 2.0)
    with torch.no_grad(), lm.hooked(store=True) as h:
        lm(idx)
        before = {l: h.cache[f"resid_pre.{l}"].clone() for l in range(3)}
        h.cache.clear()
        h.resid_fns[1] = lambda r: r + vec
        lm(idx)
    torch.testing.assert_close(h.cache["resid_pre.0"], before[0])            # earlier layer untouched
    torch.testing.assert_close(h.cache["resid_pre.1"], before[1] + vec)      # exact vector at the intended layer


def test_random_direction_same_norm():
    v = torch.randn(32) * 3
    r = random_direction(v, seed=0)
    assert abs(r.norm().item() - v.norm().item()) < 1e-5 and not torch.allclose(r, v)


def test_measures():
    sad = FeatureSpec(1, "sadness", "wordlist", ["sad", "cried"])
    name = FeatureSpec(2, "name", "name", ["Lily"])
    texts = ["She was Sad.", "He smiled.", "lily ran", "Lily ran"]
    assert measure(texts, sad) == 0.25
    assert measure(texts, name) == 0.25          # case-sensitive for names
