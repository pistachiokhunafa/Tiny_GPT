"""Local story playground: `python -m src.web.server`, then open http://127.0.0.1:8765

Serves one page (src/web/index.html) and streams generated text from the trained checkpoints.
Standard library HTTP server only; binds to 127.0.0.1 so nothing is exposed to the network.
"""
from __future__ import annotations

import argparse
import csv
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import yaml

from src.tokenizer.bpe import BPETokenizer
from src.utils import ROOT

MODELS = [  # (id, label, run dir)
    ("xs", "XS", "main_xs"), ("s", "S", "main_s"), ("m", "M", "main_m"),
    ("l", "L", "main_l"), ("xl", "XL", "xl_baseline"), ("xxl", "XXL", "main_xxl"),
]
STEER_RUN, STEER_SAE = "sae_main", "topk_k32"
MAX_TOKENS = 400


def _run_stats() -> dict[str, dict]:
    """Measured final validation loss and non-embedding parameter count per run, from results/."""
    out = {}
    p = ROOT / "results" / "scaling.csv"
    if p.exists():
        for r in csv.DictReader(open(p)):
            if r["seed"] == "0":
                out[r["run_id"]] = {"val_loss": float(r["final_val_loss"]),
                                    "params": int(r["non_embedding_params"])}
    xl = ROOT / "results" / "xl_baseline.json"
    if xl.exists() and "xl_baseline" not in out:
        j = json.loads(xl.read_text())
        out["xl_baseline"] = {"val_loss": j["final_val_loss"], "params": j["non_embedding_params"]}
    return out


def _steer_features() -> list[dict]:
    cfg = yaml.safe_load((ROOT / "configs" / "steering.yaml").read_text())
    means = {}
    p = ROOT / "results" / "steering.csv"
    if p.exists():
        for r in csv.DictReader(open(p)):
            if r["direction"] == "feature":
                means[int(r["latent"])] = float(r["mean_act"])
    readable = {}
    rp = ROOT / "results" / "steering_readability.json"
    if rp.exists():
        for k, v in json.loads(rp.read_text())["largest_readable_alpha"].items():
            readable[int(k.split()[0])] = v
    return [{"latent": f["latent"], "label": f["label"], "mean_act": means.get(f["latent"]),
             "readable_alpha": readable.get(f["latent"], 4)}
            for f in cfg["features"] if f["latent"] in means]


class Engine:
    def __init__(self, device: str):
        self.device = torch.device(device)
        self.tok = BPETokenizer.load(ROOT / "checkpoints" / "tokenizer" / "bpe.json")
        self.models: dict[str, torch.nn.Module] = {}
        self.stats = _run_stats()
        self.features = _steer_features()
        self.sae = None
        self.sae_meta: dict = {}
        self.lock = threading.Lock()

    def info(self) -> dict:
        models = []
        for mid, label, run in MODELS:
            ck = ROOT / "checkpoints" / run / "ckpt_latest.pt"
            if ck.exists():
                models.append({"id": mid, "label": label, **self.stats.get(run, {})})
        return {"models": models, "features": self.features, "steer_model": "xl", "max_tokens": MAX_TOKENS,
                "device": str(self.device)}

    def model(self, mid: str):
        if mid not in self.models:
            from src.train import load_model_from_ckpt
            run = {m: r for m, _, r in MODELS}[mid]
            m = load_model_from_ckpt(ROOT / "checkpoints" / run / "ckpt_latest.pt", str(self.device))
            for p in m.parameters():
                p.requires_grad_(False)
            m.n_params = sum(p.numel() for p in m.parameters())
            self.models[mid] = m
        return self.models[mid]

    def steer_vec(self, latent: int, alpha: float) -> tuple[torch.Tensor, int]:
        if self.sae is None:
            from src.sae.train_sae import load_sae
            self.sae, obj = load_sae(ROOT / "checkpoints" / "sae" / STEER_RUN / f"{STEER_SAE}.pt", self.device)
            self.sae_meta = {"scale": obj["scale"], "layer": obj["layer"]}
        mean = next(f["mean_act"] for f in self.features if f["latent"] == latent)
        vec = alpha * mean * self.sae.W_dec[latent].detach().float() / self.sae_meta["scale"]
        return vec, self.sae_meta["layer"]

    @torch.no_grad()
    def stream(self, prompt: str, mid: str, temperature: float, top_k: int, max_new: int, seed: int | None,
               steer: dict | None):
        """Yields text deltas. Byte-level BPE can split a UTF-8 character across tokens, so a delta ending in
        an incomplete character is held back until the next token completes it."""
        lm = self.model(mid)
        tok = self.tok
        start = [tok.eot_id] + tok.encode_ordinary(prompt)
        idx = torch.tensor([start], device=self.device)
        g = torch.Generator(device=self.device)
        g.manual_seed(seed if seed is not None else int(time.time() * 1000) % (2**31))
        new: list[int] = []
        sent = ""
        with lm.hooked() as h:
            if steer:
                vec, layer = self.steer_vec(steer["latent"], steer["alpha"])
                h.resid_fns[layer] = lambda r: r + vec.to(r.dtype)
            for _ in range(max_new):
                logits, _ = lm(idx[:, -lm.cfg.ctx_len:])
                logits = logits[:, -1].float()
                if temperature <= 0:
                    nxt = logits.argmax(-1, keepdim=True)
                else:
                    logits = logits / temperature
                    kth = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                    nxt = torch.multinomial(logits.softmax(-1), 1, generator=g)
                t = int(nxt.item())
                if t == tok.eot_id:
                    break
                new.append(t)
                idx = torch.cat([idx, nxt.view(1, 1)], 1)
                text = tok.decode(new)
                if text.endswith("�"):
                    continue
                if text.startswith(sent):
                    delta, sent = text[len(sent):], text
                    if delta:
                        yield delta
        text = tok.decode(new)
        if text.startswith(sent) and text != sent:
            yield text[len(sent):]


ENGINE: Engine | None = None
PAGE = Path(__file__).with_name("index.html")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/info":
            self._json(ENGINE.info())
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/api/generate":
            return self._json({"error": "not found"}, 404)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            prompt = str(req.get("prompt", ""))[:2000]
            mid = req.get("model", "xxl")
            if mid not in {m for m, _, _ in MODELS}:
                raise ValueError("unknown model")
            temperature = max(0.0, min(2.0, float(req.get("temperature", 0.8))))
            top_k = max(1, min(4096, int(req.get("top_k", 50))))
            max_new = max(1, min(MAX_TOKENS, int(req.get("max_tokens", 200))))
            seed = req.get("seed")
            seed = int(seed) if seed not in (None, "") else None
            steer = req.get("steer")
            if steer:
                steer = {"latent": int(steer["latent"]), "alpha": max(0.0, min(32.0, float(steer["alpha"])))}
                if steer["latent"] not in {f["latent"] for f in ENGINE.features}:
                    raise ValueError("unknown feature")
                mid = "xl"  # the SAE was trained on the XL model's residual stream
        except (ValueError, KeyError, TypeError) as e:
            return self._json({"error": str(e)}, 400)
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Model", mid)
        self.end_headers()
        with ENGINE.lock:
            try:
                for delta in ENGINE.stream(prompt, mid, temperature, top_k, max_new, seed, steer):
                    self.wfile.write(delta.encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page pressed Stop


def main():
    global ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default="cpu", help="cpu (default), mps or cuda")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    ENGINE = Engine(args.device)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Story playground running at http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
