"""Shared pieces for the filing-intel RAG (phase 7). Every other rag/ module builds on this.

Interfaces (the contract every module follows):

  Chunk  = {"id": "<accession>#<section>#<n>", "accession", "cik", "company", "accepted_ts",
            "section" (e.g. "Item 2.02", "Exhibit 99"), "text", "score"}
  Fact   = {"id": "xbrl:<cik>:<concept>:<start>:<end>:<accn>", "cik", "company", "concept",
            "unit", "val", "start", "end", "fy", "fp", "form", "accn", "filed"}
  Retrieval = {"route": "text"|"xbrl"|"both", "chunks": [Chunk], "facts": [Fact], "trace": {...}}
  Answer = {"answer": str, "claims": [{"claim": str, "citations": [Chunk.id | Fact.id]}],
            "route": str, "retries": int, "retrieved_ids": [ids the system actually saw],
            "flags": [...], "trace": {...}}

A citation is "<accession>#<section>#<n>" (filing + section) or a Fact.id (XBRL fact). Systems may
only cite ids that are in their own retrieved_ids.

Cost: every OpenAI call goes through llm_json()/embed(), which add USD to the active Meter.
Prices are list prices per 1M tokens, from https://developers.openai.com/api/docs/pricing (checked 2026-12-23).
"""
import contextvars
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAG_DATA = DATA / "rag"          # caches (gitignored via data/)
RESULTS = ROOT / "results" / "phase7"
TXT_DIR = DATA / "8k" / "txt"
FILINGS_PARQUET = DATA / "8k" / "filings.parquet"
EMB_A = DATA / "kaggle_out" / "a" / "embeddings_a.npy"            # existing phase-2 filing embeddings
EMB_A_INDEX = DATA / "kaggle_out" / "a" / "embeddings_a_index.csv"
MODEL_A_DIR = DATA / "kaggle_out" / "a" / "event_type_model"      # fp16 weights that produced EMB_A
TOKENIZER_A = DATA / "kaggle_out" / "a" / "tokenizer"
COMPANYFACTS = Path("/workspace/projects/sec-earnings-pipeline/data/lake/earnings-raw/companyfacts")
COMPANY_TICKERS = DATA / "company_tickers.json"

CHAT_MODEL = "gpt-4.1-mini"      # both systems use the same model, so the comparison is the architecture
JUDGE_MODEL = "gpt-4.1"          # grader for free-text answers; its cost is reported separately
EMBED_MODEL = "text-embedding-3-small"
PRICES = {  # USD per 1M tokens: (input, output)
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "text-embedding-3-small": (0.02, 0.0),
}


class Meter:
    """Accumulates tokens and USD for one question (or one eval phase)."""

    def __init__(self):
        self.usd = 0.0
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0

    def add(self, model, tin, tout):
        pi, po = PRICES[model]
        self.usd += (tin * pi + tout * po) / 1e6
        self.calls += 1
        self.tokens_in += tin
        self.tokens_out += tout

    def as_dict(self):
        return {"usd": round(self.usd, 6), "calls": self.calls, "tokens_in": self.tokens_in, "tokens_out": self.tokens_out}


_meter = contextvars.ContextVar("meter", default=None)


def use_meter(m):
    """Make m the active meter; returns a token for reset_meter."""
    return _meter.set(m)


def reset_meter(tok):
    _meter.reset(tok)


def _charge(model, tin, tout):
    m = _meter.get()
    if m is not None:
        m.add(model, tin, tout)


_client = None


def client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(max_retries=5, timeout=30)  # reads OPENAI_API_KEY from env; 30s: a hung request (seen at 120s) retries instead of stalling
    return _client


def llm_json(system, user, model=CHAT_MODEL, temperature=0.0):
    """One chat call that must return a JSON object. Returns (dict, latency_s)."""
    t = time.perf_counter()
    r = client().chat.completions.create(
        model=model, temperature=temperature, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    _charge(model, r.usage.prompt_tokens, r.usage.completion_tokens)
    try:
        out = json.loads(r.choices[0].message.content)
    except json.JSONDecodeError:
        out = {}
    return out, time.perf_counter() - t


def embed(texts):
    """text-embedding-3-small vectors [n, 1536] fp32, cached on disk by text hash (cache hits cost $0)."""
    cache_dir = RAG_DATA / "emb_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    keys = [hashlib.sha256((EMBED_MODEL + "\0" + t).encode()).hexdigest() for t in texts]
    out = [None] * len(texts)
    miss = []
    for i, k in enumerate(keys):
        p = cache_dir / f"{k}.npy"
        if p.exists():
            out[i] = np.load(p)
        else:
            miss.append(i)
    for s in range(0, len(miss), 256):
        batch = miss[s:s + 256]
        r = client().embeddings.create(model=EMBED_MODEL, input=[texts[i] for i in batch])
        _charge(EMBED_MODEL, r.usage.prompt_tokens, 0)
        for i, d in zip(batch, r.data):
            v = np.asarray(d.embedding, dtype=np.float32)
            np.save(cache_dir / f"{keys[i]}.npy", v)
            out[i] = v
    return np.stack(out) if out else np.zeros((0, 1536), np.float32)


def topk_backend():
    """'cuda' when torch sees a GPU (uses the phase-3 kernel), else 'cpu-ref' (the kernel's numpy reference)."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu-ref"
    except ImportError:
        return "cpu-ref"


def topk(Q, X, k, log_name=None):
    """Cosine top-k with the phase-3 contract: X rows L2-normalised, Q any floats. Returns (scores, idx) numpy.

    On a GPU this calls cuda/topk_cosine.cu; on CPU the bit-compatible reference (same tie order).
    If log_name is set, Q/X/k/result are saved to data/rag/topk_log/<log_name>.npz so the exact
    calls can be replayed through the CUDA kernel on Kaggle (scripts/rag_cuda_replay.py).
    """
    import sys
    sys.path.insert(0, str(ROOT))
    from cuda import filing_topk as ft
    Q = np.ascontiguousarray(Q, dtype=np.float32)
    X = np.ascontiguousarray(X, dtype=np.float32)
    k = min(int(k), ft.MAX_K, X.shape[0])
    if topk_backend() == "cuda":
        import torch
        s, i = ft.cosine_topk(torch.from_numpy(Q).cuda(), torch.from_numpy(X).cuda(), k)
        s, i = s.cpu().numpy(), i.cpu().numpy()
    else:
        s, i = ft.topk_ref(Q, X, k)
    if log_name:
        d = RAG_DATA / "topk_log"
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{log_name}.npz", Q=Q, X=X, k=k, scores=s, idx=i)
    return s, i


def l2n(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


if __name__ == "__main__":  # self-check, no network
    m = Meter()
    tok = use_meter(m)
    _charge("gpt-4.1-mini", 1_000_000, 1_000_000)
    reset_meter(tok)
    assert abs(m.usd - 2.0) < 1e-9, m.usd
    X = l2n(np.random.default_rng(0).normal(size=(50, 8)))
    s, i = topk(X[:2], X, 3)
    assert i[0, 0] == 0 and i[1, 0] == 1 and os.environ.get("X") is None
    print("rag.common self-check ok, backend", topk_backend())
