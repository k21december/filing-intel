"""Phase 3 retrieval: "which past 8-Ks read most like this one".

Every task (a) test-split 8-K embedding is a query against the train-split corpus, k=10.
precision@10 = mean share of a query's 10 neighbours whose event type equals the query's.
Chance baseline = sum of squared class shares on the train split (the expected agreement of
a neighbour drawn at random from the train corpus with a query drawn from the same mix).

On Kaggle, cuda/kaggle/run_kaggle.py calls run() with the CUDA kernel. Locally:
    python scripts/neighbors.py --check results/phase3/neighbors.json
recomputes the same numbers with the numpy reference from data/kaggle_out/a/ and compares.
Offline retrieval only: not part of the Lambda path or the latency metric.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
K = 10


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(emb, index, topk_fn, k=K, n_examples=5):
    """emb: [N, D] float16 raw embeddings; index: DataFrame(accession, split, event_type) aligned
    with emb; topk_fn(Q, Xn, k) -> (scores [M, k], indices [M, k]) as numpy, Xn normalised."""
    tr = np.flatnonzero(index["split"].values == "train")
    te = np.flatnonzero(index["split"].values == "test")
    X = emb[tr].astype(np.float32)
    Xn = (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)).astype(np.float16)
    scores, nb = topk_fn(emb[te], Xn, k)
    ytr = index["event_type"].values[tr]
    yte = index["event_type"].values[te]
    hit = ytr[nb] == yte[:, None]
    shares = pd.Series(ytr).value_counts(normalize=True)
    per_class = {c: round(float(hit[yte == c].mean()), 6) for c in sorted(set(yte))}
    ex_rows = np.random.default_rng(0).choice(len(te), n_examples, replace=False)
    acc_tr, acc_te = index["accession"].values[tr], index["accession"].values[te]
    examples = [{
        "query": acc_te[r], "query_event_type": yte[r],
        "neighbours": [{"accession": acc_tr[j], "event_type": ytr[j], "score": round(float(s), 6)}
                       for j, s in zip(nb[r], scores[r])],
    } for r in sorted(ex_rows)]
    p = float(hit.mean())
    b = float((shares ** 2).sum())
    return {
        "k": k, "n_queries": int(len(te)), "n_corpus": int(len(tr)),
        "precision_at_10": round(p, 6), "baseline": round(b, 6), "lift": round(p / b, 6),
        "per_class_precision_at_10": per_class,
        "train_class_shares": {c: round(float(v), 6) for c, v in shares.sort_index().items()},
        "examples": examples,
    }, nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", default=str(ROOT / "data/kaggle_out/a"))
    ap.add_argument("--check", help="neighbors.json to compare against (numpy recompute)")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from cuda.filing_topk import topk_ref
    emb = np.load(Path(a.emb_dir) / "embeddings_a.npy")
    index = pd.read_csv(Path(a.emb_dir) / "embeddings_a_index.csv", dtype=str)
    res, _ = run(emb, index, topk_ref)
    if not a.check:
        print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=1))
        return 0
    want = json.loads(Path(a.check).read_text())
    if want.get("embeddings_sha256") != sha256(Path(a.emb_dir) / "embeddings_a.npy"):
        print("FAIL: neighbors.json embeddings_sha256 differs from local embeddings_a.npy")
        return 1
    # fp16 corpus + different summation order can flip exact ties at rank 10, so allow 1e-3
    bad = [key for key in ("precision_at_10", "baseline") if abs(res[key] - want[key]) > 1e-3]
    print(f"numpy recompute: precision_at_10={res['precision_at_10']} baseline={res['baseline']} "
          f"(json {want['precision_at_10']} / {want['baseline']})")
    if bad:
        print(f"FAIL: neighbors.json does not recompute: {bad}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
