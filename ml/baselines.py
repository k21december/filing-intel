"""Local baselines (no GPU).

    python -m ml.baselines

Task (a): TF-IDF (word 1-2 grams) + logistic regression on the same masked text
and the same train <= 2022 / val 2023 / test 2024-2026 split as DistilBERT. C is
picked on val by macro-F1; the model is fit on train only (DistilBERT also only
sees val for early stopping). Writes results/phase2/task_a_tfidf_preds.csv.gz.

Task (b): XGBoost is sec-earnings-pipeline's own walk-forward p_model; this just
recomputes its pooled AUC (0.651252) as a sanity check of the copied file.
Writes results/phase2/baselines.json.
"""
import gzip
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.metrics import load_labels, rnd  # noqa: E402

P2 = ROOT / "results" / "phase2"
C_GRID = [1.0, 4.0, 16.0]


def tfidf_task_a(rows: pd.DataFrame):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    tr, va = rows["split"] == "train", rows["split"] == "val"
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300_000, sublinear_tf=True, dtype="float32")
    Xtr = vec.fit_transform(rows.loc[tr, "text"])
    X = vec.transform(rows["text"])
    best = None
    for c in C_GRID:
        m = LogisticRegression(C=c, max_iter=2000, class_weight="balanced").fit(Xtr, rows.loc[tr, "label"])
        s = f1_score(rows.loc[va, "label"], m.predict(X[va.to_numpy()]), average="macro")
        print(f"tfidf C={c}: val macro-F1 {s:.4f}", flush=True)
        if best is None or s > best[0]:
            best = (s, c, m)
    return best[2].predict(X), {"C": best[1], "val_macro_f1": rnd(best[0]), "n_features": len(vec.vocabulary_)}


def main():
    t0 = time.time()
    with gzip.open(ROOT / "data/datasets/task_a.jsonl.gz", "rt") as fh:
        a = pd.DataFrame([json.loads(l) for l in fh])
    pred, info = tfidf_task_a(a)
    P2.mkdir(parents=True, exist_ok=True)
    a.assign(pred_tfidf=pred)[["accession", "split", "label", "pred_tfidf"]].to_csv(
        P2 / "task_a_tfidf_preds.csv.gz", index=False)
    t = a["split"] == "test"
    info["test_macro_f1"] = rnd(f1_score(a.loc[t, "label"], pred[t.to_numpy()], average="macro"))
    lab = load_labels(ROOT)
    out = {"task_a_tfidf_logreg": info,
           "task_b_xgboost_pooled": {"auc": rnd(roc_auc_score(lab["label"], lab["p_model"])), "n": int(len(lab)),
                                     "source": "sec-earnings-pipeline results/predictions.csv p_model"}}
    (P2 / "baselines.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
