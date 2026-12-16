"""Turn downloaded Kaggle outputs into the committed per-row prediction files.

    python -m ml.assemble

Reads data/kaggle_out/{a,b}/ and results/phase2/task_a_tfidf_preds.csv.gz, writes
results/phase2/{task_a_predictions.csv.gz, task_b_predictions.csv.gz, folds.json
(+ fusion folds), gpu_time.json, kaggle_run_logs.json}. ml.metrics then
recomputes every number from these files.

Late fusion: for each test year Y >= 2016, a logistic regression on
[XGBoost p_model, text p_text] is fit on rows with test_year < Y and
label_ts < Jan 1 of Y (both inputs are themselves out-of-sample walk-forward
predictions), then scores year Y. 2015 has no earlier scored rows, so no fusion.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.metrics import load_labels  # noqa: E402

KO = ROOT / "data" / "kaggle_out"
P2 = ROOT / "results" / "phase2"


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fusion(b: pd.DataFrame):
    """b has cik, period_end, p_text, p_model, label, test_year, label_ts. Returns (p_fusion, fusion_fold, folds)."""
    from sklearn.linear_model import LogisticRegression
    lts = pd.to_datetime(b["label_ts"], utc=True)
    X = np.column_stack([logit(b["p_model"]), logit(b["p_text"])])
    p = pd.Series(np.nan, index=b.index)
    fold = pd.Series(None, index=b.index, dtype=object)
    folds = []
    for y in sorted(b["test_year"].unique()):
        cut = pd.Timestamp(year=int(y), month=1, day=1, tz="UTC")
        tr = ((b["test_year"] < y) & (lts < cut)).to_numpy()
        sc = (b["test_year"] == y).to_numpy()
        if tr.sum() < 200:
            continue
        assert (b.loc[tr, "test_year"] < y).all()
        m = LogisticRegression(C=1.0).fit(X[tr], b.loc[tr, "label"])
        p[sc] = m.predict_proba(X[sc])[:, 1].round(6)
        fold[sc] = f"fusion_{y}"
        folds.append({"fold": f"fusion_{y}", "train_test_years": sorted(int(v) for v in b.loc[tr, "test_year"].unique()),
                      "scored_test_years": [int(y)], "train_label_ts_before": cut.strftime("%Y-%m-%dT%H:%M:%SZ"),
                      "n_train_rows": int(tr.sum()), "coef": [round(float(c), 6) for c in m.coef_[0]],
                      "intercept": round(float(m.intercept_[0]), 6)})
    return p, fold, folds


def main():
    tf = pd.read_csv(P2 / "task_a_tfidf_preds.csv.gz")
    ab = pd.read_csv(KO / "a" / "task_a_bert_preds.csv")
    a = ab.merge(tf[["accession", "pred_tfidf"]], on="accession", how="inner", validate="one_to_one")
    assert len(a) == len(ab) == len(tf), (len(a), len(ab), len(tf))
    a[["accession", "split", "label", "pred_bert", "pred_tfidf"]].to_csv(P2 / "task_a_predictions.csv.gz", index=False)

    b = pd.read_csv(KO / "b" / "task_b_text_preds.csv", dtype={"cik": str, "period_end": str})
    b["cik"] = b["cik"].str.zfill(10)
    lab = load_labels(ROOT)[["cik", "period_end", "p_model", "label", "label_ts"]]
    j = b.merge(lab, on=["cik", "period_end"], how="left", validate="one_to_one")
    assert j["p_model"].notna().all()
    j["p_fusion"], j["fusion_fold"], ffolds = fusion(j)
    cols = ["cik", "period_end", "test_year", "src_accession", "src_accepted_ts", "leaky_accession",
            "p_text", "fold", "p_leaky", "leaky_fold", "p_fusion", "fusion_fold"]
    j.sort_values(["test_year", "cik", "period_end"])[cols].to_csv(P2 / "task_b_predictions.csv.gz", index=False)

    folds = json.loads((P2 / "folds.json").read_text())
    folds["fusion"] = ffolds
    (P2 / "folds.json").write_text(json.dumps(folds, indent=1) + "\n")

    logs = {t: json.loads((KO / t / f"run_log_{t}.json").read_text()) for t in ("a", "b")}
    (P2 / "kaggle_run_logs.json").write_text(json.dumps(logs, indent=1, sort_keys=True) + "\n")
    secs = {t: logs[t]["wall_seconds"] for t in logs}
    (P2 / "gpu_time.json").write_text(json.dumps({
        "kernels": {t: {"gpu": logs[t]["gpu"], "wall_seconds": secs[t]} for t in logs},
        "total_gpu_hours": round(sum(secs.values()) / 3600, 6),
        "source": "wall_seconds measured inside each Kaggle GPU kernel (run_log_<task>.json)"}, indent=1) + "\n")
    print(f"task a rows {len(a)}; task b rows {len(j)} (fusion {int(j['p_fusion'].notna().sum())}); "
          f"GPU hours {sum(secs.values()) / 3600:.2f}")


if __name__ == "__main__":
    main()
