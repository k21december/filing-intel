"""Recompute every Phase 2 metric from committed per-row predictions (sklearn only).

    python -m ml.metrics            # write results/phase2/metrics.json
    python -m ml.metrics --print    # print, don't write (the gate compares)

XGBoost's numbers are recomputed here from sec-earnings-pipeline's own p_model
(joined on cik + period_end), never copied from our files.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SIBLING = Path("/workspace/projects/sec-earnings-pipeline/results/predictions.csv")
R = 6


def rnd(x):
    return round(float(x), R)


def predictions_csv(root: Path) -> Path:
    p = root / "data" / "predictions.csv"
    return p if p.exists() else SIBLING


def load_labels(root: Path) -> pd.DataFrame:
    df = pd.read_csv(predictions_csv(root), dtype={"cik": str, "period_end": str})
    df["cik"] = df["cik"].str.zfill(10)
    return df


# ---- DeLong (Sun & Xu 2014 fast version) for paired AUCs on the same rows ----
def _midrank(x):
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong_diff(y, p1, p2):
    """AUC(p1) - AUC(p2), its 95% CI and two-sided p-value (DeLong 1988)."""
    y = np.asarray(y).astype(bool)
    preds = np.vstack([p1, p2]).astype(float)
    m, n = y.sum(), (~y).sum()
    pos, neg = preds[:, y], preds[:, ~y]
    aucs, v01, v10 = [], [], []
    for k in range(2):
        tx, ty, tz = _midrank(pos[k]), _midrank(neg[k]), _midrank(np.concatenate([pos[k], neg[k]]))
        aucs.append(tz[:m].sum() / (m * n) - (m + 1) / (2 * n))
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    s = np.cov(np.array(v01)) / m + np.cov(np.array(v10)) / n
    diff = aucs[0] - aucs[1]
    se = float(np.sqrt(max(s[0, 0] + s[1, 1] - 2 * s[0, 1], 1e-24)))
    return diff, (diff - 1.959964 * se, diff + 1.959964 * se), float(2 * stats.norm.sf(abs(diff) / se))


def task_a(root: Path) -> dict:
    df = pd.read_csv(root / "results/phase2/task_a_predictions.csv.gz")
    t = df[df["split"] == "test"]
    classes = sorted(t["label"].unique())
    per = f1_score(t["label"], t["pred_bert"], labels=classes, average=None, zero_division=0)
    base = f1_score(t["label"], t["pred_tfidf"], labels=classes, average=None, zero_division=0)
    return {
        "macro_f1": rnd(f1_score(t["label"], t["pred_bert"], labels=classes, average="macro", zero_division=0)),
        "per_class_f1": {c: rnd(v) for c, v in zip(classes, per)},
        "accuracy": rnd(accuracy_score(t["label"], t["pred_bert"])),
        "baseline_macro_f1": rnd(f1_score(t["label"], t["pred_tfidf"], labels=classes, average="macro", zero_division=0)),
        "baseline_per_class_f1": {c: rnd(v) for c, v in zip(classes, base)},
        "baseline_accuracy": rnd(accuracy_score(t["label"], t["pred_tfidf"])),
        "n_test": int(len(t)),
        "n_train": int((df["split"] == "train").sum()) if "train" in set(df["split"]) else None,
        "test_class_counts": {c: int(v) for c, v in t["label"].value_counts().sort_index().items()},
    }


def join_xgb(root: Path) -> pd.DataFrame:
    b = pd.read_csv(root / "results/phase2/task_b_predictions.csv.gz", dtype={"cik": str, "period_end": str})
    b["cik"] = b["cik"].str.zfill(10)
    lab = load_labels(root)[["cik", "period_end", "p_model", "label", "cutoff_ts", "test_year"]]
    lab = lab.rename(columns={c: c + "_src" for c in ("label", "cutoff_ts", "test_year")})  # source-file values
    j = b.merge(lab, on=["cik", "period_end"], how="left", validate="one_to_one")
    if j["p_model"].isna().any():
        raise ValueError(f"{int(j['p_model'].isna().sum())} scored rows missing from predictions.csv")
    return j


def _bin(y, p):
    yhat = (np.asarray(p) >= 0.5).astype(int)
    return rnd(accuracy_score(y, yhat)), rnd(f1_score(y, yhat, zero_division=0))


def task_b(root: Path) -> dict:
    j = join_xgb(root)
    y = j["label_src"].to_numpy()  # labels from the source file, not our copy
    acc, f1 = _bin(y, j["p_text"])
    xacc, xf1 = _bin(y, j["p_model"])
    diff, ci, pval = delong_diff(y, j["p_text"], j["p_model"])
    out = {
        "auc": rnd(roc_auc_score(y, j["p_text"])), "accuracy": acc, "f1": f1, "n_scored": int(len(j)),
        "scored_test_years": sorted(int(v) for v in j["test_year_src"].unique()),
        "positive_rate": rnd(y.mean()),
        "xgb_auc_same_rows": rnd(roc_auc_score(y, j["p_model"])),
        "xgb_accuracy_same_rows": xacc, "xgb_f1_same_rows": xf1,
        "auc_diff": rnd(diff), "auc_diff_ci": [rnd(ci[0]), rnd(ci[1])], "auc_diff_pvalue": rnd(pval),
        "auc_diff_method": "DeLong paired, text minus XGBoost, 95% CI",
    }
    f = j[j["p_fusion"].notna()]
    fy = f["label_src"].to_numpy()
    out.update({
        "fusion_auc": rnd(roc_auc_score(fy, f["p_fusion"])), "fusion_n": int(len(f)),
        "xgb_auc_fusion_rows": rnd(roc_auc_score(fy, f["p_model"])),
        "text_auc_fusion_rows": rnd(roc_auc_score(fy, f["p_text"])),
    })
    fd, fci, fp = delong_diff(fy, f["p_fusion"], f["p_model"])
    out.update({"fusion_minus_xgb_auc": rnd(fd), "fusion_minus_xgb_ci": [rnd(fci[0]), rnd(fci[1])]})
    lk = j[j["p_leaky"].notna()]
    out.update({
        "leaky_ceiling_auc": rnd(roc_auc_score(lk["label_src"], lk["p_leaky"])), "leaky_n": int(len(lk)),
        "leaky_ceiling_note": "NOT a result: input is the release at cutoff_ts, which prints the labelled EPS",
        "leakage_violations": int(leakage_violations(j)),
    })
    return out


def leakage_violations(j: pd.DataFrame) -> int:
    src = pd.to_datetime(j["src_accepted_ts"], utc=True)
    cut = pd.to_datetime(j["cutoff_ts_src"], utc=True)
    return int((~(src < cut)).sum())  # NaT counts as a violation too


def compute(root: Path = ROOT) -> dict:
    return {"task_a": task_a(root), "task_b": task_b(root)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    m = compute(Path(a.root))
    s = json.dumps(m, indent=2, sort_keys=True) + "\n"
    if a.print:
        sys.stdout.write(s)
    else:
        (Path(a.root) / "results/phase2/metrics.json").write_text(s)
        print(f"wrote metrics.json: task_a macro_f1={m['task_a']['macro_f1']} task_b auc={m['task_b']['auc']}")


if __name__ == "__main__":
    main()
