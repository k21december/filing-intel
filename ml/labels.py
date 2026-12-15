"""Labels for both tasks.

Task (a): event type from EDGAR's `items` field. Primary item = first item code
that isn't 9.01 (9.01 is just "exhibits attached"); a filing with only 9.01 is
'9.01-only'. Codes outside the top 8 become 'other'.

Task (b): rows of sec-earnings-pipeline's predictions.csv (+ the 2014 history
fold from its features.parquet, training only). Input text = the same company's
most recent Item 2.02 8-K accepted STRICTLY BEFORE cutoff_ts. The 'leaky'
accession is the 8-K accepted exactly at cutoff_ts, used only for the
labelled leaky-ceiling run.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = Path("/workspace/projects/sec-earnings-pipeline/data/lake/earnings-curated/features/features.parquet")
TOP8 = ["2.02", "5.02", "7.01", "8.01", "9.01-only", "1.01", "5.07", "2.03"]
MAX_GAP_DAYS = 200  # older than ~2 quarters isn't "last quarter's release"; row gets no text


def primary_item(items: str) -> str:
    codes = [c.strip() for c in str(items or "").split(",") if c.strip()]
    rest = [c for c in codes if c != "9.01"]
    if rest:
        return rest[0]
    return "9.01-only" if codes else "none"


def event_type(items: str, classes=TOP8) -> str:
    p = primary_item(items)
    return p if p in classes else "other"


def history_rows() -> pd.DataFrame:
    f = pd.read_parquet(FEATURES, columns=["cik", "ticker", "period_end", "cutoff_ts", "cutoff_source",
                                           "label_ts", "label"])
    f = f[pd.to_datetime(f["cutoff_ts"], utc=True).dt.year == 2014].copy()
    f["cik"] = f["cik"].astype(str).str.zfill(10)
    f["period_end"] = f["period_end"].astype(str).str[:10]
    f["test_year"] = 2014
    f["history"] = True
    return f


def task_b_rows(filings: pd.DataFrame) -> pd.DataFrame:
    """One row per labelled (cik, period_end) with src_* (strictly before cutoff) and leaky_* accessions."""
    from ml.metrics import load_labels
    lab = load_labels(ROOT)[["cik", "ticker", "period_end", "cutoff_ts", "cutoff_source", "label_ts",
                             "label", "test_year"]].assign(history=False)
    rows = pd.concat([history_rows(), lab], ignore_index=True)
    rows["cut"] = pd.to_datetime(rows["cutoff_ts"], utc=True)
    e = filings[filings["items"].str.split(",").apply(lambda x: "2.02" in x)].copy()
    e["acc_ts"] = pd.to_datetime(e["accepted_ts"], utc=True)
    e = e.sort_values("acc_ts")
    # merge_asof with allow_exact_matches=False => strictly earlier release only
    rows = rows.sort_values("cut")
    m = pd.merge_asof(rows, e[["cik", "acc_ts", "accession", "accepted_ts"]], left_on="cut", right_on="acc_ts",
                      by="cik", allow_exact_matches=False, direction="backward")
    m = m.rename(columns={"accession": "src_accession", "accepted_ts": "src_accepted_ts"})
    stale = (m["cut"] - m["acc_ts"]).dt.days > MAX_GAP_DAYS
    m.loc[stale, ["src_accession", "src_accepted_ts"]] = None
    # leaky: any 8-K accepted exactly at cutoff_ts (prefer one carrying 2.02)
    allk = filings.assign(acc_ts=pd.to_datetime(filings["accepted_ts"], utc=True),
                          is202=filings["items"].str.split(",").apply(lambda x: "2.02" in x))
    allk = allk.sort_values("is202", ascending=False).drop_duplicates(["cik", "acc_ts"])
    m = m.merge(allk[["cik", "acc_ts", "accession"]].rename(columns={"acc_ts": "cut", "accession": "leaky_accession"}),
                on=["cik", "cut"], how="left")
    m.loc[m["cutoff_source"] != "8k", "leaky_accession"] = None
    return m.drop(columns=["cut", "acc_ts"]).sort_values(["cutoff_ts", "cik"]).reset_index(drop=True)
