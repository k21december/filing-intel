"""Load scored filings into Snowflake RAW.SCORED_FILINGS (one batch write_pandas, overwrite).

Sources (column SOURCE):
  backtest  Phase 2 out-of-sample predictions. Task (a) val/test rows (train rows are in-sample, so
            left out) outer-joined on accession with task (b) rows, where (b)'s accession is the
            SOURCE press release (src_accession), not the cutoff filing. One release can feed two
            quarters when a release was skipped; RAW keeps both rows and staging keeps the earliest
            period_end (the "next reported quarter" the model was asked about).
  stream    ml/score_raw.py output (results/phase4/stream_scored.csv.gz).
  lambda    Phase 5 Lambda rows in s3://filing-intel-38d1bbd7/scored/**/*.json.gz (lambda_frame maps them).

Event type: model (a) prediction when there is one; otherwise (task b release not in the (a)
sample) the type the filing header's items give, with EVENT_TYPE_SOURCE='items'.
Timestamps stay ISO-8601 UTC strings in RAW; dbt staging casts them (raw = as-delivered).
Overwrite makes reruns idempotent. Row counts -> results/phase4/load.json.

  python ml/load_snowflake.py            build + load (needs SNOWFLAKE_* env)
  python ml/load_snowflake.py --dry-run  build the frame and print counts only
"""
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.labels import event_type as items_event_type  # noqa: E402

P2 = ROOT / "results" / "phase2"
STREAM = ROOT / "results" / "phase4" / "stream_scored.csv.gz"
LOAD_JSON = ROOT / "results" / "phase4" / "load.json"
BUCKET = "filing-intel-38d1bbd7"
TABLE = "SCORED_FILINGS"
COLS = ["ACCESSION", "CIK", "TICKER", "FORM", "ACCEPTED_TS", "ITEMS", "EVENT_TYPE",
        "EVENT_TYPE_SOURCE", "EVENT_PROBS", "EVENT_TYPE_LABEL", "EPS_UP_PROB", "EPS_UP_LABEL",
        "PERIOD_END", "TEST_YEAR", "MODEL_VERSION", "SOURCE"]


def backtest() -> pd.DataFrame:
    meta = pd.read_parquet(ROOT / "data" / "8k" / "filings.parquet").set_index("accession")
    lab = pd.read_csv(ROOT / "data" / "predictions.csv", dtype=str)
    lab["cik"] = lab.cik.str.zfill(10)

    a = pd.read_csv(P2 / "task_a_predictions.csv.gz", dtype=str)
    a = a[a.split != "train"].rename(columns={"pred_bert": "event_type_pred", "label": "event_type_label"})
    a["model_a"] = "phase2:event_type_bert"

    b = pd.read_csv(P2 / "task_b_predictions.csv.gz", dtype={"cik": str, "period_end": str, "test_year": str})
    b["cik"] = b.cik.str.zfill(10)
    b = b.merge(lab[["cik", "period_end", "ticker", "label"]], on=["cik", "period_end"], how="left")
    b = b.rename(columns={"src_accession": "accession", "p_text": "eps_up_prob", "label": "eps_up_label"})
    b["model_b"] = "phase2:eps_dir_bert:" + b.fold

    df = a[["accession", "event_type_pred", "event_type_label", "model_a"]].merge(
        b[["accession", "cik", "ticker", "eps_up_prob", "eps_up_label", "period_end", "test_year", "model_b"]],
        on="accession", how="outer")
    m = meta.reindex(df.accession)
    df["cik"] = df.cik.fillna(pd.Series(m.cik.values, index=df.index))
    df["accepted_ts"] = m.accepted_ts.values
    df["items"] = m["items"].values
    latest_ticker = lab.sort_values("period_end").groupby("cik").ticker.last()
    df["ticker"] = df.ticker.fillna(df.cik.map(latest_ticker))
    df["test_year"] = df.test_year.fillna(df.accepted_ts.str[:4])
    df["event_type"] = df.event_type_pred.fillna(df["items"].map(items_event_type))
    df["event_type_source"] = df.event_type_pred.notna().map({True: "model", False: "items"})
    df["event_type_label"] = df.event_type_label.fillna(df["items"].map(items_event_type))
    df["model_version"] = df[["model_a", "model_b"]].apply(lambda r: ";".join(r.dropna()), axis=1)
    df["form"], df["source"], df["event_probs"] = "8-K", "backtest", None
    return df


def stream() -> pd.DataFrame:
    s = pd.read_csv(STREAM, dtype={"cik": str, "items": str})
    s["cik"] = s.cik.str.zfill(10)
    return s.rename(columns={"event_type_pred": "event_type"}).assign(
        event_type_source="model", source="stream", test_year=s.accepted_ts.str[:4])


def lambda_rows() -> pd.DataFrame:
    import boto3
    s3 = boto3.client("s3")
    rows = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix="scored/"):
        for o in page.get("Contents", []):
            body = gzip.decompress(s3.get_object(Bucket=BUCKET, Key=o["Key"])["Body"].read())
            rows += [json.loads(line) for line in body.decode().splitlines() if line.strip()]
    return lambda_frame(rows)


def lambda_frame(rows: list[dict]) -> pd.DataFrame:
    """Phase 5 scored/ rows -> the stream schema (same model_version format as ml/score_raw.py)."""
    if not rows:
        return pd.DataFrame()
    from ml.score_raw import cik_tickers
    d = pd.DataFrame(rows)
    d["cik"] = d.cik.astype(str).str.zfill(10)
    # EDGAR acceptance is whole seconds; match the stream rows' ...Z format
    d["accepted_ts"] = pd.to_datetime(d.edgar_accepted_ts, utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    d["ticker"] = d.cik.map(cik_tickers())
    d["model_version"] = ("int8:a=" + d.model_a_sha256.fillna("-").str[:12]
                          + ",b=" + d.model_b_sha256.fillna("-").str[:12])
    return d.assign(event_type_source="model", source="lambda", test_year=d.accepted_ts.str[:4])


def build(with_lambda=True) -> pd.DataFrame:
    parts = [backtest(), stream()] + ([lambda_rows()] if with_lambda else [])
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    df.columns = [c.upper() for c in df.columns]
    df = df.reindex(columns=COLS)
    if df.ACCESSION.isna().any() or df.ACCEPTED_TS.isna().any():
        raise ValueError("rows without accession/accepted_ts: metadata join failed")
    df["EPS_UP_PROB"] = pd.to_numeric(df.EPS_UP_PROB).round(6)
    df["TEST_YEAR"] = df.TEST_YEAR.astype(int)
    df["EPS_UP_LABEL"] = pd.to_numeric(df.EPS_UP_LABEL).astype("Int64")
    return df.sort_values(["ACCESSION", "PERIOD_END"], na_position="last").reset_index(drop=True)


def counts(df: pd.DataFrame) -> dict:
    return {"rows": len(df), "rows_after_dedupe": int(df.ACCESSION.nunique()),
            "rows_by_source": {k: int(v) for k, v in df.SOURCE.value_counts().sort_index().items()},
            "rows_with_eps_up_prob": int(df.EPS_UP_PROB.notna().sum()),
            "stream_raw_objects_scored": int((df.SOURCE == "stream").sum())}


def main() -> int:
    dry = "--dry-run" in sys.argv
    df = build(with_lambda=not dry)
    c = counts(df)
    print(json.dumps(c, indent=1))
    if dry:
        return 0
    from snowflake.connector.pandas_tools import write_pandas
    from scripts.sf_credits import connect, suspend_wh
    with connect() as con, con.cursor() as cur:
        cur.execute("USE WAREHOUSE FI_WH")
        cur.execute("CREATE SCHEMA IF NOT EXISTS RAW")
        ok, _, n, _ = write_pandas(con, df, TABLE, schema="RAW", auto_create_table=True,
                                   overwrite=True, quote_identifiers=False)
        cur.execute(f"SELECT COUNT(*), COUNT(DISTINCT ACCESSION) FROM RAW.{TABLE}")
        sf_rows, sf_distinct = cur.fetchone()
        print(f"FI_WH {suspend_wh(cur)}")
    if not ok or sf_rows != c["rows"] or sf_distinct != c["rows_after_dedupe"]:
        print(f"load mismatch: wrote {n}, table has {sf_rows}/{sf_distinct}", file=sys.stderr)
        return 1
    c["snowflake_table"] = f"FILING_INTEL.RAW.{TABLE}"
    c["snowflake_rows"] = int(sf_rows)
    LOAD_JSON.write_text(json.dumps(c, indent=1, sort_keys=True) + "\n")
    print(f"loaded {sf_rows} rows ({sf_distinct} accessions) -> RAW.{TABLE}; wrote {LOAD_JSON.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
