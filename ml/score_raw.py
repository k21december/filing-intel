"""Score every filing the Phase 1 stream left under s3://filing-intel-38d1bbd7/raw/.

This is the stream's consumer downstream of S3. Raw objects expire after 30 days, so it scores
whatever is left and records the count. Items come from each filing's EDGAR header
(<acc>.hdr.sgml, <ITEMS> lines) because the stored text is only the documents. Tickers come from
SEC company_tickers.json (one request, cached in data/). All EDGAR calls go through the shared
8 req/s limiter in stream.edgar_feed.

Writes results/phase4/stream_scored.csv.gz (committed, so the load is reproducible after expiry).
Models: FI_MODEL_DIR (default data/models, checked against the Phase 2 manifest by ml.scoring).
"""
import gzip
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FI_MODEL_DIR", str(ROOT / "data" / "models"))

from ml import scoring  # noqa: E402
from stream import edgar_feed  # noqa: E402

BUCKET = "filing-intel-38d1bbd7"
OUT = ROOT / "results" / "phase4" / "stream_scored.csv.gz"
TICKERS = ROOT / "data" / "company_tickers.json"


def cik_tickers() -> dict:
    if not TICKERS.exists():
        TICKERS.write_bytes(edgar_feed.get("https://www.sec.gov/files/company_tickers.json"))
    out = {}
    for r in json.loads(TICKERS.read_text()).values():
        out.setdefault(str(r["cik_str"]).zfill(10), r["ticker"])  # first listed = primary ticker
    return out


def header_items(cik: str, acc: str) -> list[str]:
    url = f"{edgar_feed.SEC_ROOT}/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{acc}.hdr.sgml"
    return scoring.parse_items(edgar_feed._decode(edgar_feed.get(url)))


def main() -> int:
    import boto3
    s3 = boto3.client("s3")
    tick = cik_tickers()
    rows = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix="raw/"):
        for o in page.get("Contents", []):
            obj = s3.get_object(Bucket=BUCKET, Key=o["Key"])
            meta = obj["Metadata"]
            text = gzip.decompress(obj["Body"].read()).decode("utf-8")
            acc = o["Key"].rsplit("/", 1)[-1].removesuffix(".txt.gz")
            cik, form = meta["cik"].zfill(10), meta["form"]
            items = header_items(cik, acc) if form.startswith("8-K") else []
            r = scoring.score(text, form, items)
            rows.append({"accession": acc, "cik": cik, "ticker": tick.get(cik), "form": form,
                         "accepted_ts": meta["accepted_ts"], "items": ",".join(items),
                         "event_type_pred": r["event_type"],
                         "event_probs": json.dumps(r["event_probs"], sort_keys=True) if r["event_probs"] else None,
                         "eps_up_prob": r["eps_up_prob"],
                         "model_version": "int8:a=" + (r["model_a_sha256"] or "-")[:12]
                                          + ",b=" + (r["model_b_sha256"] or "-")[:12],
                         "s3_key": o["Key"]})
            print(f"{len(rows):4d} {form:7s} {acc} items={','.join(items) or '-'} "
                  f"event={r['event_type']} eps_up={r['eps_up_prob']}", flush=True)
    df = pd.DataFrame(rows).sort_values("accession")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"scored {len(df)} raw objects -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
