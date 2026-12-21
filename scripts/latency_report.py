"""Phase 5 latency report: EDGAR acceptance -> scored row in S3, from the Lambda's scored/ objects.

    python scripts/latency_report.py [--window .state/window_done]

latency_s = scored_ts - edgar_accepted_ts per filing (both UTC; EDGAR's ACCEPTANCE-DATETIME is ET and
was converted in the Lambda). Filings accepted before the window start are excluded and counted.
Cold/warm durations, invocation count and GB-seconds come from the CloudWatch REPORT lines of the
window. Writes results/phase5/latency_rows.csv, lambda_reports.csv and latency.json.
`stats()` is the single definition of median/p95/p99 (numpy linear interpolation); the gate
recomputes it from latency_rows.csv.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase5"
BUCKET = "filing-intel-38d1bbd7"
LOG_GROUP = "/aws/lambda/filing-intel-scorer"
ROW_COLS = ["accession", "cik", "form", "event_type", "eps_up_prob", "edgar_accepted_ts", "feed_updated_ts",
            "fetched_ts", "scored_ts", "latency_s", "poll_gap_s"]
REPORT_RE = re.compile(r"Duration: ([\d.]+) ms\s+Billed Duration: (\d+) ms\s+Memory Size: (\d+) MB"
                       r"\s+Max Memory Used: (\d+) MB(?:\s+Init Duration: ([\d.]+) ms)?")


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def r6(x):
    return None if x is None else round(float(x), 6)


def stats(v) -> dict:
    a = np.asarray(v, dtype=float)
    if not len(a):
        return {"n": 0}
    return {"n": int(len(a)), "median_s": r6(np.median(a)), "p95_s": r6(np.percentile(a, 95)),
            "p99_s": r6(np.percentile(a, 99)), "min_s": r6(a.min()), "max_s": r6(a.max()),
            "mean_s": r6(a.mean())}


def rows_from(objs: list[dict], start: datetime, end: datetime) -> tuple[list[dict], int]:
    rows, excluded = [], 0
    for o in objs:
        acc = ts(o["edgar_accepted_ts"])
        if acc < start or acc > end:
            excluded += 1
            continue
        rows.append({**{k: o.get(k) for k in ROW_COLS[:9]},
                     "latency_s": r6((ts(o["scored_ts"]) - acc).total_seconds()),
                     "poll_gap_s": r6((ts(o["fetched_ts"]) - ts(o["feed_updated_ts"])).total_seconds())})
    rows.sort(key=lambda r: r["edgar_accepted_ts"])
    return rows, excluded


def parse_reports(msgs: list[tuple[int, str]]) -> list[dict]:
    out = []
    for t_ms, m in msgs:
        g = REPORT_RE.search(m)
        if g:
            out.append({"ts": datetime.fromtimestamp(t_ms / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "duration_ms": float(g[1]), "billed_ms": int(g[2]), "memory_mb": int(g[3]),
                        "max_mem_mb": int(g[4]), "init_ms": float(g[5]) if g[5] else None})
    return out


def invocation_summary(rep: list[dict]) -> dict:
    cold = [r for r in rep if r["init_ms"] is not None]
    warm = [r for r in rep if r["init_ms"] is None]
    med = lambda xs: r6(np.median(xs)) if xs else None  # noqa: E731
    return {"invocations": len(rep), "cold_starts": len(cold),
            "cold_init_ms_median": med([r["init_ms"] for r in cold]),
            "cold_duration_ms_median": med([r["duration_ms"] for r in cold]),
            "cold_total_ms_median": med([r["init_ms"] + r["duration_ms"] for r in cold]),
            "warm_duration_ms_median": med([r["duration_ms"] for r in warm]),
            "warm_duration_ms_p95": r6(np.percentile([r["duration_ms"] for r in warm], 95)) if warm else None,
            "max_mem_mb": max((r["max_mem_mb"] for r in rep), default=None),
            "gb_seconds": r6(sum(r["billed_ms"] / 1000 * r["memory_mb"] / 1024 for r in rep))}


def report(rows, excluded, rep, window) -> dict:
    lat = [r["latency_s"] for r in rows]
    gap = [r["poll_gap_s"] for r in rows]
    by_form = {}
    for f in sorted({r["form"] for r in rows}):
        by_form[f] = stats([r["latency_s"] for r in rows if r["form"] == f])
    return {**stats(lat), "excluded_accepted_outside_window": excluded,
            "poll_gap": {**stats(gap), "share_of_total_latency": r6(sum(gap) / sum(lat)) if lat else None},
            "by_form": by_form, "window": window, **invocation_summary(rep),
            "definition": "latency_s = scored_ts (Lambda clock, after S3-bound row built) - edgar_accepted_ts "
                          "(EDGAR ACCEPTANCE-DATETIME, ET->UTC); percentiles = numpy linear interpolation"}


def fetch_s3(start: datetime, end: datetime) -> list[dict]:
    import boto3
    s3 = boto3.client("s3")
    objs = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix="scored/"):
        for o in page.get("Contents", []):
            if start <= o["LastModified"] <= end:
                body = gzip.decompress(s3.get_object(Bucket=BUCKET, Key=o["Key"])["Body"].read())
                objs += [json.loads(line) for line in body.decode().splitlines() if line.strip()]
    return objs


def fetch_reports(start: datetime, end: datetime) -> list[tuple[int, str]]:
    import boto3
    logs = boto3.client("logs")
    msgs = []
    for page in logs.get_paginator("filter_log_events").paginate(
            logGroupName=LOG_GROUP, filterPattern="REPORT",
            startTime=int(start.timestamp() * 1000), endTime=int(end.timestamp() * 1000)):
        msgs += [(e["timestamp"], e["message"]) for e in page["events"]]
    return sorted(msgs)


def write_csv(path: Path, rows: list[dict], cols: list[str]):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default=str(ROOT / ".state" / "window_done"))
    a = ap.parse_args()
    w = json.loads(Path(a.window).read_text())
    start, end = ts(w["window_start_utc"]), ts(w["window_end_utc"])
    rows, excluded = rows_from(fetch_s3(start, end), start, end)
    rep = parse_reports(fetch_reports(start, end))
    window = {"start_utc": w["window_start_utc"], "end_utc": w["window_end_utc"],
              "stop_reason": w["reason"], "hours": r6((end - start).total_seconds() / 3600)}
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "latency_rows.csv", rows, ROW_COLS)
    write_csv(OUT / "lambda_reports.csv", rep, ["ts", "duration_ms", "billed_ms", "memory_mb", "max_mem_mb", "init_ms"])
    out = report(rows, excluded, rep, window)
    (OUT / "latency.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("n", "median_s", "p95_s", "excluded_accepted_outside_window",
                                          "invocations", "cold_starts", "gb_seconds") if k in out}))
    return 0 if out["n"] else 1


if __name__ == "__main__":
    sys.exit(main())
