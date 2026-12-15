"""Run producer + consumer side by side for N minutes, stop both, write stream_run.json.

Numbers come from the stats files the two processes write to .state/, so the
JSON is exactly what they counted.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".state"
OUT = ROOT / "results" / "phase1" / "stream_run.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=15)
    args = ap.parse_args()
    STATE.mkdir(exist_ok=True)
    for f in ("producer_stats.json", "consumer_stats.json"):
        (STATE / f).unlink(missing_ok=True)
    started = datetime.now(timezone.utc)
    t0 = time.monotonic()
    logs = ROOT / ".state" / "logs"
    logs.mkdir(exist_ok=True)
    procs = [subprocess.Popen([sys.executable, str(ROOT / "stream" / f"{name}.py")],
                              stdout=open(logs / f"{name}.log", "w"), stderr=subprocess.STDOUT)
             for name in ("producer", "consumer")]
    deadline = time.monotonic() + args.minutes * 60
    while time.monotonic() < deadline and all(p.poll() is None for p in procs):
        time.sleep(5)
    for p in procs:
        p.send_signal(signal.SIGINT)
    for p in procs:
        p.wait(timeout=120)  # consumer finishes its in-flight event, then reports lag

    prod = json.loads((STATE / "producer_stats.json").read_text())
    cons = json.loads((STATE / "consumer_stats.json").read_text())
    result = {
        "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "broker": os.environ.get("BROKER", "unknown"),
        # monotonic: a paused VM once stretched a 15-minute run to 132 wall-clock minutes
        "minutes": round((time.monotonic() - t0) / 60, 6),
        # wall minus monotonic: > 0 means this sandbox paused mid-run and wall-clock latencies include the pause
        "pause_s": round((datetime.now(timezone.utc) - started).total_seconds() - (time.monotonic() - t0), 6),
        "filings_seen": prod["filings_seen"],
        "events_published": prod["events_published"],
        "events_consumed": cons["consumed"],
        "polls": prod["polls"],
        "poll_errors": prod["poll_errors"],
        "objects_written": cons["objects_written"],
        "per_form": dict(sorted(cons["per_form"].items())),
        "failed_events": cons["failed"],
        "consumer_lag_at_stop": cons.get("lag_at_stop"),
        "median_fetch_s": cons.get("median_fetch_s"),
        "median_publish_to_s3_s": cons.get("median_pipeline_s"),
        # EDGAR acceptance (ET header, 1 s resolution) -> S3 put, filings accepted during the run only
        "median_latency_s": cons.get("median_latency_s"),
        "latency_n": len(cons["latency_s"]),
        "exit_codes": [p.returncode for p in procs],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if all(rc == 0 for rc in result["exit_codes"]) else 1


if __name__ == "__main__":
    sys.exit(main())
