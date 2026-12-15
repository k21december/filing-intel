"""Consume filings.v1, fetch each filing's text, gzip it, put it to S3 raw/.

At-least-once: the offset is committed only after S3 accepted the object. A
crash between put and commit re-processes the event, which rewrites the same
key (raw/{form}/{yyyy}/{mm}/{dd}/{accession}.txt.gz), so the result is idempotent.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import signal
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stream import edgar_feed  # noqa: E402

TOPIC = "filings.v1"
GROUP = "filing-intel-s3"
BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "127.0.0.1:19092")
BUCKET = os.environ.get("FI_BUCKET", "filing-intel-38d1bbd7")
STATE = ROOT / ".state"
MAX_ATTEMPTS = 3


def s3_key(event: dict, accepted) -> str:
    # "8-K/A" would add a path level; amendments go to raw/8-K_A/ instead.
    form = event["form"].replace("/", "_")
    return f"raw/{form}/{accepted:%Y/%m/%d}/{event['accession']}.txt.gz"


def process(event: dict, s3, fetch=edgar_feed.fetch_filing_text) -> tuple[str, float, float]:
    """Fetch + gzip + put one filing. Returns (key, fetch_s, accepted_epoch). Raises on failure."""
    if event.get("form") not in edgar_feed.ALLOWED_FORMS:
        raise ValueError(f"form {event.get('form')!r} not allowed")  # store only 8-K/10-Q text
    t0 = time.monotonic()
    text, accepted = fetch(event)
    fetch_s = time.monotonic() - t0
    if not text.strip():
        raise ValueError(f"empty text for {event['accession']}")
    key = s3_key(event, accepted)
    s3.put_object(
        Bucket=BUCKET, Key=key, Body=gzip.compress(text.encode("utf-8")),
        ContentType="text/plain; charset=utf-8",
        Metadata={"accepted_ts": accepted.strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "form": event["form"], "cik": event.get("cik", ""),
                  "feed_updated_ts": event.get("feed_updated_ts", "")},
    )
    return key, fetch_s, accepted.timestamp()


def consumer_lag(consumer) -> int:
    """Sum over assigned partitions of (high watermark - committed offset)."""
    from confluent_kafka import TopicPartition

    md = consumer.list_topics(TOPIC, timeout=10).topics[TOPIC]
    parts = [TopicPartition(TOPIC, p) for p in md.partitions]
    lag = 0
    for tp in consumer.committed(parts, timeout=10):
        lo, hi = consumer.get_watermark_offsets(tp, timeout=10)
        lag += hi - (tp.offset if tp.offset >= 0 else lo)
    return lag


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=0, help="stop after N seconds (0 = forever)")
    args = ap.parse_args(argv)

    import boto3  # lazy
    from confluent_kafka import Consumer

    s3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-east-1"))
    c = Consumer({"bootstrap.servers": BOOTSTRAP, "group.id": GROUP,
                  "enable.auto.commit": False, "auto.offset.reset": "earliest"})
    c.subscribe([TOPIC])
    STATE.mkdir(exist_ok=True)
    stats_path = STATE / "consumer_stats.json"
    stats = {"objects_written": 0, "per_form": {}, "failed": 0, "fetch_s": [],
             "consumed": 0, "latency_s": [], "pipeline_s": []}
    run_start = time.time()
    stop = {"flag": False}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(flag=True))

    t_end = time.monotonic() + args.duration if args.duration else float("inf")
    while not stop["flag"] and time.monotonic() < t_end:
        msg = c.poll(1.0)
        if msg is None:
            continue
        if msg.error():
            print(f"kafka error: {msg.error()}", file=sys.stderr)
            continue
        event = json.loads(msg.value())
        stats["consumed"] += 1
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                key, fetch_s, accepted_epoch = process(event, s3)
                if "published_mono" in event:  # publish -> S3 put; monotonic is host-wide and skips VM pauses
                    stats["pipeline_s"].append(round(time.monotonic() - event["published_mono"], 6))
                if accepted_epoch >= run_start:  # only filings accepted during this run; older ones measure backlog, not the pipeline
                    stats["latency_s"].append(round(time.time() - accepted_epoch, 6))
                stats["objects_written"] += 1
                stats["per_form"][event["form"]] = stats["per_form"].get(event["form"], 0) + 1
                stats["fetch_s"].append(round(fetch_s, 6))
                print(f"put s3://{BUCKET}/{key} fetch={fetch_s:.2f}s", flush=True)
                break
            except Exception as e:
                print(f"attempt {attempt} failed {event.get('accession')}: {e!r}", file=sys.stderr)
                if attempt == MAX_ATTEMPTS:
                    # Poison event: record it and move on rather than block the partition.
                    stats["failed"] += 1
                    with open(STATE / "consumer_failed.jsonl", "a") as f:
                        f.write(json.dumps({"event": event, "error": repr(e)}) + "\n")
                else:
                    time.sleep(2 * attempt)
        c.commit(message=msg, asynchronous=False)
        stats_path.write_text(json.dumps(stats))

    try:
        stats["lag_at_stop"] = consumer_lag(c)
    except Exception as e:  # broker already gone: keep the counts, report lag as unknown
        print(f"lag unavailable: {e!r}", file=sys.stderr)
        stats["lag_at_stop"] = None
    stats["median_fetch_s"] = round(statistics.median(stats["fetch_s"]), 6) if stats["fetch_s"] else None
    pl = stats["pipeline_s"]
    stats["median_pipeline_s"] = round(statistics.median(pl), 6) if pl else None
    lat = stats["latency_s"]
    stats["median_latency_s"] = round(statistics.median(lat), 6) if lat else None
    stats_path.write_text(json.dumps(stats))
    c.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
