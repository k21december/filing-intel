"""Poll the EDGAR current-filings feed every 60 s and publish new 8-K/10-Q events.

Events go to Redpanda topic filings.v1 as JSON keyed by accession. Dedup is a
bounded LRU of accessions persisted to .state/, so a restart doesn't re-publish
the last ~100 filings the feed still shows. An accession is marked seen only
after the broker acks it, so a broker hiccup means a retry, not a lost event.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stream import edgar_feed  # noqa: E402

TOPIC = "filings.v1"
BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "127.0.0.1:19092")
STATE = ROOT / ".state"
POLL_S = 60


class SeenLRU:
    """Accessions already published; oldest evicted past maxlen, saved as JSON."""

    def __init__(self, path: Path, maxlen: int = 5000):
        self.path, self.maxlen = path, maxlen
        self.d: OrderedDict[str, None] = OrderedDict()
        if path.exists():
            for acc in json.loads(path.read_text()):
                self.d[acc] = None

    def __contains__(self, acc):
        return acc in self.d

    def add(self, acc):
        self.d[acc] = None
        self.d.move_to_end(acc)
        while len(self.d) > self.maxlen:
            self.d.popitem(last=False)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(list(self.d)))
        tmp.replace(self.path)  # atomic, so a kill mid-write can't corrupt state


def publish_new(producer, events: list[dict], seen: SeenLRU) -> int:
    """Produce unseen events, wait for acks, mark acked ones seen. Returns count acked."""
    acked: list[str] = []

    def on_delivery(err, msg):
        if err is None:
            acked.append(msg.key().decode())
        else:
            print(f"delivery failed {msg.key()}: {err}", file=sys.stderr)

    for ev in events:
        if ev["accession"] in seen:
            continue
        producer.produce(TOPIC, key=ev["accession"], value=json.dumps({**ev, "published_mono": time.monotonic()}),
                         on_delivery=on_delivery)
    producer.flush(30)
    for acc in acked:
        seen.add(acc)
    seen.save()
    return len(acked)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=0, help="stop after N seconds (0 = forever)")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args(argv)

    from confluent_kafka import Producer  # lazy: tests don't need librdkafka

    producer = Producer({"bootstrap.servers": BOOTSTRAP, "enable.idempotence": True,
                         "acks": "all", "linger.ms": 50})
    # PRODUCER_SEEN lets a measured run start from an empty dedupe file (scripts/stream_run.sh)
    seen = SeenLRU(Path(os.environ.get("PRODUCER_SEEN", STATE / "producer_seen.json")))
    stats_path = STATE / "producer_stats.json"
    stats = {"events_published": 0, "polls": 0, "poll_errors": 0, "filings_seen": 0}
    seen_this_run: set[str] = set()
    stop = {"flag": False}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(flag=True))

    t_end = time.monotonic() + args.duration if args.duration else float("inf")
    while not stop["flag"] and time.monotonic() < t_end:
        t0 = time.monotonic()
        try:
            events = edgar_feed.poll_current()
            seen_this_run.update(e["accession"] for e in events)
            stats["filings_seen"] = len(seen_this_run)
            n = publish_new(producer, events, seen)
            stats["events_published"] += n
            print(f"poll ok: {n} new events", flush=True)
        except Exception as e:  # keep polling through transient EDGAR/network errors
            stats["poll_errors"] += 1
            print(f"poll error: {e!r}", file=sys.stderr, flush=True)
        stats["polls"] += 1
        stats_path.write_text(json.dumps(stats))
        if args.once:
            break
        while not stop["flag"] and time.monotonic() < min(t0 + POLL_S, t_end):
            time.sleep(0.5)
    producer.flush(30)
    return 0


if __name__ == "__main__":
    sys.exit(main())
