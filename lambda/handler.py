"""Phase 5 Lambda: poll EDGAR's current 8-K/10-Q feeds, score new filings, write scored rows to S3.

One invocation per EventBridge tick (rate 1 minute, enabled only during the latency window):
  1. now > DEADLINE_UTC (or DEADLINE_UTC unset) -> disable the schedule rule and return. Belt and
     braces next to the local watchdog: even if this box dies, the Lambda stops itself.
  2. read state s3://$FI_BUCKET/state/seen.json (accessions already handled)
  3. poll both feeds (stream/edgar_feed.py, vendored into the image), skip filings the feed shows
     as updated before WINDOW_START_UTC (they'd be excluded from the latency report anyway)
  4. per new accession: fetch header + text, score with ml/scoring.py (same rules as Phase 4),
     write scored/{yyyy}/{mm}/{dd}/{accession}.json.gz with IfNoneMatch='*' so an overlapping
     invocation can't overwrite the first scored_ts
  5. update state. Raw text is not stored: the local stream owns raw/.

Caps: MAX_FILINGS per invocation and stop starting new filings when < 20 s remain (timeout 60 s).
All EDGAR calls share edgar_feed's 8 req/s token bucket; a 403/429 that survives its backoff ends
the invocation (the next tick retries) instead of hammering SEC.

Debug entry point (parity test only, never sent by the schedule):
  {"score_only": [{"id", "text", "form", "items"}]} -> {"scores": {id: score dict}}
"""
from __future__ import annotations

import gzip
import json
import os
import time
from datetime import datetime, timezone

import requests

from ml import scoring
from stream import edgar_feed

BUCKET = os.environ.get("FI_BUCKET", "filing-intel-38d1bbd7")
RULE = os.environ.get("FI_RULE", "filing-intel-schedule")
STATE_KEY = "state/seen.json"
MAX_FILINGS = int(os.environ.get("FI_MAX_FILINGS", "25"))
MIN_REMAINING_MS = 20_000
MAX_TRIES = 3
SEEN_CAP = 5000  # feeds show the newest 100 per form, so a few thousand is plenty

_s3 = None


def s3():
    global _s3
    if _s3 is None:
        import boto3  # in the Lambda base image; lazy so unit tests don't need it
        _s3 = boto3.client("s3")
    return _s3


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def past_deadline(now: datetime) -> bool:
    d = os.environ.get("DEADLINE_UTC", "").strip()
    return not d or now > parse_ts(d)  # unset deadline = not armed = do nothing


def disable_rule() -> str:
    try:
        import boto3
        boto3.client("events").disable_rule(Name=RULE)
        return "disabled"
    except Exception as e:  # the watchdog is the other guard; never crash on this
        return f"disable failed: {type(e).__name__}"


def load_state() -> dict:
    try:
        body = s3().get_object(Bucket=BUCKET, Key=STATE_KEY)["Body"].read()
        return json.loads(body)
    except s3().exceptions.NoSuchKey:
        return {"seen": []}


def save_state(state: dict) -> None:
    state["seen"] = state["seen"][-SEEN_CAP:]
    s3().put_object(Bucket=BUCKET, Key=STATE_KEY, Body=json.dumps(state).encode(),
                    ContentType="application/json")


def scored_key(acc: str, accepted: datetime) -> str:
    return f"scored/{accepted:%Y/%m/%d}/{acc}.json.gz"


def put_scored(key: str, row: dict) -> bool:
    """False if another invocation already wrote this accession (S3 conditional write)."""
    from botocore.exceptions import ClientError
    body = gzip.compress(json.dumps(row, sort_keys=True).encode() + b"\n", mtime=0)
    try:
        s3().put_object(Bucket=BUCKET, Key=key, Body=body, IfNoneMatch="*",
                        ContentType="application/json", ContentEncoding="gzip")
        return True
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in ("PreconditionFailed", "ConditionalRequestConflict"):
            return False
        raise


def throttled(e: Exception) -> bool:
    """edgar_feed.get already backed off 1+2+4 s; still 403/429 means SEC wants us gone for now."""
    return getattr(getattr(e, "response", None), "status_code", None) in (403, 429)


def score_event(ev: dict, fetch=edgar_feed.fetch_filing) -> dict:
    text, accepted, header = fetch(ev)
    fetched = utcnow()
    form = ev["form"]
    items = scoring.parse_items(header) if form.startswith("8-K") else []
    r = scoring.score(text, form, items)
    return {
        "accession": ev["accession"], "cik": ev["cik"].zfill(10), "company": ev.get("company", ""),
        "form": form, "items": ",".join(items),
        "edgar_accepted_ts": iso(accepted), "feed_updated_ts": ev["feed_updated_ts"],
        "fetched_ts": iso(fetched),
        "event_type": r["event_type"],
        "event_probs": json.dumps(r["event_probs"], sort_keys=True) if r["event_probs"] else None,
        "eps_up_prob": r["eps_up_prob"],
        "model_a_sha256": r["model_a_sha256"], "model_b_sha256": r["model_b_sha256"],
        "text_chars": len(text),
    }


def run(context=None, poll=edgar_feed.poll_current, fetch=edgar_feed.fetch_filing) -> dict:
    t0 = time.monotonic()
    remaining = (context.get_remaining_time_in_millis if context
                 else lambda: 60_000 - int((time.monotonic() - t0) * 1000))
    now = utcnow()
    if past_deadline(now):
        return {"status": "past_deadline", "rule": disable_rule()}
    window_start = os.environ.get("WINDOW_START_UTC", "").strip()
    state = load_state()
    seen = set(state["seen"])
    out = {"status": "ok", "polled": 0, "new": 0, "scored": 0, "duplicate": 0,
           "skipped_prewindow": 0, "errors": 0, "deferred": 0}
    try:
        events = poll()
    except Exception as e:
        out.update(status="poll_failed", error=f"{type(e).__name__}: {e}"[:300])
        print(json.dumps(out))
        return out
    out["polled"] = len(events)
    fresh = [e for e in events if e["accession"] not in seen]
    out["new"] = len(fresh)
    changed = False
    for ev in sorted(fresh, key=lambda e: e["feed_updated_ts"]):  # oldest first: fair under the cap
        if window_start and parse_ts(ev["feed_updated_ts"]) < parse_ts(window_start):
            state["seen"].append(ev["accession"]); seen.add(ev["accession"])
            state["skipped_prewindow"] = state.get("skipped_prewindow", 0) + 1
            out["skipped_prewindow"] += 1; changed = True
            continue
        if out["scored"] + out["duplicate"] >= MAX_FILINGS or remaining() < MIN_REMAINING_MS:
            out["deferred"] += 1  # next tick picks it up
            continue
        try:
            row = score_event(ev, fetch)
        except Exception as e:
            if throttled(e):
                out.update(status="throttled", error=f"{type(e).__name__}: {e}"[:300])
                break  # leave it unseen; next tick retries after SEC cools down
            out["errors"] += 1
            print(json.dumps({"error": ev["accession"], "msg": f"{type(e).__name__}: {e}"[:300]}))
            tries = state.setdefault("retries", {})
            tries[ev["accession"]] = tries.get(ev["accession"], 0) + 1
            changed = True
            if isinstance(e, requests.RequestException) and tries[ev["accession"]] < MAX_TRIES:
                continue  # network blip or archive not ready yet: retry next tick
            tries.pop(ev["accession"])  # unparseable or kept failing: mark seen so it can't loop
            state["seen"].append(ev["accession"]); seen.add(ev["accession"])
            continue
        row["scored_ts"] = iso(utcnow())
        if put_scored(scored_key(ev["accession"], parse_ts(row["edgar_accepted_ts"])), row):
            out["scored"] += 1
            print(json.dumps({"scored": ev["accession"], "form": row["form"],
                              "event_type": row["event_type"], "eps_up_prob": row["eps_up_prob"],
                              "latency_s": round((parse_ts(row["scored_ts"])
                                                  - parse_ts(row["edgar_accepted_ts"])).total_seconds(), 3)}))
        else:
            out["duplicate"] += 1
        state["seen"].append(ev["accession"]); seen.add(ev["accession"]); changed = True
    if changed:
        save_state(state)
    print(json.dumps(out))
    return out


def handler(event, context):
    if isinstance(event, dict) and "score_only" in event:
        return {"scores": {d["id"]: scoring.score(d["text"], d["form"], d.get("items") or [])
                           for d in event["score_only"]}}
    return run(context)
