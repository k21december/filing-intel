"""lambda/handler.py with EDGAR, S3 and the ONNX models stubbed (no network, no models)."""
import gzip
import importlib.util
import json
from datetime import datetime, timezone

import pytest
import requests
from botocore.exceptions import ClientError

from conftest import FIXTURES, ROOT
from ml import scoring
from stream import edgar_feed

spec = importlib.util.spec_from_file_location("fi_lambda_handler", ROOT / "lambda" / "handler.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

HDR = (FIXTURES / "sample.hdr.sgml").read_text()  # 8-K, items 1.01/7.01/9.01, accepted 22:30:12Z
EVENTS = edgar_feed.parse_feed((FIXTURES / "current_8k.atom").read_bytes()) + \
    edgar_feed.parse_feed((FIXTURES / "current_10q.atom").read_bytes())


class FakeS3:
    class exceptions:
        class NoSuchKey(Exception):
            pass

    def __init__(self):
        self.objects = {}

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise self.exceptions.NoSuchKey(Key)

        class B:
            def __init__(s, b): s.b = b
            def read(s): return s.b
        return {"Body": B(self.objects[Key])}

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, **kw):
        if IfNoneMatch == "*" and Key in self.objects:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        self.objects[Key] = Body

    def scored(self):
        return {k: json.loads(gzip.decompress(v)) for k, v in self.objects.items() if k.startswith("scored/")}


@pytest.fixture
def env(monkeypatch):
    fake = FakeS3()
    monkeypatch.setattr(H, "_s3", fake)
    monkeypatch.setenv("DEADLINE_UTC", "2099-01-01T00:00:00Z")
    monkeypatch.delenv("WINDOW_START_UTC", raising=False)
    monkeypatch.setattr(H, "disable_rule", lambda: "disabled(stub)")
    calls = []

    def fake_score(text, form, items):
        calls.append((form, tuple(items)))
        if form.startswith("10-Q"):
            return {"event_type": "10-Q", "event_probs": None, "eps_up_prob": None,
                    "model_a_sha256": None, "model_b_sha256": None}
        return {"event_type": "1.01", "event_probs": {"1.01": 0.9, "other": 0.1},
                "eps_up_prob": 0.7 if "2.02" in items else None,
                "model_a_sha256": "a" * 64, "model_b_sha256": "b" * 64 if "2.02" in items else None}

    monkeypatch.setattr(scoring, "score", fake_score)
    fake.calls = calls
    return fake


def fetch_ok(ev):
    return "<<<8-K x.htm>>>\nbody", datetime(2026, 12, 14, 22, 30, 12, tzinfo=timezone.utc), HDR


def run(**kw):
    return H.run(poll=lambda: list(EVENTS), fetch=kw.pop("fetch", fetch_ok), **kw)


def test_past_or_unset_deadline_is_a_noop_that_disables_rule(env, monkeypatch):
    monkeypatch.setenv("DEADLINE_UTC", "2020-01-01T00:00:00Z")
    assert run() == {"status": "past_deadline", "rule": "disabled(stub)"}
    monkeypatch.delenv("DEADLINE_UTC")
    assert run()["status"] == "past_deadline"
    assert env.objects == {} and env.calls == []


def test_scores_new_filings_and_remembers_them(env):
    out = run()
    assert out["status"] == "ok" and out["polled"] == len(EVENTS) == 13
    assert out["scored"] == 13 and out["errors"] == 0
    rows = env.scored()
    k, r = next((k, r) for k, r in rows.items() if r["form"] == "8-K")
    assert k == f"scored/2026/12/14/{r['accession']}.json.gz"
    assert r["items"] == "1.01,7.01,9.01" and r["edgar_accepted_ts"] == "2026-12-14T22:30:12.000000Z"
    assert r["cik"] == r["cik"].zfill(10) and r["model_a_sha256"] == "a" * 64
    for need in ("feed_updated_ts", "fetched_ts", "scored_ts", "event_type", "eps_up_prob", "model_b_sha256"):
        assert need in r
    assert r["scored_ts"] >= r["fetched_ts"]
    q = next(r for r in rows.values() if r["form"] == "10-Q")
    assert q["items"] == "" and q["event_type"] == "10-Q" and q["eps_up_prob"] is None
    assert ("10-Q", ()) in env.calls  # 10-Q items never parsed or passed
    assert not any(k.startswith("raw/") for k in env.objects)  # the stream owns raw/
    assert run()["new"] == 0  # state persisted


def test_window_start_skips_older_feed_entries(env, monkeypatch):
    monkeypatch.setenv("WINDOW_START_UTC", "2026-12-14T22:00:00Z")
    out = run()
    newer = [e for e in EVENTS if e["feed_updated_ts"] >= "2026-12-14T22:00:00Z"]
    assert 0 < len(newer) < len(EVENTS)
    assert out["scored"] == len(newer) and out["skipped_prewindow"] == len(EVENTS) - len(newer)
    st = json.loads(env.objects[H.STATE_KEY])
    assert st["skipped_prewindow"] == out["skipped_prewindow"] and len(st["seen"]) == len(EVENTS)


def test_cap_defers_the_rest_to_the_next_tick(env, monkeypatch):
    monkeypatch.setattr(H, "MAX_FILINGS", 2)
    out = run()
    assert out["scored"] == 2 and out["deferred"] == 11
    assert run()["scored"] == 2


def test_low_remaining_time_stops_new_work(env):
    class Ctx:
        def get_remaining_time_in_millis(self): return 5_000
    out = run(context=Ctx())
    assert out["scored"] == 0 and out["deferred"] == 13 and H.STATE_KEY not in env.objects


def test_sec_403_ends_invocation_without_marking_seen(env):
    def fetch_403(ev):
        r = requests.Response(); r.status_code = 403
        raise requests.HTTPError("403", response=r)
    out = run(fetch=fetch_403)
    assert out["status"] == "throttled" and out["scored"] == 0 and H.STATE_KEY not in env.objects


def test_transient_error_retries_then_gives_up(env):
    def fetch_timeout(ev):
        raise requests.ConnectionError("reset")
    for _ in range(H.MAX_TRIES - 1):
        assert run(fetch=fetch_timeout)["errors"] == 13
        assert json.loads(env.objects[H.STATE_KEY])["seen"] == []
    run(fetch=fetch_timeout)
    st = json.loads(env.objects[H.STATE_KEY])
    assert len(st["seen"]) == 13 and st["retries"] == {}


def test_parse_error_marks_seen_immediately(env):
    def fetch_bad(ev):
        raise ValueError("no ACCEPTANCE-DATETIME in header")
    out = run(fetch=fetch_bad)
    assert out["errors"] == 13 and run(fetch=fetch_bad)["new"] == 0


def test_overlapping_invocation_does_not_overwrite_scored_row(env):
    run()
    first = dict(env.objects)
    env.objects[H.STATE_KEY] = json.dumps({"seen": []}).encode()  # simulate a racing tick
    out = run()
    assert out["duplicate"] == 13 and out["scored"] == 0
    assert all(env.objects[k] == v for k, v in first.items() if k.startswith("scored/"))


def test_score_only_event_for_parity(env):
    out = H.handler({"score_only": [{"id": "x", "text": "t", "form": "10-Q"}]}, None)
    assert out == {"scores": {"x": {"event_type": "10-Q", "event_probs": None, "eps_up_prob": None,
                                    "model_a_sha256": None, "model_b_sha256": None}}}
