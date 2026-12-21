"""scripts/latency_report.py pure functions (no AWS)."""
import importlib.util
from datetime import datetime, timezone

import pytest

from conftest import ROOT

spec = importlib.util.spec_from_file_location("latency_report", ROOT / "scripts" / "latency_report.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)

START = datetime(2026, 12, 22, 13, 0, tzinfo=timezone.utc)
END = datetime(2026, 12, 22, 15, 0, tzinfo=timezone.utc)


def obj(acc, accepted, scored, form="8-K"):
    return {"accession": acc, "cik": "0000000001", "form": form, "event_type": "2.02", "eps_up_prob": 0.5,
            "edgar_accepted_ts": accepted, "feed_updated_ts": accepted, "fetched_ts": "2026-12-22T13:30:20.000000Z",
            "scored_ts": scored}


def test_rows_latency_and_exclusion():
    objs = [obj("a", "2026-12-22T13:30:00.000000Z", "2026-12-22T13:30:45.500000Z"),
            obj("b", "2026-12-22T12:59:59.000000Z", "2026-12-22T13:01:00.000000Z")]  # before window
    rows, excluded = L.rows_from(objs, START, END)
    assert excluded == 1 and len(rows) == 1
    assert rows[0]["latency_s"] == 45.5 and rows[0]["poll_gap_s"] == 20.0


def test_stats_linear_percentiles():
    s = L.stats(range(1, 101))
    assert s["n"] == 100 and s["median_s"] == 50.5 and s["p95_s"] == pytest.approx(95.05)


def test_parse_reports_cold_and_warm():
    msgs = [(1766408400000, "REPORT RequestId: x\tDuration: 714.97 ms\tBilled Duration: 1685 ms\t"
                            "Memory Size: 1536 MB\tMax Memory Used: 92 MB\tInit Duration: 969.21 ms"),
            (1766408460000, "REPORT RequestId: y\tDuration: 400.00 ms\tBilled Duration: 400 ms\t"
                            "Memory Size: 1536 MB\tMax Memory Used: 480 MB\t"),
            (1766408470000, "START RequestId: z")]
    rep = L.parse_reports(msgs)
    s = L.invocation_summary(rep)
    assert s["invocations"] == 2 and s["cold_starts"] == 1
    assert s["cold_init_ms_median"] == 969.21 and s["warm_duration_ms_median"] == 400.0
    assert s["gb_seconds"] == pytest.approx((1.685 + 0.4) * 1.5)
