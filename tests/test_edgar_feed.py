import time
from datetime import datetime, timezone

from conftest import FIXTURES
from stream import edgar_feed as ef


def load(name):
    return (FIXTURES / name).read_bytes()


def test_parse_8k_feed_dedupes_and_keeps_allowed_forms():
    ev = ef.parse_feed(load("current_8k.atom"))
    assert len(ev) == 7  # 8 entries, one is a second party of the same accession
    assert {e["form"] for e in ev} <= ef.ALLOWED_FORMS
    assert len({e["accession"] for e in ev}) == len(ev)
    first = ev[0]
    assert first == {
        "accession": "0001628280-26-078963", "cik": "2110117", "company": "ITG, Inc./DE/",
        "form": "8-K",
        "filing_index_url": "https://www.sec.gov/Archives/edgar/data/2110117/000162828026078963/0001628280-26-078963-index.htm",
        "feed_updated_ts": "2026-12-14T22:30:30Z",
    }


def test_parse_10q_feed():
    ev = ef.parse_feed(load("current_10q.atom"))
    assert [e["form"] for e in ev] == ["10-Q"] * 6


def test_mixed_forms_filters_4a_and_keeps_filer():
    ev = ef.parse_feed(load("mixed_forms.atom"))
    assert [e["form"] for e in ev] == ["8-K", "10-Q/A"]
    assert ev[0]["company"] == "ACME HOLDINGS INC"  # Filer entry, not the Subject duplicate
    assert ev[0]["feed_updated_ts"] == "2026-12-14T21:05:00Z"  # -05:00 -> UTC


def test_acceptance_et_to_utc():
    ts = ef.parse_acceptance(load("sample.hdr.sgml").decode())
    assert ts == datetime(2026, 12, 14, 22, 30, 12, tzinfo=timezone.utc)
    # summer (EDT, UTC-4)
    assert ef.parse_acceptance("<ACCEPTANCE-DATETIME>20260701090000").hour == 13


def test_index_picks_primary_and_ex99():
    docs = ef.parse_index_documents(load("sample-index.htm").decode())
    picked = ef.pick_text_documents(docs)
    assert [(d["seq"], d["type"]) for d in picked] == [(1, "8-K"), (3, "EX-99.1")]
    assert all(d["url"].startswith("https://www.sec.gov/Archives/") for d in picked)


def test_html_to_text_strips_markup_and_hidden_xbrl():
    html = ("<html><head><title>x</title></head><body><ix:header>HIDDEN</ix:header>"
            "<p>Item&nbsp;2.02 Results</p><script>bad()</script><table><tr><td>EPS</td>"
            "<td>$1.23</td></tr></table></body></html>")
    text = ef.html_to_text(html)
    assert "HIDDEN" not in text and "bad()" not in text and "<" not in text
    assert "Item 2.02 Results" in text and "EPS $1.23" in text


def test_rate_limiter_caps_rate():
    lim = ef.RateLimiter(rate=50, burst=1)
    t0 = time.monotonic()
    for _ in range(11):
        lim.acquire()
    assert time.monotonic() - t0 >= 10 / 50 * 0.9


def test_default_limiter_under_sec_cap():
    assert ef.LIMITER.rate + ef.LIMITER.capacity <= 10  # worst 1 s window
    assert "@" in ef.USER_AGENT
