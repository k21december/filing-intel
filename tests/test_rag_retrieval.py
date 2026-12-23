"""Retrieval layer of the phase-7 RAG. No network: common.embed is replaced by a deterministic fake."""
import datetime as dt
import hashlib

import numpy as np
import pytest

from rag import common, corpus, retriever, xbrl

AMD = "0000002488"


def fake_embed(texts):
    return np.stack([np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)).normal(size=1536)
                     for t in texts]).astype(np.float32)


def test_split_sections_synthetic():
    main = ("FORM 8-K cover page\n"
            "Item 2.02. Results of Operations\nrevenue rose\n"
            "ITEM\u00a07.01 Regulation FD\nslides\n"
            "as described in Item 2.02 above\n"          # mid-line reference: not a header
            " Item 2.02 Results (continued)\nmore\n"
            "Item 9.01 Exhibits\n99.1 press release\n")
    s = corpus.split_sections(main, "EX-99 text")
    assert [x["section"] for x in s] == ["Cover", "Item 2.02", "Item 7.01", "Item 9.01", "Exhibit 99"]
    d = {x["section"]: x["text"] for x in s}
    assert "revenue rose" in d["Item 2.02"] and "more" in d["Item 2.02"]       # repeated item merged
    assert "as described in Item 2.02 above" in d["Item 7.01"]
    assert corpus.split_sections("Item 8.01 Other\nx", "")[-1]["section"] == "Item 8.01"  # empty cover/ex99 skipped
    assert len(corpus.split_sections("Item 8.01 Other\nx", "")) == 1


def test_chunk_ids_and_overlap():
    acc = corpus.filings().query("cik == @AMD").iloc[0]["accession"]
    chs = corpus.chunks(acc)
    assert chs
    for c in chs:
        a, sec, n = c["id"].split("#")
        assert a == acc and sec == c["section"] and n.isdigit() and c["cik"] == AMD
        assert len(c["text"].split()) <= corpus.CHUNK_WORDS
    multi = [c for c in chs if c["id"].endswith("#1")]
    if multi:  # second chunk starts 40 words before the end of the first
        first = next(c for c in chs if c["id"] == multi[0]["id"][:-1] + "0")
        assert first["text"].split()[-corpus.OVERLAP_WORDS:] == multi[0]["text"].split()[:corpus.OVERLAP_WORDS]


def test_filings_corpus():
    f = corpus.filings()
    assert len(f) == 11511 and f["emb_row"].tolist() == list(range(11511))
    assert f["cik"].str.len().eq(10).all()


@pytest.mark.parametrize("q,cik", [
    ("What did Advanced Micro Devices report?", AMD),
    ("Did AAPL beat estimates?", "0000320193"),
    ("Abbott Laboratories guidance", "0000001800"),
])
def test_resolve_companies(q, cik):
    assert corpus.resolve_companies(q) == [cik]


def test_resolve_ignores_common_words():
    assert corpus.resolve_companies("What is IT spend on ALL items, and is it ON target?") == []


def test_dates_in():
    q = "filed 2023-08-03, or August 3, 2023, or Aug 3, 2023, or Sept. 5 2024"
    assert corpus.dates_in(q) == [dt.date(2023, 8, 3)] * 3 + [dt.date(2024, 9, 5)]


def test_xbrl_facts_dedup_quarterly():
    fs = xbrl.facts(AMD, ["EarningsPerShareDiluted"])
    q2 = [f for f in fs if f["end"] == "2023-07-01"]
    # 10-Q 2023 Q2 and the 2024 10-Q comparative report the same quarter: kept once, the original filing
    assert len(q2) == 1 and q2[0]["val"] == 0.02 and q2[0]["accn"] == "0000002488-23-000139"
    assert q2[0]["id"] == "xbrl:0000002488:EarningsPerShareDiluted:2023-04-02:2023-07-01:0000002488-23-000139"
    assert q2[0]["label"] and q2[0]["fp"] == "Q2"
    assert all(80 <= (dt.date.fromisoformat(f["end"]) - dt.date.fromisoformat(f["start"])).days <= 100 for f in fs)


def test_xbrl_lookup():
    top = xbrl.lookup_for_question("AMD diluted EPS reported around 2023-08-01?", [AMD])[0]
    assert (top["concept"], top["end"]) == ("EarningsPerShareDiluted", "2023-07-01")
    top = xbrl.lookup_for_question("AMD revenue in the third quarter of 2023", [AMD])[0]
    assert top["concept"].startswith("Revenue") and top["end"] == "2023-09-30"


def test_retrieve_fake_embed(monkeypatch):
    monkeypatch.setattr(common, "embed", fake_embed)
    r = retriever.retrieve("What did Advanced Micro Devices report in the 8-K filed on 2024-07-30?", "both",
                           k_filings=2, k_chunks=4)
    assert r["trace"]["resolved_ciks"] == [AMD] and r["trace"]["date_filter"]["applied"]
    for s in r["trace"]["selected"]:
        assert abs((dt.date.fromisoformat(s["accepted_ts"][:10]) - dt.date(2024, 7, 30)).days) <= 10
    sel = {s["accession"] for s in r["trace"]["selected"]}
    assert 0 < len(r["chunks"]) <= 4 and all(c["accession"] in sel and c["cik"] == AMD for c in r["chunks"])
    assert r["facts"] and all(f["cik"] == AMD for f in r["facts"])
    assert retriever.retrieve("AMD EPS on 2024-07-30", "xbrl")["chunks"] == []
