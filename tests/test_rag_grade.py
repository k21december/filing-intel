"""Phase 7 grader + eval-harness tests. No network: the judge and both systems are fakes."""
import hashlib
import json

import numpy as np
import pytest

from rag import eval as ev
from rag.grade import answer_correct, citation_correct, parse_numbers, retrieval_hit

ACC = "0000320193-24-000081"
CHUNK = f"{ACC}#Item 2.02#3"
FACT = "xbrl:320193:us-gaap:Revenues:2024-04-01:2024-06-29:0000320193-24-000081"
Q = {"qid": "q01", "type": "both", "question": "Apple Q3 revenue?",
     "gold": {"answer_text": "$85.8 billion", "numbers": [{"value": 85.8e9, "tol": 0.05e9}],
              "sources": [{"kind": "chunk", "accession": ACC, "section": "Item 2.02"},
                          {"kind": "fact", "cik": "0000320193", "concept": "Revenues", "end": "2024-06-29"}]}}


def ans(text="Revenue was $85.8 billion.", cites=(CHUNK, FACT), retrieved=(CHUNK, FACT, "x#Item 1.01#0")):
    return {"answer": text, "claims": [{"claim": text, "citations": list(cites)}], "route": "both",
            "retries": 0, "retrieved_ids": list(retrieved), "flags": [], "trace": {}}


def test_parse_numbers():
    assert 1.2e9 in parse_numbers("$1.2 billion")
    assert -0.15 in parse_numbers("EPS was (0.15)")
    assert 1234.5 in parse_numbers("1,234.5")
    assert {3.0, 3e6} <= set(parse_numbers("$3M"))
    assert -2.5e6 in parse_numbers("a loss of ($2.5 million)")
    assert 4.1 not in parse_numbers("gpt-4.1") and -3.0 not in parse_numbers("2024-03-31")


def test_answer_correct_numeric_and_judge():
    assert answer_correct(Q, ans())[0]
    ok, d = answer_correct(Q, ans("Revenue was $80.0 billion."))
    assert not ok and d["missing"] == [85.8e9]
    q = {**Q, "gold": {**Q["gold"], "numbers": []}}
    seen = []
    fake = lambda qq, g, a: seen.append((qq, g, a)) or {"correct": True, "reason": "ok"}  # noqa: E731
    assert answer_correct(q, ans(), judge=fake)[0] and seen[0][1] == "$85.8 billion"


def test_citation_correct():
    ok, d = citation_correct(Q, ans())
    assert ok and d["n_cited"] == 2 and d["gold_hit"] == [True, True]
    ok, d = citation_correct(Q, ans(cites=(CHUNK, FACT, "made#Item 9#9")))  # fabricated id
    assert not ok and d["n_fabricated"] == 1
    ok, d = citation_correct(Q, ans(cites=(CHUNK,)))  # missing gold fact
    assert not ok and d["gold_hit"] == [True, False]
    ok, _ = citation_correct(Q, ans(cites=(f"{ACC}#Item 2.02#7", FACT), retrieved=(f"{ACC}#Item 2.02#7", FACT)))
    assert ok  # any chunk n of the right filing+section matches
    a = ans()
    a["claims"].append({"claim": "uncited", "citations": []})
    assert not citation_correct(Q, a)[0]
    assert not citation_correct(Q, {**ans(), "claims": []})[0]


def test_retrieval_hit():
    assert retrieval_hit(Q, ans(cites=()))
    assert not retrieval_hit(Q, ans(retrieved=(CHUNK,)))


def test_eval_summary_math(tmp_path, monkeypatch):
    qs = [{**Q, "qid": f"q{i:02d}", "type": t} for i, t in enumerate(["xbrl", "text", "both", "xbrl"])]
    qp = tmp_path / "questions.jsonl"
    qp.write_text("".join(json.dumps(q) + "\n" for q in qs))
    from rag import common

    def fake_system(name):
        def run(q):
            common._charge("gpt-4.1-mini", 1000, 100)  # cost lands on the system's meter
            if q["qid"] == "q03":
                raise RuntimeError("boom")
            good = q["qid"] != "q01"
            return {**(ans() if good else ans("no idea", cites=())), "route": q["type"] if good else "xbrl",
                    "retries": 1 if q["qid"] == "q02" else 0}
        return run
    monkeypatch.setattr(ev, "get_system", fake_system)
    monkeypatch.setattr(ev, "JUDGE", lambda *a: pytest.fail("numeric gold must not call the judge"))
    s = ev.run("graph", tmp_path)
    rows = [json.loads(l) for l in (tmp_path / "graph_results.jsonl").read_text().splitlines()]
    assert [r["answer_correct"] for r in rows] == [True, False, True, False]
    assert rows[3]["error"] and rows[3]["cost_usd"] > 0
    assert s["n"] == 4 and s["answer_accuracy"] == 0.5 and s["citation_accuracy"] == 0.5 and s["errors"] == 1
    assert s["cost_per_question_usd"] == round(4 * (1000 * 0.4 + 100 * 1.6) / 1e6 / 4, 6)
    lat = [r["latency_s"] for r in rows]
    assert s["latency_p95_s"] == round(float(np.percentile(lat, 95)), 6)
    assert s["route_accuracy"] == 0.5 and s["mean_retries"] == 0.25 and s["share_retried"] == 0.25
    assert s["by_type"]["xbrl"] == {"n": 2, "answer_accuracy": 0.5, "citation_accuracy": 0.5}
    assert s["questions_sha256"] == hashlib.sha256(qp.read_bytes()).hexdigest()
    # resume: drop the last row, rerun, it only reruns that qid
    (tmp_path / "graph_results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:3]))
    assert ev.run("graph", tmp_path, resume=True)["n"] == 4
    ev.run("single_pass", tmp_path)
    c = ev.compare(tmp_path)
    assert c["delta_graph_minus_single_pass"]["answer_accuracy"] == 0.0
