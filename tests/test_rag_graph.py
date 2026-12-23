"""RAG graph + single-pass + fact-checker tests. No network: the LLM and the retriever are fakes."""
import types

import pytest

import rag
from rag import common, factcheck, graph, prompts, single_pass
from rag.factcheck import parse_numbers

CHUNK = {"id": "0001#Item 2.02#0", "accession": "0001", "cik": "1", "company": "Acme", "accepted_ts": "2024-04-25T16:05:00",
         "section": "Item 2.02", "text": "Acme reported revenue of $1,234.5 million and diluted EPS of $0.45 for Q1 2024.",
         "score": 0.9}
FACT = {"id": "xbrl:1:EarningsPerShareDiluted:2024-01-01:2024-03-31:0001", "cik": "1", "company": "Acme",
        "concept": "EarningsPerShareDiluted", "unit": "USD/shares", "val": 0.45, "start": "2024-01-01",
        "end": "2024-03-31", "fy": 2024, "fp": "Q1", "form": "10-Q", "accn": "0001", "filed": "2024-04-30"}
RET = {"route": "both", "chunks": [CHUNK], "facts": [FACT], "trace": {}}
GOOD = {"answer": "EPS was $0.45.", "claims": [{"claim": "Diluted EPS was $0.45.", "citations": [FACT["id"]]}]}
FAKE_ID = {"answer": "EPS was $0.45.", "claims": [{"claim": "Diluted EPS was $0.45.", "citations": ["0009#Item 8.01#3"]}]}


class FakeLLM:
    def __init__(self, analyst_outputs, router_out=None):
        self.analyst_outputs = list(analyst_outputs)
        self.router_out = router_out if router_out is not None else {"route": "xbrl", "reason": "EPS number"}
        self.calls = []

    def __call__(self, system, user, **kw):
        self.calls.append(system)
        if system == prompts.ROUTER_SYSTEM:
            return self.router_out, 0.0
        if system == prompts.ANALYST_SYSTEM:  # repeat the last scripted draft once the script runs out
            return (self.analyst_outputs.pop(0) if len(self.analyst_outputs) > 1 else self.analyst_outputs[0]), 0.0
        if system == prompts.FACTCHECK_SYSTEM:
            return {"results": []}, 0.0  # judge finds nothing; deterministic checks drive these tests
        raise AssertionError("unexpected prompt")

    def n(self, system):
        return sum(s == system for s in self.calls)


@pytest.fixture
def fake(monkeypatch):
    def install(analyst_outputs, router_out=None):
        llm = FakeLLM(analyst_outputs, router_out)
        monkeypatch.setattr(common, "llm_json", llm)
        llm.retrieve_calls = []

        def retrieve(question, route="both", k_filings=3, k_chunks=6, log_name=None):
            llm.retrieve_calls.append({"route": route, "k_chunks": k_chunks})
            return RET
        # a fake module, so tests never import the real retriever (index, models)
        monkeypatch.setattr(rag, "retriever", types.SimpleNamespace(retrieve=retrieve), raising=False)
        return llm
    return install


# ---- number parser ----

@pytest.mark.parametrize("text,want", [
    ("revenue of $1.2 billion", [1.2e9]),
    ("1,234 shares", [1234.0]),
    ("net loss per share (0.12)", [-0.12]),
    ("margin up 12%", [12.0]),
    ("EPS $0.45", [0.45]),
    ("$1,234.5 million", [1234.5e6]),
    ("on March 31, 2024 in fiscal 2023", []),
    ("2024-03-31 and 3/31/2024", []),
    ("Items 2.02 and 9.01 of the 8-K, Exhibit 99.1", []),
    ("a $2,000 bonus", [2000.0]),
])
def test_parse_numbers(text, want):
    assert parse_numbers(text) == pytest.approx(want)


# ---- deterministic checks ----

def flags_for(claim, cites):
    return factcheck.deterministic({"claims": [{"claim": claim, "citations": cites}]}, RET)


def test_det_supported_by_fact_and_chunk():
    assert flags_for("Diluted EPS was $0.45.", [FACT["id"]]) == []
    assert flags_for("Revenue was $1.2345 billion.", [CHUNK["id"]]) == []  # scale words normalised on both sides
    assert flags_for("Revenue was 1,234.5 in millions.", [CHUNK["id"]]) == []


def test_det_flags():
    assert "no citation" in flags_for("EPS was $0.45.", [])[0]["reason"]
    assert flags_for("Not found in retrieved filings.", []) == []
    assert "not in retrieved" in flags_for("EPS was $0.45.", ["0009#Item 8.01#3"])[0]["reason"]
    assert "numbers not in cited" in flags_for("Diluted EPS was $0.52.", [FACT["id"]])[0]["reason"]
    assert flags_for("Diluted EPS was $0.451.", [FACT["id"]]) == []  # within 0.005 absolute


# ---- graph ----

def test_clean_answer_ends_with_zero_retries(fake):
    llm = fake([GOOD])
    a = graph.answer("What was Acme's Q1 2024 diluted EPS?")
    assert a["retries"] == 0 and a["flags"] == [] and a["claims"] == GOOD["claims"]
    assert a["route"] == "xbrl" and a["trace"]["route_reason"] == "EPS number"
    assert set(a["retrieved_ids"]) == {CHUNK["id"], FACT["id"]}
    assert {t["node"] for t in a["trace"]["timings"]} == {"router", "retriever", "analyst", "fact_checker", "critic"}
    assert llm.n(prompts.ANALYST_SYSTEM) == 1


def test_fabricated_id_is_sent_back_and_fixed(fake):
    llm = fake([FAKE_ID, GOOD])
    a = graph.answer("What was Acme's Q1 2024 diluted EPS?")
    assert a["retries"] == 1 and a["flags"] == [] and a["claims"] == GOOD["claims"]
    assert "not in retrieved" in a["trace"]["rounds"][0]["flags"][0]["reason"]
    assert llm.n(prompts.ANALYST_SYSTEM) == 2 and len(llm.retrieve_calls) == 1


def test_never_fixed_stops_at_three_and_drops_claims(fake):
    mixed = {"answer": "x", "claims": [GOOD["claims"][0], FAKE_ID["claims"][0]]}
    llm = fake([mixed])
    a = graph.answer("q")
    assert a["retries"] == graph.MAX_RETRIES == 3
    assert llm.n(prompts.ANALYST_SYSTEM) == 4  # first draft + 3 retries
    assert a["claims"] == GOOD["claims"] and a["answer"] == GOOD["claims"][0]["claim"]
    assert len(a["flags"]) == 1 and a["flags"][0]["claim_idx"] == 1

    fake([FAKE_ID])
    a = graph.answer("q")
    assert a["retries"] == 3 and a["answer"] == graph.NOT_FOUND_ANSWER and a["claims"][0]["citations"] == []


def test_missing_evidence_widens_retrieval_once(fake, monkeypatch):
    llm = fake([GOOD])
    monkeypatch.setattr(factcheck, "entailment",
                        lambda *a, **k: [{"claim_idx": 0, "reason": "missing evidence: topic absent"}])
    a = graph.answer("q")
    assert llm.retrieve_calls == [{"route": "xbrl", "k_chunks": 6}, {"route": "both", "k_chunks": 12}]
    assert a["retries"] == 3 and a["trace"]["widened"]


def test_router_fallback(fake):
    fake([GOOD], router_out={"route": "everything"})
    a = graph.answer("q")
    assert a["route"] == "both" and a["trace"]["route_reason"].startswith("fallback")


# ---- single pass ----

def test_single_pass_one_llm_call(fake):
    llm = fake([FAKE_ID])
    a = single_pass.answer("q")
    assert len(llm.calls) == 1 and llm.calls[0] == prompts.ANALYST_SYSTEM
    assert a["route"] == "both" and a["retries"] == 0 and a["claims"] == FAKE_ID["claims"]
    assert llm.retrieve_calls == [{"route": "both", "k_chunks": 6}]
