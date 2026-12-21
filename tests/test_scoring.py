"""Scoring rules with the ONNX models stubbed out (no download, no onnxruntime)."""
import numpy as np
import pytest

from ml import scoring

CLASSES = ["1.01", "2.02", "2.03", "5.02", "5.07", "7.01", "8.01", "9.01-only", "other"]
TEXT = ("<<<8-K abc8k.htm>>>\nItem 2.02 Results of Operations and Financial Condition. See exhibit.\n\n"
        "<<<EX-99.1 ex991.htm>>>\nACME reports record third quarter EPS of $1.23.")


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def fake_run(task, text):
        seen.append((task, text))
        return np.eye(len(CLASSES))[1] if task == "a" else np.array([0.3, 0.7])

    monkeypatch.setattr(scoring, "_run", fake_run)
    monkeypatch.setattr(scoring, "classes", lambda: CLASSES)
    monkeypatch.setattr(scoring, "model_sha", lambda t: t * 64)
    return seen


@pytest.mark.parametrize("form", ["10-Q", "10-Q/A", "10-q"])
def test_10q_gets_no_model_and_null_eps(calls, form):
    r = scoring.score(TEXT, form, ["2.02"])
    assert r["event_type"] == "10-Q" and r["eps_up_prob"] is None and r["event_probs"] is None
    assert calls == []


@pytest.mark.parametrize("form", ["8-K", "8-K/A"])
def test_8k_without_202_has_null_eps(calls, form):
    r = scoring.score(TEXT, form, ["8.01", "9.01"])
    assert r["event_type"] == "2.02" and r["eps_up_prob"] is None and r["model_b_sha256"] is None
    assert [t for t, _ in calls] == ["a"]


def test_8k_with_202_scores_eps_on_release(calls):
    r = scoring.score(TEXT, "8-K", ["2.02", "9.01"])
    assert r["eps_up_prob"] == 0.7 and r["model_b_sha256"] == "b" * 64
    a_text, b_text = calls[0][1], calls[1][1]
    assert "Item 2.02" not in a_text and "Results of Operations" not in a_text  # masked like Phase 2
    assert b_text.startswith("ACME reports")  # press release (EX-99.1), unmasked like Phase 2
    assert abs(sum(r["event_probs"].values()) - 1) < 1e-6


def test_other_forms_rejected(calls):
    with pytest.raises(ValueError):
        scoring.score(TEXT, "S-1", [])


def test_parse_items_both_header_styles():
    assert scoring.parse_items("<TYPE>8-K\n<ITEMS>2.02\n<ITEMS>9.01\n") == ["2.02", "9.01"]
    hdr = ("ITEM INFORMATION:\t\tResults of Operations and Financial Condition\n"
           "ITEM INFORMATION:\t\tFinancial Statements and Exhibits\n")
    assert scoring.parse_items(hdr) == ["2.02", "9.01"]
    assert scoring.parse_items("<TYPE>10-Q\n") == []


def test_split_doc_prefers_ex99_1():
    d = scoring.split_doc(TEXT.replace("<<<EX-99.1", "<<<EX-99.2 x.htm>>>\nsecond\n\n<<<EX-99.1"))
    assert d["main"].startswith("Item 2.02") and d["ex99"].startswith("ACME")
    assert scoring.split_doc("plain")["main"] == "plain"
