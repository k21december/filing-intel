import pandas as pd

from ml.build_datasets import body_after_cover, fold_spec
from ml.fetch_8k import parse_full_submission
from ml.labels import event_type, primary_item, task_b_rows


def test_primary_item_rule():
    assert primary_item("2.02,9.01") == "2.02"
    assert primary_item("9.01,7.01") == "7.01"
    assert primary_item("9.01") == "9.01-only"
    assert event_type("3.01,9.01") == "other"
    assert event_type("") == "other"


def test_task_b_source_strictly_before_cutoff(monkeypatch):
    lab = pd.DataFrame({"cik": ["0000000001"] * 2, "ticker": ["X"] * 2, "period_end": ["2020-03-31", "2020-06-30"],
                        "cutoff_ts": ["2020-04-30T20:00:00Z", "2020-07-30T20:00:00Z"], "cutoff_source": ["8k", "8k"],
                        "label_ts": ["2020-05-05T00:00:00Z"] * 2, "label": [1, 0], "test_year": [2020, 2020]})
    monkeypatch.setattr("ml.metrics.load_labels", lambda root: lab)
    monkeypatch.setattr("ml.labels.history_rows", lambda: lab.iloc[:0].assign(history=True))
    f = pd.DataFrame({"cik": ["0000000001"] * 3, "accession": ["a-jan", "a-apr", "a-jul"],
                      "accepted_ts": ["2020-01-30T20:00:00Z", "2020-04-30T20:00:00Z", "2020-07-30T20:00:00Z"],
                      "items": ["2.02,9.01"] * 3, "primary_doc": [""] * 3})
    t = task_b_rows(f).set_index("period_end")
    # the release accepted exactly at cutoff_ts is the leaky one, never the source
    assert t.loc["2020-03-31", "src_accession"] == "a-jan"
    assert t.loc["2020-03-31", "leaky_accession"] == "a-apr"
    assert t.loc["2020-06-30", "src_accession"] == "a-apr"


def test_folds_never_train_on_scored_year():
    b = pd.DataFrame({"test_year": [2014, 2015, 2017, 2020, 2023],
                      "label_ts": ["2014-06-01", "2015-06-01", "2017-06-01", "2020-06-01", "2023-06-01"]})
    for f in sum(fold_spec(b).values(), []):
        assert all(y < min(f["scored_test_years"]) for y in f["train_test_years"])


def test_parse_full_submission_and_cover():
    raw = ("<SEC-HEADER>x</SEC-HEADER><DOCUMENT><TYPE>8-K\n<TEXT><html><p>FORM 8-K cover</p><p>Item 2.02 Results"
           "</p><p>We reported.</p></html></TEXT></DOCUMENT><DOCUMENT><TYPE>EX-99.2\n<TEXT>other</TEXT></DOCUMENT>"
           "<DOCUMENT><TYPE>EX-99.1\n<TEXT>Press release: EPS $1.00</TEXT></DOCUMENT>")
    d = parse_full_submission(raw)
    assert d["ex99"] == "Press release: EPS $1.00"
    assert body_after_cover(d["main"]).startswith("Item 2.02")


def test_fusion_never_trains_on_scored_year():
    import numpy as np
    from ml.assemble import fusion
    rng = np.random.default_rng(0)
    n = 3000
    b = pd.DataFrame({"test_year": rng.integers(2015, 2020, n), "label": rng.integers(0, 2, n),
                      "p_model": rng.random(n), "p_text": rng.random(n)})
    b["label_ts"] = pd.to_datetime(b["test_year"].astype(str) + "-06-01", utc=True)
    p, fold, folds = fusion(b)
    assert p[b["test_year"] == 2015].isna().all()  # nothing earlier to train on
    assert p[b["test_year"] > 2015].notna().all()
    for f in folds:
        assert max(f["train_test_years"]) < min(f["scored_test_years"])
