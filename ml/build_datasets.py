"""Build the Kaggle dataset (text + labels only) from cached 8-K text.

    python -m ml.build_datasets

Writes data/datasets/{task_a.jsonl.gz, task_b.jsonl.gz, folds.json} and the
committed artifacts results/phase2/{task_a_classes.json, task_a_text_sample.jsonl.gz,
folds.json, inputs_manifest.json}.
"""
import gzip
import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.labels import FEATURES, TOP8, event_type, task_b_rows  # noqa: E402
from ml.masking import ITEM_RE, mask  # noqa: E402
from ml.metrics import load_labels, predictions_csv  # noqa: E402
from ml.phase2_checks import sha256  # noqa: E402

D8 = ROOT / "data" / "8k"
OUT = ROOT / "data" / "datasets"
P2 = ROOT / "results" / "phase2"
MAX_CHARS = 6000  # ~1.5k tokens; the tokenizer cuts to 512 on Kaggle
# Walk-forward text folds: retrain every 3 years to fit the GPU quota. Model for
# block start Y trains only on rows with test_year < Y and label_ts < Jan 1 of Y.
TEXT_BLOCKS = [(2015, [2015, 2016, 2017]), (2018, [2018, 2019, 2020]),
               (2021, [2021, 2022, 2023]), (2024, [2024, 2025, 2026])]
LEAKY_BLOCK = (2021, [2021, 2022, 2023, 2024, 2025, 2026])
VAL_FRAC = 0.15


def read_doc(acc):
    p = D8 / "txt" / f"{acc}.txt.gz"
    if not p.exists():
        return None
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def body_after_cover(main: str) -> str:
    """Drop the 8-K cover page (SEC header, commission file no., checkboxes): start at the first Item header."""
    m = ITEM_RE.search(main or "")
    return main[m.start():] if m else (main or "")


def task_a_text(doc) -> str:
    return mask((body_after_cover(doc["main"]) + "\n\n" + (doc["ex99"] or ""))[:MAX_CHARS * 2])[:MAX_CHARS]


def release_text(doc) -> str:
    """Earnings press release: EX-99.1 if attached, else the 8-K body."""
    return ((doc["ex99"] or "").strip() or body_after_cover(doc["main"]))[:MAX_CHARS]


def split_a(year: int) -> str:
    return "train" if year <= 2022 else "val" if year == 2023 else "test"


def build_task_a(need):
    rows = []
    for r in need[need["task_a"]].itertuples():
        doc = read_doc(r.accession)
        if doc is None:
            continue
        text = task_a_text(doc)
        if len(text) < 50:
            continue
        y = int(r.accepted_ts[:4])
        rows.append({"accession": r.accession, "cik": r.cik, "accepted_ts": r.accepted_ts, "year": y,
                     "split": split_a(y), "items": r.items, "label": event_type(r.items), "text": text})
    return rows


def fold_spec(b: pd.DataFrame) -> dict:
    lts = pd.to_datetime(b["label_ts"], utc=True)
    folds = {"text": [], "leaky": []}
    for kind, blocks in (("text", TEXT_BLOCKS), ("leaky", [LEAKY_BLOCK])):
        for start, scored in blocks:
            cut = pd.Timestamp(year=start, month=1, day=1, tz="UTC")
            train = b[(b["test_year"] < start) & (lts < cut)]
            assert (train["test_year"] < min(scored)).all()
            folds[kind].append({"fold": f"{kind}_{start}", "train_test_years": sorted(int(v) for v in train["test_year"].unique()),
                                "scored_test_years": scored, "train_label_ts_before": cut.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                "n_train_rows": int(len(train))})
    return folds


def build_task_b(filings):
    t = task_b_rows(filings)
    rows = []
    for r in t.itertuples():
        src = read_doc(r.src_accession) if isinstance(r.src_accession, str) else None
        if src is None:
            continue
        text = release_text(src)
        if len(text) < 200:
            continue
        lk = read_doc(r.leaky_accession) if isinstance(r.leaky_accession, str) else None
        rows.append({"cik": r.cik, "ticker": r.ticker, "period_end": r.period_end, "test_year": int(r.test_year),
                     "history": bool(r.history), "cutoff_ts": r.cutoff_ts, "label_ts": r.label_ts, "label": int(r.label),
                     "src_accession": r.src_accession, "src_accepted_ts": r.src_accepted_ts,
                     "leaky_accession": r.leaky_accession if lk else None,
                     "text": text, "leaky_text": release_text(lk) if lk else None})
    b = pd.DataFrame(rows)
    bad = ~(pd.to_datetime(b["src_accepted_ts"], utc=True) < pd.to_datetime(b["cutoff_ts"], utc=True))
    assert not bad.any(), f"{int(bad.sum())} task (b) inputs not strictly before cutoff_ts"
    return t, b


def write_jsonl(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P2.mkdir(parents=True, exist_ok=True)
    filings = pd.read_parquet(D8 / "filings.parquet")
    need = pd.read_csv(D8 / "needed.csv", dtype={"cik": str})
    a = build_task_a(need)
    write_jsonl(OUT / "task_a.jsonl.gz", a)
    test = [r for r in a if r["split"] == "test"]
    sample = random.Random(0).sample(test, min(200, len(test)))
    write_jsonl(P2 / "task_a_text_sample.jsonl.gz",
                [{"accession": r["accession"], "label": r["label"], "text": r["text"][:1500]} for r in sample])
    (P2 / "task_a_classes.json").write_text(json.dumps({"classes": sorted(TOP8 + ["other"]), "rule":
        "primary item = first non-9.01 code in EDGAR items; 9.01 alone -> 9.01-only; outside top 8 -> other"}, indent=1) + "\n")

    t, b = build_task_b(filings)
    write_jsonl(OUT / "task_b.jsonl.gz", b.to_dict("records"))
    folds = fold_spec(b)
    for p in (OUT / "folds.json", P2 / "folds.json"):
        p.write_text(json.dumps(folds, indent=1) + "\n")
    lab = load_labels(ROOT)
    (P2 / "inputs_manifest.json").write_text(json.dumps({
        "predictions_csv": {"source": "/workspace/projects/sec-earnings-pipeline/results/predictions.csv",
                            "copy": "data/predictions.csv", "sha256": sha256(predictions_csv(ROOT)), "rows": int(len(lab))},
        "history_2014": {"source": str(FEATURES), "sha256": sha256(FEATURES),
                         "rows": int(t["history"].sum()), "use": "training only (test_year 2014), never scored"},
        "filings_index": {"n_8k": int(len(filings)), "n_ciks": int(filings["cik"].nunique())},
        "task_a": {"n": len(a), "by_split": pd.Series([r["split"] for r in a]).value_counts().to_dict()},
        "task_b": {"labelled_rows": int((~t["history"]).sum()), "rows_with_text": int((~b["history"]).sum()),
                   "history_rows_with_text": int(b["history"].sum()),
                   "rows_with_leaky_text": int(b["leaky_text"].notna().sum())},
    }, indent=1, sort_keys=True) + "\n")
    print(f"task a: {len(a)} rows; task b: {len(b)} rows ({int(b['history'].sum())} history)")
    for f in folds["text"] + folds["leaky"]:
        print(f["fold"], f["n_train_rows"], f["scored_test_years"])


if __name__ == "__main__":
    main()
