"""Fetch 8-K text from EDGAR for every CIK in sec-earnings-pipeline's predictions.

    python -m ml.fetch_8k index      # submissions JSON (+ older pages) -> data/8k/filings.parquet
    python -m ml.fetch_8k select     # which accessions tasks (a)/(b) need -> data/8k/needed.csv
    python -m ml.fetch_8k download   # full-submission .txt -> data/8k/txt/<acc>.txt.gz (resumable)

One request per filing: the full submission text file holds every document, so we
take the 8-K body and the EX-99.1 press release from it instead of fetching the
index page and each document separately (3x fewer requests at the 8 req/s cap).
All requests go through stream.edgar_feed.get, i.e. the shared token-bucket limiter
and the SEC User-Agent.
"""
import argparse
import gzip
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
D = ROOT / "data" / "8k"
SUBS = "https://data.sec.gov/submissions/{name}"
FULL_TXT = "https://www.sec.gov/Archives/edgar/data/{cik}/{nodash}/{acc}.txt"
MAX_BYTES = 40_000_000
TASK_A_SAMPLE = 30_000  # "up to ~60k": 30k halves download (~1.4 h at ~6 req/s) and GPU time; sample(30k) is a prefix of sample(60k)
TASK_A_YEARS = (2012, 2026)
SEED = 20261215


# ---------- index ----------
def _rows(block: dict, cik: str) -> list[dict]:
    out = []
    for i, form in enumerate(block.get("form", [])):
        if form != "8-K":  # amendments restate old events; skip them
            continue
        out.append({"cik": cik, "accession": block["accessionNumber"][i],
                    "accepted_ts": block["acceptanceDateTime"][i],
                    "items": block.get("items", [""] * (i + 1))[i] or "",
                    "primary_doc": block.get("primaryDocument", [""] * (i + 1))[i] or ""})
    return out


def index(ciks):
    import pandas as pd
    from stream.edgar_feed import get
    rows, fails = [], []
    for n, cik in enumerate(ciks):
        try:
            sub = json.loads(get(SUBS.format(name=f"CIK{cik}.json")))
            rows += _rows(sub["filings"]["recent"], cik)
            for f in sub["filings"].get("files", []):
                rows += _rows(json.loads(get(SUBS.format(name=f["name"]))), cik)
        except Exception as e:  # log and move on; never retry forever
            fails.append({"cik": cik, "error": repr(e)[:200]})
        if n % 50 == 0:
            print(f"index {n}/{len(ciks)} rows={len(rows)} fails={len(fails)}", flush=True)
    df = pd.DataFrame(rows).drop_duplicates("accession")
    # same convention as sec-earnings-pipeline: acceptanceDateTime parsed as UTC
    df["accepted_ts"] = pd.to_datetime(df["accepted_ts"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    D.mkdir(parents=True, exist_ok=True)
    df.to_parquet(D / "filings.parquet", index=False)
    (D / "index_failures.json").write_text(json.dumps(fails, indent=1))
    print(f"indexed {len(df)} 8-Ks for {df['cik'].nunique()} CIKs; {len(fails)} CIK failures")


# ---------- select ----------
def has_202(items: str) -> bool:
    return "2.02" in items.split(",")


def select():
    import pandas as pd
    from ml.labels import task_b_rows
    f = pd.read_parquet(D / "filings.parquet")
    b = task_b_rows(f)
    need_b = set(b["src_accession"].dropna()) | set(b["leaky_accession"].dropna())
    yr = f["accepted_ts"].str[:4].astype(int)
    pool = f[(yr >= TASK_A_YEARS[0]) & (yr <= TASK_A_YEARS[1])]
    a = pool.sample(n=min(TASK_A_SAMPLE, len(pool)), random_state=SEED)
    need = f[f["accession"].isin(need_b | set(a["accession"]))].copy()
    need["task_a"] = need["accession"].isin(set(a["accession"]))
    need["task_b"] = need["accession"].isin(need_b)  # a filing can be needed by both tasks
    need.to_csv(D / "needed.csv", index=False)
    print(f"task b: {len(b)} rows, {b['src_accession'].notna().sum()} with a prior release; "
          f"task a sample: {len(a)}; unique filings to download: {len(need)}")


# ---------- download ----------
DOC_RE = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.S | re.I)
TYPE_RE = re.compile(r"<TYPE>([^\n<]+)", re.I)
TEXT_RE = re.compile(r"<TEXT>(.*?)</TEXT>", re.S | re.I)


def parse_full_submission(raw: str) -> dict:
    """{'main': text of the 8-K document, 'ex99': text of EX-99.1 (or first EX-99.x)}."""
    from stream.edgar_feed import html_to_text
    main = ex99 = None
    ex_rank = 99
    for doc in DOC_RE.findall(raw):
        t = TYPE_RE.search(doc)
        body = TEXT_RE.search(doc)
        if not t or not body:
            continue
        typ, body = t[1].strip().upper(), body[1]
        if typ.startswith("8-K") and main is None:
            main = body
        elif typ.startswith("EX-99"):
            rank = 0 if typ in ("EX-99.1", "EX-99.01", "EX-99") else 1
            if rank < ex_rank:
                ex99, ex_rank = body, rank
    clean = (lambda s: html_to_text(s) if s and re.search(r"<(html|p|div|table|font)\b", s, re.I)
             else (s or "").strip())
    return {"main": clean(main), "ex99": clean(ex99)}


def _one(row):
    from stream.edgar_feed import get, _decode
    acc, cik = row["accession"], str(int(row["cik"]))
    out = D / "txt" / f"{acc}.txt.gz"
    try:
        raw = get(FULL_TXT.format(cik=cik, nodash=acc.replace("-", ""), acc=acc), retries=2, timeout=60)
        if len(raw) > MAX_BYTES:
            return {"accession": acc, "status": "too_big", "bytes": len(raw)}
        doc = parse_full_submission(_decode(raw))
        if not doc["main"] and not doc["ex99"]:
            return {"accession": acc, "status": "empty", "bytes": len(raw)}
        tmp = out.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            json.dump(doc, fh)
        tmp.rename(out)
        return {"accession": acc, "status": "ok", "bytes": len(raw)}
    except Exception as e:
        return {"accession": acc, "status": "error", "error": repr(e)[:200]}


def done_set() -> set:
    m = D / "manifest.jsonl"
    if not m.exists():
        return set()
    # ok/empty/too_big are final; an error is retried once on the next run, then final
    seen, errs = set(), {}
    for line in m.read_text().splitlines():
        r = json.loads(line)
        if r["status"] == "error":
            errs[r["accession"]] = errs.get(r["accession"], 0) + 1
        else:
            seen.add(r["accession"])
    return seen | {a for a, n in errs.items() if n >= 2}


def download(limit=None, workers=int(os.environ.get("FETCH_WORKERS", 8))):
    import pandas as pd
    need = pd.read_csv(D / "needed.csv", dtype={"cik": str})
    need = need.sort_values("task_b", ascending=False, kind="stable")  # task (b) filings first: they gate the headline
    (D / "txt").mkdir(parents=True, exist_ok=True)
    skip = done_set()
    todo = [r for r in need.to_dict("records") if r["accession"] not in skip][:limit]
    print(f"download: {len(todo)} to fetch, {len(skip)} already final", flush=True)
    t0, stats = time.time(), {}
    with open(D / "manifest.jsonl", "a") as man, ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(_one, todo)):
            man.write(json.dumps(res) + "\n")
            stats[res["status"]] = stats.get(res["status"], 0) + 1
            if i % 500 == 0:
                man.flush()
                print(f"{i}/{len(todo)} {stats} {i / max(time.time() - t0, 1):.1f}/s", flush=True)
    print(f"download done: {stats}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "select", "download"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.cmd == "index":
        from ml.metrics import load_labels
        index(sorted(load_labels(ROOT)["cik"].unique())[:a.limit])
    elif a.cmd == "select":
        select()
    else:
        download(a.limit)


if __name__ == "__main__":
    main()
