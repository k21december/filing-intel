"""The RAG corpus: the 11,511 8-Ks that have phase-2 embeddings, their sections, chunks, and company names.

Section names ("Cover", "Item 2.02", "Exhibit 99") are a contract: the eval's gold citations use them.
"""
import datetime as dt
import functools
import gzip
import json
import re

import pandas as pd

from rag.common import COMPANY_TICKERS, COMPANYFACTS, EMB_A_INDEX, FILINGS_PARQUET, TXT_DIR

CHUNK_WORDS, OVERLAP_WORDS = 250, 40


@functools.lru_cache(maxsize=None)
def _tickers():
    """cik(10-digit) -> (title, [tickers]) from SEC company_tickers.json (first ticker is the primary one)."""
    out = {}
    for r in json.loads(COMPANY_TICKERS.read_text()).values():
        cik = str(r["cik_str"]).zfill(10)
        out.setdefault(cik, (r["title"], []))[1].append(r["ticker"])
    return out


@functools.lru_cache(maxsize=None)
def entity_name(cik):
    p = COMPANYFACTS / f"cik={cik}" / "companyfacts.json"
    if not p.exists():
        return ""
    return json.loads(p.read_text()).get("entityName", "") or ""


@functools.lru_cache(maxsize=None)
def filings():
    idx = pd.read_csv(EMB_A_INDEX, usecols=["accession"])
    idx["emb_row"] = range(len(idx))
    meta = pd.read_parquet(FILINGS_PARQUET, columns=["cik", "accession", "accepted_ts", "items"])
    df = idx.merge(meta.drop_duplicates("accession"), on="accession", how="left")
    assert len(df) == len(idx) and df["cik"].notna().all(), "every embedded filing needs metadata"
    df["cik"] = df["cik"].astype(str).str.zfill(10)
    t = _tickers()
    df["company"] = [t[c][0] if c in t else entity_name(c) for c in df["cik"]]
    df["ticker"] = [t[c][1][0] if c in t else "" for c in df["cik"]]
    return df[["accession", "cik", "company", "ticker", "accepted_ts", "items", "emb_row"]]


@functools.lru_cache(maxsize=None)
def _by_accession():
    return filings().set_index("accession")


# An item header starts a line: "Item 2.02", "Item 2.02.", "ITEM 2.02", "Item\u20092.02" (\s covers nbsp/thin space).
ITEM_RE = re.compile(r"(?im)^[^\S\n]*item\s*(\d{1,2})\s*\.\s*(\d{2})(?!\d)")


def split_sections(main, ex99=""):
    """Pure splitter (no I/O) so tests can feed synthetic text."""
    parts = {}
    marks = list(ITEM_RE.finditer(main or ""))
    parts["Cover"] = (main or "")[:marks[0].start()] if marks else (main or "")
    for m, nxt in zip(marks, marks[1:] + [None]):
        name = f"Item {int(m.group(1))}.{m.group(2)}"
        body = main[m.start():nxt.start() if nxt else len(main)]
        parts[name] = parts[name] + "\n" + body if name in parts else body  # repeated item -> merged
    parts["Exhibit 99"] = ex99 or ""
    return [{"section": s, "text": t.strip()} for s, t in parts.items() if t.strip()]


@functools.lru_cache(maxsize=4096)
def _doc(accession):
    with gzip.open(TXT_DIR / f"{accession}.txt.gz", "rt") as fh:
        return json.load(fh)


def sections(accession):
    d = _doc(accession)
    return split_sections(d.get("main", ""), d.get("ex99", ""))


def chunks(accession):
    meta = _by_accession().loc[accession]
    out = []
    for s in sections(accession):
        words = s["text"].split()
        step = CHUNK_WORDS - OVERLAP_WORDS
        for n, i in enumerate(range(0, max(len(words) - OVERLAP_WORDS, 1), step)):
            out.append({"id": f"{accession}#{s['section']}#{n}", "accession": accession, "cik": meta["cik"],
                        "company": meta["company"], "accepted_ts": meta["accepted_ts"], "section": s["section"],
                        "text": " ".join(words[i:i + CHUNK_WORDS]), "score": None})
    return out


# ---------- company resolution ----------
# Uppercase words that look like tickers but are ordinary finance/English words in questions.
STOP_TICKERS = set("""A I AN AM AS AT BE BY DO GO HE IF IN IS IT ME MY NO OF OK ON OR SO TO UP US WE ALL ARE AND
ANY CAN FOR HAS NEW NOW ONE OUT THE TWO WAS WHO WHY HOW DID ITS NET EPS CEO CFO COO CTO SEC USA USD GAAP FY YOY QOQ
TTM EBIT EBITDA IPO ESG AI PM UTC EST ET ITEM FORM NOTE REIT LLC INC CO CORP LTD PLC Q1 Q2 Q3 Q4 H1 H2 EX PR IR
WHAT WHEN DOES""".split())
_SUFFIX = re.compile(r"\b(the|inc|incorporated|corp|corporation|co|company|companies|ltd|limited|plc|llc|lp|l p|sa|nv|ag|se|holdings?|group|de|new|com)\b")


def norm_name(s):
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower().replace("&", " and "))
    return " ".join(_SUFFIX.sub(" ", s).split())


@functools.lru_cache(maxsize=None)
def _name_index():
    """[(normalised name, cik)] for corpus companies, from the SEC title and the companyfacts entityName."""
    t = _tickers()
    out = set()
    for cik in filings()["cik"].unique():
        for nm in (t.get(cik, ("", []))[0], entity_name(cik)):
            n = norm_name(nm)
            if len(n) >= 3:
                out.add((n, cik))
    return sorted(out, key=lambda x: -len(x[0]))


@functools.lru_cache(maxsize=None)
def _ticker_index():
    t = _tickers()
    return {tk.upper(): cik for cik in filings()["cik"].unique() for tk in t.get(cik, ("", []))[1]}


def resolve_companies(question):
    tix = _ticker_index()
    hits = []
    for m in re.finditer(r"\(([A-Z][A-Z.\-]{0,5})\)|\b([A-Z][A-Z.\-]*[A-Z])\b", question):
        tk = m.group(1) or m.group(2)
        if tk in tix and (m.group(1) or tk not in STOP_TICKERS):
            hits.append((m.start(), tix[tk]))
    # Names: whole-word match on the normalised question, longest names first so "Bank of America" beats "America".
    nq = f" {norm_name(question)} "
    taken = []
    for n, cik in _name_index():
        i = nq.find(f" {n} ")
        if i < 0 or any(a <= i < b for a, b in taken):
            continue
        # one-word names ("Target", "Visa") must be capitalised in the question to count
        if " " not in n and not re.search(rf"\b({re.escape(n.capitalize())}|{re.escape(n.upper())})\b", question):
            continue
        taken.append((i, i + len(n) + 1))
        hits.append((10_000 + i, cik))  # tickers first, then names in question order
    out = []
    for _, cik in sorted(hits):
        if cik not in out:
            out.append(cik)
    return out


# ---------- dates ----------
_MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
_MDY = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+(\d{1,2}),?\s+(\d{4})\b", re.I)


def dates_in(question):
    out = []
    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", question):
        out.append((m.start(), int(m[1]), int(m[2]), int(m[3])))
    for m in _MDY.finditer(question):
        out.append((m.start(), int(m[3]), _MONTHS[m[1][:3].lower()], int(m[2])))
    res = []
    for _, y, mo, d in sorted(out):
        try:
            res.append(dt.date(y, mo, d))
        except ValueError:  # "2023-02-30": not a date
            pass
    return res
