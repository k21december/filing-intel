"""XBRL facts from SEC companyfacts, and a deterministic (no LLM) lookup for a question."""
import datetime as dt
import functools
import json
import re

from rag import corpus
from rag.common import COMPANYFACTS

DEFAULT_CONCEPTS = ["EarningsPerShareDiluted", "EarningsPerShareBasic", "Revenues",
                    "RevenueFromContractWithCustomerExcludingAssessedTax", "NetIncomeLoss",
                    "OperatingIncomeLoss", "GrossProfit"]


@functools.lru_cache(maxsize=256)
def _companyfacts(cik):
    p = COMPANYFACTS / f"cik={cik}" / "companyfacts.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _days(start, end):
    return (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days


def facts(cik, concepts=None, end=None, fy=None, fp=None, quarterly_only=True):
    cik = str(cik).zfill(10)
    gaap = _companyfacts(cik).get("facts", {}).get("us-gaap", {})
    company = corpus._tickers().get(cik, (corpus.entity_name(cik), []))[0]
    best = {}
    for concept in concepts or DEFAULT_CONCEPTS:
        c = gaap.get(concept)
        if not c:
            continue
        for unit, rows in c["units"].items():
            for r in rows:
                start = r.get("start")
                if end and r["end"] != end:
                    continue
                if quarterly_only and start and not 80 <= _days(start, r["end"]) <= 100:
                    continue
                key = (concept, start, r["end"], r["val"])
                if key not in best or r["filed"] < best[key]["filed"]:  # keep the original 10-Q/10-K
                    best[key] = {"id": f"xbrl:{cik}:{concept}:{start or ''}:{r['end']}:{r['accn']}", "cik": cik,
                                 "company": company, "concept": concept, "label": c.get("label") or concept,
                                 "unit": unit, "val": r["val"], "start": start, "end": r["end"], "fy": r.get("fy"),
                                 "fp": r.get("fp"), "form": r.get("form"), "accn": r["accn"], "filed": r["filed"]}
    # fy/fp filter after dedup: a later filing restates the same period under its own fy/fp
    return sorted((f for f in best.values() if (fy is None or f["fy"] == fy) and (fp is None or f["fp"] == fp)),
                  key=lambda f: (f["end"], f["concept"]))


# question words -> concepts they ask about (ranking boost only)
_CONCEPT_WORDS = [
    (r"\bdiluted\b", ["EarningsPerShareDiluted"]),
    (r"\bbasic\b", ["EarningsPerShareBasic"]),
    (r"\beps\b|earnings per share|per share", ["EarningsPerShareDiluted", "EarningsPerShareBasic"]),
    (r"revenue|\bsales\b|top line", ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"]),
    (r"net (income|loss|earnings)|profit\b", ["NetIncomeLoss"]),
    (r"operating (income|loss|profit)", ["OperatingIncomeLoss"]),
    (r"gross (profit|margin)", ["GrossProfit"]),
]
_ORD = {"first": "Q1", "1st": "Q1", "second": "Q2", "2nd": "Q2", "third": "Q3", "3rd": "Q3", "fourth": "Q4", "4th": "Q4"}


def periods_in(question):
    """[(fy, fp)] from "Q3 2023", "2023 Q3", "Q3 FY2023", "third quarter of 2023", "fiscal 2023 third quarter"."""
    q = question.lower()
    out = []
    for m in re.finditer(r"\bq([1-4])\s*(?:of\s*)?(?:fy|fiscal\s*(?:year\s*)?)?\s*'?(\d{4}|\d{2})\b", q):
        out.append((m[2], f"Q{m[1]}"))
    for m in re.finditer(r"\b(?:fy|fiscal\s*(?:year\s*)?)?\s*(\d{4})\s*q([1-4])\b", q):
        out.append((m[1], f"Q{m[2]}"))
    o = "|".join(_ORD)
    for m in re.finditer(rf"\b({o})\s+(?:fiscal\s+)?quarter\s+(?:of\s+)?(?:fiscal\s+(?:year\s+)?|fy\s*)?(\d{{4}})\b", q):
        out.append((m[2], _ORD[m[1]]))
    for m in re.finditer(rf"\b(?:fiscal\s+(?:year\s+)?|fy\s*)?(\d{{4}})(?:'s)?\s+({o})(?:\s+fiscal)?\s+quarter\b", q):
        out.append((m[1], _ORD[m[2]]))
    res = []
    for y, fp in out:
        y = int(y) + (2000 if len(y) == 2 else 0)
        if (y, fp) not in res:
            res.append((y, fp))
    return res


def lookup_for_question(question, ciks, k=12):
    dates = corpus.dates_in(question)
    periods = periods_in(question)
    wanted = [c for pat, cs in _CONCEPT_WORDS if re.search(pat, question, re.I) for c in cs]
    cands = sorted((f for cik in ciks for f in facts(cik)), key=lambda f: f["end"], reverse=True)  # recent first on ties

    def near(f):  # days from period end back to the question date, if within ~100 days (else None)
        e = dt.date.fromisoformat(f["end"])
        ds = [(d - e).days for d in dates if 0 <= (d - e).days <= 100]
        return min(ds) if ds else None

    if dates or periods:
        hit = [f for f in cands if (f["fy"], f["fp"]) in periods or near(f) is not None]
        # nothing in the window (e.g. the period has no quarterly fact): keep the closest periods instead
        cands = hit or sorted(cands, key=lambda f: min(abs((d - dt.date.fromisoformat(f["end"])).days)
                                                       for d in dates) if dates else 0)[:k]

    def rank(f):
        n = near(f) if dates else None
        return ((f["fy"], f["fp"]) not in periods,           # exact fiscal quarter named in the question
                n is None, n or 0,                           # then the period that ended closest before the date
                wanted.index(f["concept"]) if f["concept"] in wanted else len(wanted),  # asked-for concept
                DEFAULT_CONCEPTS.index(f["concept"]), f["cik"])
    return sorted(cands, key=rank)[:k]

