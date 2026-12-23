"""Fact-checker: deterministic citation/number checks plus one LLM entailment call.

check(answer_json, retrieval) -> [{"claim_idx": int, "reason": str}]
A reason starting with "missing evidence" means the cited sources do not cover the claim at all,
which tells the critic that re-retrieving (not re-writing) may help.
"""
import json
import re

from rag import common, prompts

MISSING = "missing evidence"
SCALES = (1, 1e3, 1e6, 1e9)
WORD_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
MONTHS = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
# Spans that contain digits but are not amounts: dates, Item/Exhibit numbers, form names (8-K, 10-Q).
NOT_AMOUNTS = re.compile(
    rf"\b{MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?\b|\b\d{{1,2}}\s+{MONTHS}"
    r"|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\b(?:Items?|Exhibits?)\s+\d+(?:\.\d+)?(?:\s*(?:,|and|&)\s*\d+(?:\.\d+)?)*"
    r"|\b\d+-[KQ]\b", re.I)
NUM = re.compile(r"(?<![\w.])(\()?(\$)?\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(\))?"
                 r"(?:\s*(percent|thousand|million|billion|trillion)\b|(%))?", re.I)


def parse_numbers(text):
    """Every amount in text as a float, scale words applied, "(0.12)" -> -0.12. Skips years and non-amounts."""
    out = []
    for m in NUM.finditer(NOT_AMOUNTS.sub(" ", text)):
        lp, dollar, digits, rp, word, pct = m.groups()
        word = (word or pct or "").lower()
        v = float(digits.replace(",", ""))
        if not dollar and not word and "," not in digits and "." not in digits and 1990 <= v <= 2035:
            continue  # a bare 4-digit 1990-2035 is a year, not an amount
        v *= WORD_SCALE.get(word, 1)
        out.append(-v if lp and rp else v)  # accounting negatives are written in parentheses
    return out


def close(a, b):
    a, b = abs(a), abs(b)  # sign is often in words ("a loss of $0.12"), so compare magnitudes
    return abs(a - b) <= 0.005 or abs(a - b) <= 0.005 * max(a, b)


def supported(n, values):
    # shortcut: trying every scale both ways can match an unrelated number (5 vs 5,000); the LLM entailment check backs this up
    return any(close(n * s, v) or close(n, v * s) for v in values for s in SCALES)


def is_not_found(claim):
    return prompts.NOT_FOUND in claim.get("claim", "").lower()


def deterministic(answer_json, retrieval):
    by_id = {c["id"]: c for c in retrieval["chunks"]} | {f["id"]: f for f in retrieval["facts"]}
    flags = []
    for i, cl in enumerate(answer_json.get("claims", [])):
        cites = cl.get("citations") or []
        if not cites:
            if not is_not_found(cl):
                flags.append({"claim_idx": i, "reason": "claim has no citation"})
            continue
        bad = [c for c in cites if c not in by_id]
        if bad:
            flags.append({"claim_idx": i, "reason": f"cited id not in retrieved sources: {bad}"})
        src = [by_id[c] for c in cites if c in by_id]
        values = [float(s["val"]) for s in src if "val" in s]
        values += [v for s in src if "text" in s for v in parse_numbers(s["text"])]
        missing = [n for n in parse_numbers(cl.get("claim", "")) if not supported(n, values)]
        if missing and src:  # with no real source left the fabricated-id flag already says it all
            flags.append({"claim_idx": i, "reason": f"numbers not in cited sources: {missing}"})
    return flags


def entailment(answer_json, retrieval, skip=()):
    """One LLM call: is each cited claim entailed by its cited sources? Claims in skip are already flagged."""
    by_id = {c["id"]: c for c in retrieval["chunks"]} | {f["id"]: f for f in retrieval["facts"]}
    todo = [(i, cl) for i, cl in enumerate(answer_json.get("claims", []))
            if i not in skip and any(c in by_id for c in cl.get("citations") or [])]
    if not todo:
        return []  # nothing checkable: no call, no cost
    cited = {c for _, cl in todo for c in cl["citations"] if c in by_id}
    chunks = [c for c in retrieval["chunks"] if c["id"] in cited]
    facts = [f for f in retrieval["facts"] if f["id"] in cited]
    claims = [{"claim_idx": i, "claim": cl["claim"], "citations": cl["citations"]} for i, cl in todo]
    out, _ = common.llm_json(prompts.FACTCHECK_SYSTEM,
                             f"Sources:\n{prompts.context(chunks, facts)}\n\nClaims:\n{json.dumps(claims)}")
    flags = []
    valid = {i for i, _ in todo}
    for r in out.get("results", []) if isinstance(out, dict) else []:
        # fail open on malformed rows: the deterministic checks already ran, a broken judge row must not sink a claim
        if isinstance(r, dict) and r.get("claim_idx") in valid and r.get("supported") is False:
            prefix = MISSING if r.get("missing_evidence") else "not supported by cited sources"
            flags.append({"claim_idx": r["claim_idx"], "reason": f"{prefix}: {r.get('reason', '')}"})
    return flags


def check(answer_json, retrieval):
    flags = deterministic(answer_json, retrieval)
    return flags + entailment(answer_json, retrieval, skip={f["claim_idx"] for f in flags})
