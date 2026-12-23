"""Graders for the phase-7 eval: answer correctness, citation correctness, retrieval recall.

Numeric gold answers are graded by parsing numbers (no LLM); free-text gold answers go to a
JUDGE_MODEL call with a strict rubric. Citations are graded by id structure only.
"""
import re

from rag.common import JUDGE_MODEL, llm_json

SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "mn": 1e6, "bn": 1e9, "m": 1e6, "b": 1e9}
# thousands-grouped or plain number; the lookbehind keeps "4.1" out of "gpt-4.1" and dates' "-03"
NUM = re.compile(
    r"(\()?(?<![\w.\-])(-)?\$?\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?:\s?((?i:thousand|million|billion|mn|bn)\b|[MB]\b))?(\))?")


def parse_numbers(text):
    """Every number in text; a number followed by a scale word appears both raw and scaled."""
    out = []
    for lp, minus, num, scale, rp in NUM.findall(text or ""):
        v = float(num.replace(",", ""))
        if minus or (lp and rp):  # accounting style: (0.15) means -0.15
            v = -v
        out.append(v)
        if scale:
            out.append(v * SCALES[scale.lower()])
    return out


JUDGE_SYSTEM = """You grade answers about SEC filings against a gold answer. Return JSON {"correct": true|false, "reason": "<one sentence>"}.
Rubric (strict):
- correct = true only if the answer states the gold fact (same entity, same event or number, same period).
- Extra correct detail is fine. Any statement contradicting the gold fact makes it incorrect.
- Saying the information was not found, refusing, or hedging without stating the gold fact is incorrect.
- Paraphrase is fine; vagueness that omits the key fact is not."""


def judge_text(question, gold_text, answer):
    out, _ = llm_json(JUDGE_SYSTEM, f"Question: {question}\nGold answer: {gold_text}\nAnswer to grade: {answer}",
                      model=JUDGE_MODEL)
    return {"correct": out.get("correct") is True, "reason": str(out.get("reason", ""))}


def answer_correct(q, ans, judge=judge_text):
    gold = q["gold"]
    if gold.get("numbers"):
        text = " ".join([ans.get("answer", "")] + [c.get("claim", "") for c in ans.get("claims", [])])
        got = parse_numbers(text)
        # magnitudes: "a net loss of $16.8 million" is the right answer to a gold value of -16,838,000
        missing = [g["value"] for g in gold["numbers"] if not any(abs(abs(x) - abs(g["value"])) <= g["tol"] for x in got)]
        return not missing, {"method": "numeric", "missing": missing}
    v = judge(q["question"], gold["answer_text"], ans.get("answer", ""))
    return bool(v["correct"]), {"method": "judge", "reason": v.get("reason", "")}


def _parse_id(i):
    """Chunk id -> ("chunk", accession, section); fact id -> ("fact", cik, concept, end); else None."""
    if i.startswith("xbrl:"):
        p = i.split(":")
        if len(p) < 6:
            return None
        # concept may carry a "us-gaap:" prefix, so take cik from the left, end from the right
        return "fact", p[1].lstrip("0"), p[-4], p[-2]
    p = i.split("#")
    return ("chunk", p[0], "#".join(p[1:-1]).strip()) if len(p) >= 3 else None


def _gold_key(s):
    if s["kind"] == "chunk":
        return "chunk", s["accession"], s["section"].strip()
    return "fact", str(s["cik"]).lstrip("0"), s["concept"].split(":")[-1], s["end"]


def _hits(q, ids):
    have = {_parse_id(i) for i in ids}
    return [_gold_key(s) in have for s in q["gold"]["sources"]]


def citation_correct(q, ans):
    claims = ans.get("claims") or []
    retrieved = set(ans.get("retrieved_ids") or [])
    cited = [c for cl in claims for c in cl.get("citations") or []]
    fabricated = [c for c in cited if c not in retrieved]
    gold_hit = _hits(q, cited)
    uncited = sum(1 for cl in claims if not cl.get("citations"))
    # no claims or any uncited claim (incl. a lone "not found") fails: gold sources always exist
    ok = bool(claims) and uncited == 0 and not fabricated and all(gold_hit)
    return ok, {"n_cited": len(cited), "n_fabricated": len(fabricated), "n_uncited_claims": uncited,
                "gold_hit": gold_hit}


def retrieval_hit(q, ans):
    return all(_hits(q, ans.get("retrieved_ids") or []))
