"""Prompt text shared by single-pass RAG and the LangGraph graph (same prompts, so the eval compares architecture)."""
import json

NOT_FOUND = "not found in retrieved filings"

ANALYST_SYSTEM = f"""You answer questions about SEC 8-K filings and XBRL financial facts.
Rules:
- Use ONLY the context below. No outside knowledge, no guesses.
- Split the answer into claims. Each claim is one fact and has at least one citation id.
- Copy citation ids exactly as they appear in square brackets in the context.
- Give numbers exactly as the context gives them, with units (e.g. "$0.45 per diluted share", "$1,234 million").
- If the context does not contain the answer, return exactly one claim "{NOT_FOUND}" with no citations.
Return JSON: {{"answer": str, "claims": [{{"claim": str, "citations": [str]}}]}}"""

ROUTER_SYSTEM = """Pick where the answer to a question about SEC filings lives.
- "xbrl": reported financial numbers for a period (EPS, revenue, net income, assets...).
- "text": what a filing says, announces or describes (events, deals, executives, guidance wording).
- "both": needs the numbers and the filing that announced them.
If the question names a specific filing (e.g. "in its 8-K filed on ..."), the answer is in that filing's text:
pick "text", or "both" if XBRL numbers could also answer it. Pick "xbrl" only when no filing is named.
Return JSON: {"route": "xbrl"|"text"|"both", "reason": str}"""

FACTCHECK_SYSTEM = """You check claims against their cited sources. For each claim decide if the cited sources
alone fully support it (entailment), including every number and unit.
supported=false if a source contradicts it or does not state it. missing_evidence=true if the cited sources
do not discuss the claim's topic at all (so better retrieval might help), false if they contradict it.
Return JSON: {"results": [{"claim_idx": int, "supported": bool, "missing_evidence": bool, "reason": str}]}"""


def fmt_chunk(c):
    return f"[{c['id']}] ({c['company']}, 8-K accepted {str(c['accepted_ts'])[:10]}, {c['section']})\n{c['text']}"


def fmt_fact(f):
    label = f" ({f['label']})" if f.get("label") else ""  # Fact has no label field yet; print it when a retriever adds one
    return (f"[{f['id']}] {f['company']} {f['concept']}{label} {f['start']}..{f['end']} fy{f['fy']} {f['fp']} "
            f"form {f['form']} filed {f['filed']}: {f['val']} {f['unit']}")


def context(chunks, facts):
    parts = [fmt_chunk(c) for c in chunks] + [fmt_fact(f) for f in facts]
    return "\n\n".join(parts) if parts else "(no sources retrieved)"


def analyst_user(question, retrieval, feedback=None, previous=None):
    u = f"Context:\n{context(retrieval['chunks'], retrieval['facts'])}\n\nQuestion: {question}"
    if feedback:  # retry: show the checker's objections and the rejected draft so the model fixes, not rewrites
        u += (f"\n\nYour previous answer:\n{json.dumps(previous)}\n\nA fact-checker flagged these problems "
              f"(claim_idx is the 0-based claim index):\n{json.dumps(feedback)}\n"
              "Fix or remove the flagged claims. Keep only claims the context supports.")
    return u
