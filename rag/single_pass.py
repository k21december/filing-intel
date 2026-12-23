"""Baseline: one retrieval (route "both") + one analyst call, no routing and no checking."""
import time

from rag import common, prompts
from rag.graph import normalize


def answer(question, log_name=None):
    from rag import retriever  # lazy, same as the graph, so tests can swap it
    t0 = time.perf_counter()
    ret = retriever.retrieve(question, route="both", log_name=log_name)
    t1 = time.perf_counter()
    out, _ = common.llm_json(prompts.ANALYST_SYSTEM, prompts.analyst_user(question, ret))
    draft = normalize(out)  # same coercion as the graph so both systems are graded on the same shape
    return {**draft, "route": "both", "retries": 0,
            "retrieved_ids": [c["id"] for c in ret["chunks"]] + [f["id"] for f in ret["facts"]],
            "flags": [],
            "trace": {"timings": [{"node": "retriever", "s": round(t1 - t0, 4)},
                                  {"node": "analyst", "s": round(time.perf_counter() - t1, 4)}],
                      "retrieval": ret.get("trace", {})}}
