"""Multi-agent RAG as a LangGraph StateGraph.

START -> router -> retriever -> analyst -> fact_checker -> critic -> (analyst | retriever | END)
The critic sends flagged drafts back at most MAX_RETRIES times, then drops whatever is still flagged.
"""
import operator
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from rag import common, factcheck, prompts

MAX_RETRIES = 3
K_CHUNKS = 6
ROUTES = ("xbrl", "text", "both")
NOT_FOUND_ANSWER = "Not found in retrieved filings."


class State(TypedDict, total=False):
    question: str
    log_name: str
    route: str
    route_reason: str
    retrieval_route: str  # differs from route only after a widening retry
    k_chunks: int
    widened: bool
    retrieval: dict
    draft: dict
    flags: list
    retries: int
    goto: str  # critic's decision: "analyst" | "retriever" | "end"
    final: dict
    timings: Annotated[list, operator.add]  # append-only across nodes, so every node can log its own timing
    rounds: Annotated[list, operator.add]


def timed(name, fn):
    def run(state):
        t = time.perf_counter()
        out = fn(state)
        return {**out, "timings": [{"node": name, "s": round(time.perf_counter() - t, 4)}]}
    return run


def router(state):
    out, _ = common.llm_json(prompts.ROUTER_SYSTEM, state["question"])
    route = out.get("route") if isinstance(out, dict) else None
    if route not in ROUTES:  # "both" is the safe fallback: it retrieves everything the other routes would
        return {"route": "both", "route_reason": f"fallback: bad router output {out!r}"}
    return {"route": route, "route_reason": str(out.get("reason", ""))}


def retriever(state):
    from rag import retriever as r  # lazy: keeps the graph importable (and testable) without loading the index
    widen = state.get("goto") == "retriever"
    route = "both" if widen else state["route"]  # a missing-evidence retry may mean the router picked too narrow a source
    k = K_CHUNKS * 2 if widen else K_CHUNKS
    ret = r.retrieve(state["question"], route=route, k_chunks=k, log_name=state.get("log_name"))
    return {"retrieval": ret, "retrieval_route": route, "k_chunks": k, "widened": state.get("widened") or widen}


def normalize(out):
    """Coerce model JSON into {"answer", "claims"}; a claim-less answer becomes one uncited claim so the checker flags it."""
    out = out if isinstance(out, dict) else {}
    answer = str(out.get("answer", ""))
    claims = [{"claim": str(c.get("claim", "")), "citations": [str(x) for x in c.get("citations") or []]}
              for c in out.get("claims") or [] if isinstance(c, dict)]
    return {"answer": answer, "claims": claims or [{"claim": answer, "citations": []}]}


def analyst(state):
    retrying = state.get("retries", 0) > 0
    user = prompts.analyst_user(state["question"], state["retrieval"],
                                feedback=state.get("flags") if retrying else None,
                                previous=state.get("draft") if retrying else None)
    out, _ = common.llm_json(prompts.ANALYST_SYSTEM, user)
    return {"draft": normalize(out)}


def fact_checker(state):
    flags = factcheck.check(state["draft"], state["retrieval"])
    return {"flags": flags, "rounds": [{"retry": state.get("retries", 0), "flags": flags}]}


def critic(state):
    flags, retries = state["flags"], state.get("retries", 0)
    if not flags:
        return {"goto": "end", "final": state["draft"]}
    if retries < MAX_RETRIES:
        claims = state["draft"]["claims"]
        evidence_gap = (all(f["reason"].startswith(factcheck.MISSING) for f in flags)
                        or any(factcheck.is_not_found(c) for c in claims))
        # widen retrieval once; after that more context will not appear, so only rewriting can help
        goto = "retriever" if evidence_gap and not state.get("widened") else "analyst"
        return {"goto": goto, "retries": retries + 1}
    bad = {f["claim_idx"] for f in flags}
    kept = [c for i, c in enumerate(state["draft"]["claims"]) if i not in bad]
    final = ({"answer": " ".join(c["claim"] for c in kept), "claims": kept} if kept
             else {"answer": NOT_FOUND_ANSWER, "claims": [{"claim": NOT_FOUND_ANSWER, "citations": []}]})
    return {"goto": "end", "final": final}


def build_graph():
    g = StateGraph(State)
    for name, fn in [("router", router), ("retriever", retriever), ("analyst", analyst),
                     ("fact_checker", fact_checker), ("critic", critic)]:
        g.add_node(name, timed(name, fn))
    g.add_edge(START, "router")
    g.add_edge("router", "retriever")
    g.add_edge("retriever", "analyst")
    g.add_edge("analyst", "fact_checker")
    g.add_edge("fact_checker", "critic")
    g.add_conditional_edges("critic", lambda s: s["goto"], {"analyst": "analyst", "retriever": "retriever", "end": END})
    return g.compile()


_graph = None


def answer(question, log_name=None):
    global _graph
    _graph = _graph or build_graph()
    s = _graph.invoke({"question": question, "log_name": log_name, "retries": 0, "widened": False},
                      {"recursion_limit": 50})  # worst case 5 + 3 retries x 4 nodes = 17 steps; 50 is headroom
    ret = s["retrieval"]
    return {**s["final"], "route": s["route"], "retries": s["retries"],
            "retrieved_ids": [c["id"] for c in ret["chunks"]] + [f["id"] for f in ret["facts"]],
            "flags": s["flags"],  # [] on a clean finish; else the last round's flags, whose claims were dropped
            "trace": {"route_reason": s["route_reason"], "retrieval_route": s["retrieval_route"], "k_chunks": s["k_chunks"], "widened": s["widened"],
                      "timings": s["timings"], "rounds": s["rounds"], "retrieval": ret.get("trace", {})}}
