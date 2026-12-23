"""Phase-7 eval: run single_pass and/or graph over results/phase7/questions.jsonl and grade them.

    python -m rag.eval --system single_pass|graph|both [--limit N] [--out results/phase7] [--resume]
    python -m rag.eval --compare [--out results/phase7]

Questions run one at a time (no concurrency) so latency is honest. The system's cost is metered per
question; the judge's cost is metered separately and never added to the system's cost.
"""
import argparse
import hashlib
import json
import time
import traceback
from pathlib import Path

import numpy as np

from rag import grade
from rag.common import CHAT_MODEL, RESULTS, Meter, reset_meter, use_meter

JUDGE = grade.judge_text  # module attr so tests can swap in a fake
DELTA_KEYS = ["answer_accuracy", "citation_accuracy", "latency_median_s", "cost_per_question_usd"]


def get_system(name):
    """Lazy import: the systems pull in models/indexes, and tests replace this function."""
    from rag import retriever
    retriever.embed_a("warmup")  # load model (a) and the corpus once, outside the timed loop (fair to whichever runs first)
    if name == "single_pass":
        from rag.single_pass import answer
        return lambda q: answer(q["question"])
    if name == "graph":
        from rag.graph import answer
        return lambda q: answer(q["question"], log_name=f"{q['qid']}_graph")
    raise ValueError(name)


def r6(x):
    return round(float(x), 6)


def run_one(system_fn, q):
    meter, err = Meter(), None
    tok = use_meter(meter)
    t0 = time.perf_counter()
    try:
        ans = system_fn(q)
    except Exception:
        ans, err = {}, traceback.format_exc(limit=3)
    latency = time.perf_counter() - t0
    reset_meter(tok)
    row = {"qid": q["qid"], "type": q["type"], "question": q["question"],
           **{k: ans.get(k, d) for k, d in [("answer", ""), ("claims", []), ("route", None), ("retries", 0),
                                            ("retrieved_ids", []), ("flags", [])]},
           "latency_s": r6(latency), "cost_usd": r6(meter.usd), "tokens_in": meter.tokens_in,
           "tokens_out": meter.tokens_out, "llm_calls": meter.calls}
    jm = Meter()
    jt = use_meter(jm)
    try:
        if err:  # a crashed question counts as wrong on every metric
            row.update(answer_correct=False, answer_detail={}, citation_correct=False, citation_detail={},
                       retrieval_hit=False)
        else:
            ac, ad = grade.answer_correct(q, ans, judge=JUDGE)
            cc, cd = grade.citation_correct(q, ans)
            row.update(answer_correct=ac, answer_detail=ad, citation_correct=cc, citation_detail=cd,
                       retrieval_hit=grade.retrieval_hit(q, ans))
    finally:
        reset_meter(jt)
    row.update(judge_cost_usd=r6(jm.usd), error=err)
    return row


def summarize(system, rows, questions_sha):
    mean = lambda xs: r6(np.mean(xs)) if xs else 0.0  # noqa: E731
    lat = [r["latency_s"] for r in rows]
    s = {"system": system, "chat_model": CHAT_MODEL, "n": len(rows),
         "answer_accuracy": mean([r["answer_correct"] for r in rows]),
         "citation_accuracy": mean([r["citation_correct"] for r in rows]),
         "retrieval_recall": mean([r["retrieval_hit"] for r in rows]),
         "latency_median_s": r6(np.median(lat)), "latency_p95_s": r6(np.percentile(lat, 95)),
         "latency_mean_s": mean(lat),
         "cost_per_question_usd": mean([r["cost_usd"] for r in rows]),
         "cost_total_usd": r6(sum(r["cost_usd"] for r in rows)),
         "judge_cost_total_usd": r6(sum(r["judge_cost_usd"] for r in rows)),
         "by_type": {t: {"n": len(g), "answer_accuracy": mean([r["answer_correct"] for r in g]),
                         "citation_accuracy": mean([r["citation_correct"] for r in g])}
                     for t in sorted({r["type"] for r in rows}) for g in [[r for r in rows if r["type"] == t]]},
         "errors": sum(1 for r in rows if r["error"]),
         "questions_sha256": questions_sha}
    if system == "graph":
        s.update(route_accuracy=mean([r["route"] == r["type"] for r in rows]),
                 mean_retries=mean([r["retries"] or 0 for r in rows]),
                 share_retried=mean([(r["retries"] or 0) > 0 for r in rows]))
    return s


def run(system, out, limit=None, resume=False):
    qpath = out / "questions.jsonl"
    qsha = hashlib.sha256(qpath.read_bytes()).hexdigest()
    questions = [json.loads(l) for l in qpath.read_text().splitlines() if l.strip()][:limit]
    rpath = out / f"{system}_results.jsonl"
    rows = [json.loads(l) for l in rpath.read_text().splitlines() if l.strip()] if resume and rpath.exists() else []
    done = {r["qid"] for r in rows}
    fn = get_system(system)
    with rpath.open("a" if resume else "w") as f:
        for q in questions:
            if q["qid"] in done:
                continue
            row = run_one(fn, q)
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()  # saved per question, so --resume can pick up after a crash
            print(f"{system} {q['qid']} ans={row['answer_correct']} cit={row['citation_correct']} "
                  f"{row['latency_s']:.1f}s ${row['cost_usd']:.4f}" + (" ERROR" if row["error"] else ""), flush=True)
    s = summarize(system, rows, qsha)
    (out / f"{system}_summary.json").write_text(json.dumps(s, indent=1) + "\n")
    return s


def compare(out):
    sp = json.loads((out / "single_pass_summary.json").read_text())
    g = json.loads((out / "graph_summary.json").read_text())
    c = {"single_pass": sp, "graph": g, "delta_graph_minus_single_pass": {k: r6(g[k] - sp[k]) for k in DELTA_KEYS}}
    (out / "comparison.json").write_text(json.dumps(c, indent=1) + "\n")
    return c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["single_pass", "graph", "both"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args(argv)
    if not a.system and not a.compare:
        ap.error("give --system and/or --compare")
    for s in (["single_pass", "graph"] if a.system == "both" else [a.system] if a.system else []):
        print(json.dumps(run(s, a.out, a.limit, a.resume), indent=1))
    if a.compare:
        print(json.dumps(compare(a.out)["delta_graph_minus_single_pass"], indent=1))


if __name__ == "__main__":
    main()
