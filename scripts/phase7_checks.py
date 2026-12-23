"""Phase 7 artifact checks (used by scripts/check_phase7.sh).

    python scripts/phase7_checks.py artifacts ROOT   # questions, per-system results/summaries, comparison, RESUME_FACTS
    python scripts/phase7_checks.py selftest ROOT    # plant 4 breaks in a temp copy; each must be caught

Summary metrics are recomputed here from the jsonl rows (not via rag.eval.summarize), so a bug in the
eval's summary code cannot vouch for itself.
"""
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

SYSTEMS = ["single_pass", "graph"]
TYPES = {"xbrl", "text", "both"}
METRICS = [("answer_accuracy",), ("citation_accuracy",), ("latency_median_s", "latency_p95_s"), ("cost_per_question_usd",)]
DELTA_KEYS = ["answer_accuracy", "citation_accuracy", "latency_median_s", "cost_per_question_usd"]
CHECK = "bash scripts/check_phase7.sh --offline"


def jsonl(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def check_artifacts(root: Path) -> list[str]:
    d, fails = root / "results" / "phase7", []
    qp = d / "questions.jsonl"
    if not qp.exists():
        return ["results/phase7/questions.jsonl missing"]
    qs = jsonl(qp)
    qids = [q["qid"] for q in qs]
    sha = hashlib.sha256(qp.read_bytes()).hexdigest()
    if len(qs) != 50 or len(set(qids)) != 50:
        fails.append(f"questions.jsonl has {len(qs)} rows / {len(set(qids))} unique qids, want 50/50")
    fails += [f"question {q['qid']} bad type {q.get('type')}" for q in qs if q.get("type") not in TYPES]
    fails += [f"question {q['qid']} has no gold source" for q in qs if not q.get("gold", {}).get("sources")]
    sums = {}
    for s in SYSTEMS:
        rp, sp = d / f"{s}_results.jsonl", d / f"{s}_summary.json"
        if not rp.exists() or not sp.exists():
            fails.append(f"{rp.name} or {sp.name} missing")
            continue
        rows, summ = jsonl(rp), json.loads(sp.read_text())
        sums[s] = summ
        rq = [r["qid"] for r in rows]
        if len(rq) != len(set(rq)) or set(rq) != set(qids):
            fails.append(f"{rp.name}: {len(rq)} rows, qids differ from questions.jsonl")
        if summ.get("questions_sha256") != sha:
            fails.append(f"{sp.name}: questions_sha256 != sha256(questions.jsonl)")
        if summ.get("n") != 50:
            fails.append(f"{sp.name}: n={summ.get('n')}, want 50")
        if rows:
            lat = [r["latency_s"] for r in rows]
            want = {"answer_accuracy": np.mean([bool(r["answer_correct"]) for r in rows]),
                    "citation_accuracy": np.mean([bool(r["citation_correct"]) for r in rows]),
                    "latency_median_s": np.median(lat), "latency_p95_s": np.percentile(lat, 95),
                    "cost_per_question_usd": np.mean([r["cost_usd"] for r in rows])}
            for k, v in want.items():
                if not isinstance(summ.get(k), (int, float)) or abs(summ[k] - v) > 1e-6:
                    fails.append(f"{sp.name}: {k}={summ.get(k)} but rows give {v:.6f}")
    cp = d / "comparison.json"
    if not cp.exists():
        fails.append("comparison.json missing")
    elif len(sums) == 2:
        c = json.loads(cp.read_text())
        for s in SYSTEMS:
            if c.get(s) != sums[s]:
                fails.append(f"comparison.json[{s}] != {s}_summary.json")
        for k in DELTA_KEYS:
            got = c.get("delta_graph_minus_single_pass", {}).get(k)
            if got is None or abs(got - (sums["graph"][k] - sums["single_pass"][k])) > 1e-6:
                fails.append(f"comparison.json delta {k}={got} does not match summaries")
    fails += check_facts(root)
    if not fails:
        print("ok: phase 7 artifacts: 50 questions, both systems' rows and summaries agree, comparison matches")
    return fails


def check_facts(root: Path) -> list[str]:
    p = root / "RESUME_FACTS.md"
    if not p.exists():
        return ["RESUME_FACTS.md missing"]
    fails, cited = [], set()
    for ln, line in enumerate(p.read_text().splitlines(), 1):
        if "LangGraph" in line and not line.startswith("- **VERIFIED**"):
            fails.append(f"RESUME_FACTS.md:{ln} LangGraph line is not VERIFIED")
        if not line.startswith("- **VERIFIED**") or "results/phase7/" not in line:
            continue
        if CHECK not in line:
            fails.append(f"RESUME_FACTS.md:{ln} phase-7 VERIFIED line lacks check: {CHECK}")
        cited |= set(re.findall(r"results/phase7/(\w+)_summary\.json:(\w+)", line))
    for s in SYSTEMS:
        for alts in METRICS:
            if not any((s, k) in cited for k in alts):
                fails.append(f"RESUME_FACTS.md: no phase-7 VERIFIED line cites results/phase7/{s}_summary.json:{'|'.join(alts)}")
    return fails


def selftest(root: Path) -> list[str]:
    tmp = Path(tempfile.mkdtemp())
    try:
        def copy(name):
            c = tmp / name
            shutil.copytree(root / "results" / "phase7", c / "results" / "phase7")
            shutil.copy(root / "RESUME_FACTS.md", c / "RESUME_FACTS.md")
            return c
        ctrl = check_artifacts(copy("control"))
        if ctrl:  # an unmodified copy must pass, or every "catch" below means nothing
            return ["self-test control copy failed: " + ctrl[0]]

        def drop_row(c):
            p = c / "results/phase7/graph_results.jsonl"
            p.write_text("".join(p.read_text().splitlines(True)[1:]))

        def bump_acc(c):
            p = c / "results/phase7/single_pass_summary.json"
            j = json.loads(p.read_text())
            j["answer_accuracy"] = round(j["answer_accuracy"] + 0.02, 6)
            p.write_text(json.dumps(j, indent=1) + "\n")

        def edit_questions(c):
            p = c / "results/phase7/questions.jsonl"
            ls = p.read_text().splitlines(True)
            q = json.loads(ls[0])
            q["question"] += " (edited)"
            p.write_text(json.dumps(q) + "\n" + "".join(ls[1:]))

        def drop_fact(c):
            p = c / "RESUME_FACTS.md"
            p.write_text("".join(l for l in p.read_text().splitlines(True)
                                 if not (l.startswith("- **VERIFIED**") and "results/phase7/" in l)))

        caught = 0
        for f in [drop_row, bump_acc, edit_questions, drop_fact]:
            c = copy(f.__name__)
            f(c)
            if check_artifacts(c):
                caught += 1
                print(f"self-test caught: {f.__name__}")
            else:
                print(f"self-test MISSED: {f.__name__}")
        print(f"self-test: caught {caught}/4 planted breaks")
        return [] if caught == 4 else [f"self-test caught only {caught}/4"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    what, root = sys.argv[1], Path(sys.argv[2])
    fails = {"artifacts": check_artifacts, "selftest": selftest}[what](root)
    for f in fails:
        print(f"FAIL: {f}")
    sys.exit(1 if fails else 0)
