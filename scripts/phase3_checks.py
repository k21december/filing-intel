"""Structured checks for scripts/check_phase3.sh. Each failure prints 'FAIL: <reason>' and exits 1.

    python scripts/phase3_checks.py <check> <root>      check in {correctness, bench, readme, neighbors}
    python scripts/phase3_checks.py table <root>        print the README bench table rendered from bench.json
"""
import hashlib
import itertools
import json
import sys
from pathlib import Path

P3 = "results/phase3"
GRID = {"N": [1000, 10000, 100000, 1000000], "D": [384, 768], "k": [1, 10, 64], "M": [1, 64, 1024]}
DTYPES = ["float16", "float32"]
EDGE_KINDS = {"k_gt_n", "odd_d", "unaligned", "ties"}
START, END = "<!-- phase3-bench-table:start -->", "<!-- phase3-bench-table:end -->"


def fail(msg):
    print(f"FAIL: {msg}")
    sys.exit(1)


def load(root, name):
    p = Path(root, P3, name)
    if not p.exists():
        fail(f"missing {P3}/{name}")
    return json.loads(p.read_text())


def cu_sha(root):
    return hashlib.sha256(Path(root, "cuda/topk_cosine.cu").read_bytes()).hexdigest()


def fresh(root, name, d):
    if d.get("cu_sha256") != cu_sha(root):
        fail(f"stale results: sha256 of cuda/topk_cosine.cu != {name} cu_sha256 (rerun cuda/kaggle/push.sh)")
    if not d.get("gpu"):
        fail(f"{name} has no gpu name")


def correctness(root):
    c = load(root, "correctness.json")
    fresh(root, "correctness.json", c)
    if c.get("error"):
        fail(f"correctness.json records an error: {c['error'][-200:]}")
    tol = {"float16": 1e-3, "float32": 1e-5}
    for x in c["cases"]:
        name = f"{x['kind']} {x['dtype']} N={x['N']} D={x['D']} k={x['k']} M={x['M']}"
        if x["kind"] == "ties":
            if x["got"] != x["expected"] or not x["pass"]:
                fail(f"correctness: case {name} tie order {x['got']} != {x['expected']}")
            continue
        if x.get("rows_bad", 1) != 0 or x["rows_exact"] + x["rows_tie"] != x["M"]:
            fail(f"correctness: case {name} has mismatching indices (rows_bad={x.get('rows_bad')})")
        if not x["pass"] or not x.get("sorted_desc"):
            fail(f"correctness: case {name} not passing")
        if x["kout"] != min(x["k"], x["N"]) or x["tol"] != tol[x["dtype"]]:
            fail(f"correctness: case {name} has wrong kout/tol")
    have = {(x["N"], x["D"], x["k"], x["M"], x["dtype"]) for x in c["cases"] if x["kind"] == "random"}
    missing = [cfg for cfg in itertools.product(*GRID.values(), DTYPES) if cfg not in have]
    if missing:
        fail(f"correctness: {len(missing)} grid configs missing, e.g. {missing[0]}")
    real = {(x["k"], x["dtype"]) for x in c["cases"] if x["kind"] == "real"}
    if real != set(itertools.product(GRID["k"], DTYPES)):
        fail(f"correctness: real-embedding cases incomplete: {sorted(real)}")
    kinds = {x["kind"] for x in c["cases"]}
    if not EDGE_KINDS <= kinds:
        fail(f"correctness: edge cases missing: {sorted(EDGE_KINDS - kinds)}")
    if not c.get("all_pass"):
        fail("correctness: all_pass is false")
    print(f"ok: correctness {len(c['cases'])} cases pass on {c['gpu']}, max_abs_err "
          f"{max(x['max_abs_err'] for x in c['cases'])}")


def bench(root):
    b = load(root, "bench.json")
    fresh(root, "bench.json", b)
    if b.get("error"):
        fail(f"bench.json records an error: {b['error'][-200:]}")
    if (b.get("warmup"), b.get("runs")) != (10, 50):
        fail("bench: expected 10 warmup + 50 timed runs")
    have = {}
    for r in b["rows"]:
        for m in ("ours", "torch") + (("faiss",) if b["faiss"]["available"] else ()):
            for s in ("median", "p95"):
                v = r.get(f"{m}_{s}_ms")
                if not isinstance(v, (int, float)) or v <= 0:
                    fail(f"bench: row N={r['N']} D={r['D']} k={r['k']} M={r['M']} lacks {m}_{s}_ms")
        have[(r["N"], r["D"], r["k"], r["M"])] = r
    missing = [cfg for cfg in itertools.product(*GRID.values()) if cfg not in have]
    if missing:
        fail(f"bench: {len(missing)} configs missing, e.g. {missing[0]}")
    print(f"ok: bench {len(b['rows'])} configs on {b['gpu']}, faiss available={b['faiss']['available']}")


def fmt(v):
    return "n/a" if v is None else f"{v:.3f}"


def table(bench_json):
    faiss = bench_json["faiss"]["available"]
    head = ["N", "D", "M", "k", "ours median ms", "ours p95 ms", "torch median ms", "torch p95 ms"]
    head += ["faiss median ms", "faiss p95 ms"] if faiss else []
    head += ["torch / ours"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in sorted(bench_json["rows"], key=lambda r: (r["D"], r["N"], r["M"], r["k"])):
        cells = [f"{r['N']:,}", str(r["D"]), str(r["M"]), str(r["k"]), fmt(r["ours_median_ms"]),
                 fmt(r["ours_p95_ms"]), fmt(r["torch_median_ms"]), fmt(r["torch_p95_ms"])]
        if faiss:
            cells += [fmt(r.get("faiss_median_ms")), fmt(r.get("faiss_p95_ms"))]
        cells.append(f"{r['torch_median_ms'] / r['ours_median_ms']:.2f}x")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def readme_block(text):
    if START not in text or END not in text:
        return None
    return text.split(START, 1)[1].split(END, 1)[0].strip("\n")


def readme(root):
    got = readme_block(Path(root, "README.md").read_text())
    want = table(load(root, "bench.json"))
    if got != want:
        diff = next((f"{a!r} vs {b!r}" for a, b in zip((got or "").splitlines(), want.splitlines()) if a != b),
                    "missing block or different row count")
        fail(f"README bench table differs from bench.json (python scripts/plot_bench.py rewrites it): {diff}")
    print("ok: README bench table matches bench.json")


def neighbors(root):
    n = load(root, "neighbors.json")
    fresh(root, "neighbors.json", n)
    for key in ("precision_at_10", "baseline", "embeddings_sha256"):
        if key not in n:
            fail(f"neighbors.json lacks {key}")
    if not 0 <= n["baseline"] < n["precision_at_10"] <= 1:
        fail(f"neighbors: precision_at_10 {n['precision_at_10']} not above baseline {n['baseline']}")
    if len(n.get("examples", [])) != 5:
        fail("neighbors: expected 5 example queries")
    print(f"ok: neighbors precision@10 {n['precision_at_10']} vs baseline {n['baseline']}")


if __name__ == "__main__":
    check, root = sys.argv[1], sys.argv[2]
    if check == "table":
        print(table(load(root, "bench.json")))
    else:
        globals()[check](root)
