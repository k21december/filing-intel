"""Render README's results table from committed results/*/ JSON, with a footnote per number.

    python scripts/readme_numbers.py           # rewrite the block between the markers in README.md
    python scripts/readme_numbers.py --check   # exit 1 if README's block differs from a fresh render
    --root DIR                                 # repo copy to read/write (the gate's self-test uses this)

Every value is printed exactly as stored in the JSON (results are already rounded to 6 decimals),
so the block is byte-identical on every rerun. Key paths: dots between keys, `0`-style list
indexes, and `rows[N=1000000,k=10]` picks the one list item whose fields match.
"""
import argparse
import difflib
import json
import re
import sys
from pathlib import Path

START, END = "<!-- numbers:start -->", "<!-- numbers:end -->"

# (phase, what it measures, results file, key path, script that wrote the file)
ROWS = [
    ("1", "filings seen in the 5-min live stream run", "results/phase1/stream_run.json", "filings_seen", "stream/run_live.py"),
    ("1", "gzip text objects written to S3 raw/", "results/phase1/stream_run.json", "objects_written", "stream/run_live.py"),
    ("1", "failed events", "results/phase1/stream_run.json", "failed_events", "stream/run_live.py"),
    ("2", "(a) event type: DistilBERT macro-F1 (test)", "results/phase2/metrics.json", "task_a.macro_f1", "ml/metrics.py"),
    ("2", "(a) event type: TF-IDF + logistic macro-F1 (test)", "results/phase2/baselines.json", "task_a_tfidf_logreg.test_macro_f1", "ml/baselines.py"),
    ("2", "(a) event type: DistilBERT accuracy (test)", "results/phase2/metrics.json", "task_a.accuracy", "ml/metrics.py"),
    ("2", "(a) test filings", "results/phase2/metrics.json", "task_a.n_test", "ml/metrics.py"),
    ("2", "(b) EPS direction: text model AUC (walk-forward)", "results/phase2/metrics.json", "task_b.auc", "ml/metrics.py"),
    ("2", "(b) XGBoost AUC on the same rows", "results/phase2/metrics.json", "task_b.xgb_auc_same_rows", "ml/metrics.py"),
    ("2", "(b) AUC difference, text minus XGBoost", "results/phase2/metrics.json", "task_b.auc_diff", "ml/metrics.py"),
    ("2", "(b) difference 95% CI low (DeLong)", "results/phase2/metrics.json", "task_b.auc_diff_ci.0", "ml/metrics.py"),
    ("2", "(b) difference 95% CI high (DeLong)", "results/phase2/metrics.json", "task_b.auc_diff_ci.1", "ml/metrics.py"),
    ("2", "(b) text + XGBoost fusion AUC", "results/phase2/metrics.json", "task_b.fusion_auc", "ml/metrics.py"),
    ("2", "(b) leaky ceiling AUC (NOT a result: reads the labelled release)", "results/phase2/metrics.json", "task_b.leaky_ceiling_auc", "ml/metrics.py"),
    ("2", "(b) leakage violations", "results/phase2/metrics.json", "task_b.leakage_violations", "ml/metrics.py"),
    ("2", "(b) scored quarters", "results/phase2/metrics.json", "task_b.n_scored", "ml/metrics.py"),
    ("2", "(b) int8 ONNX AUC on a 1000-row check", "results/phase2/onnx_check.json", "eps_dir_int8.auc_int8", "ml/onnx_check.py"),
    ("2", "Kaggle T4 GPU hours, all runs", "results/phase2/gpu_time.json", "total_gpu_hours", "ml/assemble.py"),
    ("3", "correctness cases vs torch (all pass)", "results/phase3/correctness.json", "n_cases", "cuda/kaggle/run_kaggle.py"),
    ("3", "kernel ms, N=1M D=768 k=10, 1 query", "results/phase3/bench.json", "rows[N=1000000,D=768,k=10,M=1,dtype=float16].ours_median_ms", "cuda/kaggle/run_kaggle.py"),
    ("3", "torch ms, same config", "results/phase3/bench.json", "rows[N=1000000,D=768,k=10,M=1,dtype=float16].torch_median_ms", "cuda/kaggle/run_kaggle.py"),
    ("3", "kernel ms, N=1M D=768 k=10, 1024 queries", "results/phase3/bench.json", "rows[N=1000000,D=768,k=10,M=1024,dtype=float16].ours_median_ms", "cuda/kaggle/run_kaggle.py"),
    ("3", "torch ms, same config", "results/phase3/bench.json", "rows[N=1000000,D=768,k=10,M=1024,dtype=float16].torch_median_ms", "cuda/kaggle/run_kaggle.py"),
    ("3", "neighbour event-type precision@10", "results/phase3/neighbors.json", "precision_at_10", "scripts/neighbors.py"),
    ("3", "chance precision@10", "results/phase3/neighbors.json", "baseline", "scripts/neighbors.py"),
    ("4", "rows loaded into RAW.SCORED_FILINGS", "results/phase4/load.json", "snowflake_rows", "ml/load_snowflake.py"),
    ("4", "rows from the backtest", "results/phase4/load.json", "rows_by_source.backtest", "ml/load_snowflake.py"),
    ("4", "rows from the live stream", "results/phase4/load.json", "rows_by_source.stream", "ml/load_snowflake.py"),
    ("4", "rows from the Lambda", "results/phase4/load.json", "rows_by_source.lambda", "ml/load_snowflake.py"),
    ("5", "live filings scored in the window", "results/phase5/latency.json", "n", "scripts/latency_report.py"),
    ("5", "window length, hours", "results/phase5/latency.json", "window.hours", "scripts/latency_report.py"),
    ("5", "latency median, s (EDGAR accepted to scored)", "results/phase5/latency.json", "median_s", "scripts/latency_report.py"),
    ("5", "latency p95, s", "results/phase5/latency.json", "p95_s", "scripts/latency_report.py"),
    ("5", "poll gap share of total latency", "results/phase5/latency.json", "poll_gap.share_of_total_latency", "scripts/latency_report.py"),
    ("5", "Lambda invocations", "results/phase5/latency.json", "invocations", "scripts/latency_report.py"),
    ("5", "cold starts", "results/phase5/latency.json", "cold_starts", "scripts/latency_report.py"),
    ("5", "Lambda GB-seconds", "results/phase5/latency.json", "gb_seconds", "scripts/latency_report.py"),
    ("5", "image size in ECR, MB", "results/phase5/deploy.json", "ecr_size_mb", "scripts/lambda_deploy.sh"),
    ("5", "image vs local scoring, max abs diff", "results/phase5/parity.json", "max_abs_diff", "scripts/lambda_local.py"),
    ("6", "AWS cost, month to date, USD", "results/phase6/final_spend.json", "aws_cost_mtd_usd", "scripts/final_spend.sh"),
    ("6", "AWS cost, last 12 months, USD", "results/phase6/final_spend.json", "aws_cost_12mo_usd", "scripts/final_spend.sh"),
    ("6", "Snowflake FI_MON credits used", "results/phase6/final_spend.json", "sf_used_credits", "scripts/final_spend.sh"),
    ("6", "ECR images left", "results/phase6/final_spend.json", "ecr_image_count", "scripts/final_spend.sh"),
]


def get(obj, path: str):
    """Follow a key path; raise KeyError naming the first missing part."""
    for part in re.findall(r"[^.\[]+(?:\[[^\]]*\])?", path):
        m = re.fullmatch(r"([^\[]+)(?:\[([^\]]*)\])?", part)
        name, sel = m.group(1), m.group(2)
        if isinstance(obj, list) and name.isdigit():
            if int(name) >= len(obj):
                raise KeyError(part)
            obj = obj[int(name)]
        elif isinstance(obj, dict) and name in obj:
            obj = obj[name]
        else:
            raise KeyError(part)
        if sel is not None:
            want = dict(kv.split("=", 1) for kv in sel.split(","))
            hits = [o for o in obj if all(str(o.get(k)) == v for k, v in want.items())]
            if len(hits) != 1:
                raise KeyError(f"{part} matched {len(hits)} items")
            obj = hits[0]
    return obj


def fmt(v) -> str:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise TypeError(f"not a number: {v!r}")
    return json.dumps(v)  # exactly as committed


def render(root: Path) -> str:
    cache, lines, notes = {}, ["| Phase | Measure | Value |", "| --- | --- | --- |"], []
    for i, (phase, label, f, key, writer) in enumerate(ROWS, 1):
        if f not in cache:
            cache[f] = json.loads((root / f).read_text())
        v = fmt(get(cache[f], key))
        lines.append(f"| {phase} | {label} | {v} [^n{i}] |")
        notes.append(f"[^n{i}]: `{f}` key `{key}`, written by `{writer}`")
    return "\n".join([START, *lines, "", *notes, END])


def current(text: str) -> str:
    a, b = text.find(START), text.find(END)
    if a < 0 or b < a:
        sys.exit("FAIL: README numbers markers missing")
    return text[a:b + len(END)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    a = ap.parse_args()
    root = Path(a.root)
    readme = root / "README.md"
    text = readme.read_text()
    old, new = current(text), render(root)
    if a.check:
        if old != new:
            print("FAIL: README numbers block differs from a fresh render:")
            print("".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "README", "render", n=0)))
            sys.exit(1)
        print(f"ok: README numbers block equals a fresh render ({len(ROWS)} numbers)")
        return
    readme.write_text(text.replace(old, new))
    print(f"wrote {len(ROWS)} numbers into README.md")


if __name__ == "__main__":
    main()
