"""Phase 4 offline checks on committed artifacts (used by scripts/check_phase4.sh).

  python scripts/phase4_checks.py <run_results|filing_events|profiles> ROOT
Prints 'ok: ...' or 'FAIL: <reason>' lines; exit 1 on any failure.
"""
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

FAILS = []


def fail(msg):
    FAILS.append(msg)
    print(f"FAIL: {msg}")


def run_results(root: Path):
    rr = json.loads((root / "results/dbt/run_results.json").read_text())["results"]
    tests = [r for r in rr if r["unique_id"].startswith("test.")]
    bad = [f"{r['unique_id']}={r['status']}" for r in rr if r["status"] not in ("pass", "success")]
    if bad:
        fail(f"run_results: {len(bad)} failed/errored nodes: {', '.join(bad[:3])}")
    if len(tests) < 10:
        fail(f"run_results: only {len(tests)} tests (< 10)")
    if not bad and len(tests) >= 10:
        print(f"ok: run_results.json {len(rr)} nodes, {len(tests)} tests, 0 failures/errors")


def filing_events(root: Path):
    fe = pd.read_csv(root / "results/dbt/filing_events.csv", dtype=str)
    load = json.loads((root / "results/phase4/load.json").read_text())
    n0 = len(FAILS)
    dup = fe.accession[fe.accession.duplicated()]
    if len(dup):
        fail(f"filing_events: duplicate accession {dup.iloc[0]} ({len(dup)} dups)")
    if len(fe) != load["rows_after_dedupe"]:
        fail(f"filing_events: {len(fe)} rows != load.json rows_after_dedupe {load['rows_after_dedupe']}")
    q = fe[fe.form.str.startswith("10-Q") & fe.eps_up_prob.notna()]
    if len(q):
        fail(f"filing_events: {len(q)} 10-Q rows with non-NULL eps_up_prob (e.g. {q.accession.iloc[0]})")
    if len(FAILS) == n0:
        print(f"ok: filing_events.csv {len(fe)} rows = load.json rows after dedupe "
              f"({load['rows']} raw rows); unique accessions; 10-Q eps_up_prob all NULL")


def profiles(root: Path):
    text = (root / "dbt/profiles.yml").read_text()
    n0 = len(FAILS)
    for key in ("account", "user", "private_key_path", "password", "private_key"):
        for m in re.finditer(rf"^\s*{key}:\s*(.+)$", text, re.M):
            if "env_var(" not in m[1]:
                fail(f"profiles.yml: literal {key} ({m[1].strip()[:4]}...) instead of env_var()")
    for v in ("SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER"):
        val = os.environ.get(v)
        if val and len(val) > 3 and val.lower() in text.lower():
            fail(f"profiles.yml: literal value of {v}")
    if len(FAILS) == n0:
        print("ok: profiles.yml uses env_var() for account/user/private_key_path, no literals")


if __name__ == "__main__":
    {"run_results": run_results, "filing_events": filing_events, "profiles": profiles}[sys.argv[1]](Path(sys.argv[2]))
    sys.exit(1 if FAILS else 0)
