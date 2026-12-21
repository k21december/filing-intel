"""Phase 5 gate checks on committed artifacts (called by scripts/check_phase5.sh).

    phase5_checks.py latency ROOT   latency.json vs an independent recompute from latency_rows.csv
    phase5_checks.py deploy ROOT    deploy.json / parity.json sanity
Prints ok:/FAIL: lines; exit 1 on any FAIL.
"""
import csv
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

TOL = 1e-6
MIN_N = 50
bad = 0


def fail(msg):
    global bad
    bad += 1
    print(f"FAIL: {msg}")


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def pct(v, q):  # linear interpolation, same definition as numpy.percentile's default
    v = sorted(v)
    k = (len(v) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def latency(root: Path):
    d = root / "results" / "phase5"
    try:
        j = json.loads((d / "latency.json").read_text())
        rows = list(csv.DictReader(open(d / "latency_rows.csv")))
    except FileNotFoundError as e:
        return fail(f"latency artifacts missing: {e.filename}")
    ws, we = ts(j["window"]["start_utc"]), ts(j["window"]["end_utc"])
    if (we - ws).total_seconds() > 72 * 3600:
        fail(f"window longer than 72 h: {j['window']}")
    lat, before, outside = [], 0, 0
    for r in rows:
        acc, scored = ts(r["edgar_accepted_ts"]), ts(r["scored_ts"])
        x = (scored - acc).total_seconds()
        if scored <= acc:
            before += 1
        if not ws <= acc <= we:
            outside += 1
        if abs(x - float(r["latency_s"])) > TOL:
            fail(f"{r['accession']}: latency_s {r['latency_s']} != scored_ts - accepted_ts {x:.6f}")
        lat.append(x)
    if before:
        fail(f"{before} rows with scored_ts not after edgar_accepted_ts")
    if outside:
        fail(f"{outside} rows accepted outside the window {j['window']['start_utc']}..{j['window']['end_utc']}")
    n = len(lat)
    if j["n"] != n:
        fail(f"latency.json n={j['n']} but latency_rows.csv has {n} rows")
    if n < MIN_N:
        return fail(f"n = {n} < {MIN_N} scored filings")
    med, p95 = statistics.median(lat), pct(lat, 95)
    for k, v in (("median_s", med), ("p95_s", p95)):
        if abs(j[k] - v) > TOL:
            fail(f"{k} recompute mismatch: json {j[k]} vs rows {v:.6f}")
    if not bad:
        print(f"ok: latency n={n} median_s={med:.6f} p95_s={p95:.6f} recompute from rows within {TOL}; "
              f"all scored after accepted, all accepted inside window")


def deploy(root: Path):
    d = root / "results" / "phase5"
    dep = json.loads((d / "deploy.json").read_text())
    par = json.loads((d / "parity.json").read_text())
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", dep.get("image_digest", "")):
        fail(f"deploy.json image_digest malformed: {dep.get('image_digest')}")
    if not (par["pass"] and par["max_abs_diff"] <= TOL and par["n_fixtures"] >= 3):
        fail(f"parity.json: pass={par['pass']} max_abs_diff={par['max_abs_diff']} n={par['n_fixtures']}")
    if not 1024 <= dep["memory_mb"] <= 2048:
        fail(f"memory_mb {dep['memory_mb']} outside 1024-2048")
    if not bad:
        print(f"ok: deploy.json digest {dep['image_digest'][:19]}.. memory {dep['memory_mb']} MB; "
              f"RIE parity {par['n_fixtures']} fixtures max_abs_diff {par['max_abs_diff']}")


if __name__ == "__main__":
    {"latency": latency, "deploy": deploy}[sys.argv[1]](Path(sys.argv[2]))
    sys.exit(1 if bad else 0)
