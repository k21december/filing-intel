#!/usr/bin/env bash
# Phase 4 gate. Exit 0 only when the Phase 4 done criteria hold.
#   (default)    everything below + Snowflake credit check (<= 8), `dbt test`, FI_WH suspended/idle
#   --offline    phase 3 gate (offline), pytest (scoring rules: 10-Q and non-2.02 8-K -> NULL
#                eps_up_prob), run_results.json (0 failures/errors, >= 10 tests), filing_events.csv
#                rows = load.json rows after dedupe, pandas recompute == daily_signals.csv,
#                profiles.yml has no literal account/user/key, secret scan
#   --self-test  plant broken inputs in a temp copy; pass only if each is caught
# GATE_ROOT (internal) points the checks at a temp copy during --self-test.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="${GATE_ROOT:-$REPO}"
PY="$REPO/.venv/bin/python"
MODE="${1:-online}"
FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
ok() { echo "ok: $*"; }
chk() { "$PY" "$REPO/scripts/phase4_checks.py" "$@" || FAILS=$((FAILS + 1)); }

secret_scan() {
  local pats=(-e 'AKIA[0-9A-Z]{16}' -e "-----BEGIN (RSA |EC |OPENSSH )?PRIVATE"" KEY" -e "-----BEGIN"" RSA")
  for v in KAGGLE_KEY HF_TOKEN; do [[ -n "${!v:-}" ]] && pats+=(-e "${!v}"); done
  local hits
  hits=$(git -C "$ROOT" grep -lE "${pats[@]}" 2>/dev/null || true)
  if [[ -n "$hits" ]]; then fail "secret scan hit in: $(echo $hits)"; else ok "secret scan clean"; fi
}

self_test() {
  local tmp; tmp=$(mktemp -d); trap 'rm -rf "$tmp"' RETURN
  local caught=0 planted=0
  plant() {  # name, expected-reason-regex, setup (python code run with cwd = fresh copy)
    local name=$1 want=$2 code=$3
    local d="$tmp/$name"
    mkdir -p "$d/results" "$d/dbt"
    cp -r "$REPO/results/dbt" "$REPO/results/phase4" "$d/results/" && cp "$REPO/dbt/profiles.yml" "$d/dbt/"
    (cd "$d" && "$PY" -c "import json, pathlib; $code") >/dev/null 2>&1
    local out rc; out=$(GATE_ROOT="$d" GATE_SELFTEST_CHILD=1 bash "$REPO/scripts/check_phase4.sh" --offline 2>&1); rc=$?
    planted=$((planted + 1))
    if [[ $rc -ne 0 ]] && grep -qE "FAIL: .*$want" <<<"$out"; then
      echo "self-test caught: $name"; caught=$((caught + 1))
    else
      echo "self-test MISSED: $name (wanted /$want/)"; echo "$out" | grep FAIL | head -3
    fi
  }
  local FE=results/dbt/filing_events.csv DS=results/dbt/daily_signals.csv
  # 1. a 10-Q row with a non-NULL eps_up_prob
  plant tenq_eps "10-Q rows with non-NULL eps_up_prob" "
p = pathlib.Path('$FE'); L = p.read_text().splitlines(); h = L[0].split(',')
i = next(i for i, l in enumerate(L) if ',10-Q,' in l); r = L[i].split(',')
r[h.index('eps_up_prob')] = '0.900000'; L[i] = ','.join(r); p.write_text('\n'.join(L) + '\n')"
  # 2. a duplicate accession
  plant dup_accession "duplicate accession" "
p = pathlib.Path('$FE'); L = p.read_text().splitlines(); L.insert(2, L[1]); p.write_text('\n'.join(L) + '\n')"
  # 3. one daily_signals value off by 1e-6
  plant signal_off "daily_signals recompute mismatch" "
p = pathlib.Path('$DS'); L = p.read_text().splitlines(); h = L[0].split(',')
i = next(i for i, l in enumerate(L[1:], 1) if l.split(',')[h.index('mean_eps_up_prob')])
r = L[i].split(','); c = h.index('mean_eps_up_prob'); r[c] = '%.6f' % (float(r[c]) + 1e-6)
L[i] = ','.join(r); p.write_text('\n'.join(L) + '\n')"
  # 4. run_results.json with one failed test
  plant failed_test "run_results: 1 failed" "
p = pathlib.Path('results/dbt/run_results.json'); j = json.loads(p.read_text())
next(r for r in j['results'] if r['unique_id'].startswith('test.'))['status'] = 'fail'
p.write_text(json.dumps(j))"
  # 5. profiles.yml with a hardcoded account
  plant hardcoded_account "profiles.yml: literal account" "
p = pathlib.Path('dbt/profiles.yml'); t = p.read_text()
p.write_text(t.replace(\"account: \\\"{{ env_var('SNOWFLAKE_ACCOUNT') }}\\\"\", 'account: xy12345.ca-central-1.aws'))"
  echo "self-test: caught $caught/$planted planted breaks"
  [[ $caught == "$planted" ]]
}

if [[ "$MODE" == --self-test ]]; then self_test; exit $?; fi

echo "== phase 4 gate ($MODE) on $ROOT =="
if [[ -z "${GATE_SELFTEST_CHILD:-}" ]]; then
  if timeout 1800 bash "$REPO/scripts/check_phase3.sh" --offline >/tmp/fi_p3.$$ 2>&1; then ok "phase 3 gate --offline"
  else tail -5 /tmp/fi_p3.$$; fail "phase 3 gate --offline"; fi
  rm -f /tmp/fi_p3.$$
  if (cd "$ROOT" && timeout 600 "$REPO/.venv/bin/pytest" -q -p no:cacheprovider tests >/tmp/fi_pytest.$$ 2>&1); then
    ok "pytest $(tail -1 /tmp/fi_pytest.$$)"
  else fail "pytest failed: $(tail -1 /tmp/fi_pytest.$$)"; fi
  rm -f /tmp/fi_pytest.$$
  # the scoring rules must be covered (and pass): 10-Q and 8-K without 2.02 -> NULL eps_up_prob
  n=$(cd "$ROOT" && "$REPO/.venv/bin/pytest" -q -p no:cacheprovider tests/test_scoring.py \
      -k "10q_gets_no_model_and_null_eps or 8k_without_202_has_null_eps" 2>&1 | sed -n 's/^\([0-9]*\) passed.*/\1/p')
  if [[ "${n:-0}" -ge 5 ]]; then ok "scoring rule tests: $n passed (10-Q, 8-K without 2.02)"
  else fail "scoring rule tests missing or failing (passed: ${n:-0})"; fi
fi

chk run_results "$ROOT"
chk filing_events "$ROOT"
if out=$("$PY" "$REPO/scripts/recompute_daily_signals.py" --filing-events "$ROOT/results/dbt/filing_events.csv" \
         --daily-signals "$ROOT/results/dbt/daily_signals.csv" 2>&1); then ok "$out"
else fail "daily_signals recompute mismatch: $(echo "$out" | head -1)"; fi
chk profiles "$ROOT"
"$PY" - "$ROOT" <<'PYEOF' || FAILS=$((FAILS + 1))
import json, sys, pathlib
c = json.loads((pathlib.Path(sys.argv[1]) / "results/phase4/credits.json").read_text())
if c["credits_after"] > 8:
    print(f"FAIL: credits.json credits_after {c['credits_after']} > 8"); sys.exit(1)
print(f"ok: credits.json before {c['credits_before']} after {c['credits_after']} (limit 8)")
PYEOF
secret_scan

if [[ "$MODE" == online ]]; then
  if [[ -z "${SNOWFLAKE_ACCOUNT:-}" ]]; then fail "online mode needs SNOWFLAKE_* env (use --offline)"
  elif ! c=$(timeout 120 "$PY" "$REPO/scripts/sf_credits.py" 2>&1); then fail "credit check: $c"
  else
    ok "$c"
    if DBT_PROFILES_DIR="$REPO/dbt" timeout 900 "$REPO/.venv/bin/dbt" test --project-dir "$REPO/dbt" >/tmp/fi_dbt.$$ 2>&1; then
      ok "dbt test: $(grep -o 'PASS=[0-9]* WARN=[0-9]* ERROR=[0-9]*' /tmp/fi_dbt.$$ | tail -1)"
    else fail "dbt test: $(grep -E 'Done\.|ERROR|FAIL' /tmp/fi_dbt.$$ | tail -3)"; fi
    rm -f /tmp/fi_dbt.$$
    if s=$(timeout 120 "$PY" "$REPO/scripts/sf_credits.py" --suspend 2>&1); then ok "$s (suspended or adaptive-idle)"
    else fail "FI_WH not suspended: $(echo "$s" | tail -1)"; fi
  fi
fi

if [[ -z "${GATE_SELFTEST_CHILD:-}" ]]; then
  self_test >/tmp/fi_selftest4.$$ 2>&1 && ok "$(tail -1 /tmp/fi_selftest4.$$)" ||
    { cat /tmp/fi_selftest4.$$; fail "self-test"; }
  rm -f /tmp/fi_selftest4.$$
fi

if [[ $FAILS -gt 0 ]]; then echo "PHASE 4 GATE: FAIL ($FAILS)"; exit 1; fi
echo "PHASE 4 GATE: PASS"
