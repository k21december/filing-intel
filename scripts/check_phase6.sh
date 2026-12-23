#!/usr/bin/env bash
# Phase 6 gate. Exit 0 only when the Phase 6 done criteria hold.
#   (default)    everything below + live AWS: rule filing-intel-schedule DISABLED, ECR holds 1 image
#   --offline    phase 5 gate (offline); README numbers block == fresh render of results/ JSON;
#                every VERIFIED line in RESUME_FACTS.md cites existing file:key + an existing check
#                and its numbers are in that JSON; README has mermaid and no TODO/TBD;
#                final_spend.json recorded with rule DISABLED, 1 ECR image, make destroy not run;
#                secret scan over the full git history (git log -p --all)
#   --self-test  plant broken inputs in a temp copy; pass only if each is caught
# GATE_ROOT (internal) points the artifact checks at a temp copy.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="${GATE_ROOT:-$REPO}"
PY="$REPO/.venv/bin/python"
AWS="${FI_AWS:-$HOME/bin/aws}"
export AWS_REGION="${AWS_REGION:-us-east-1}" AWS_DEFAULT_REGION="${AWS_REGION:-us-east-1}"
MODE="${1:-online}"
FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
ok() { echo "ok: $*"; }

secret_scan_history() {
  local pats=(-e 'AKIA[0-9A-Z]{16}' -e "-----BEGIN (RSA |EC |OPENSSH )?PRIVATE"" KEY" -e "-----BEGIN"" RSA")
  local hits lits=()
  hits=$(git -C "$REPO" log -p --all | grep -cE "${pats[@]}")
  for v in KAGGLE_KEY HF_TOKEN; do [[ -n "${!v:-}" ]] && lits+=("${!v}"); done
  # literal secret values go to grep via stdin (-f -), never on a command line
  if [[ ${#lits[@]} -gt 0 ]]; then
    hits=$((hits + $(git -C "$REPO" log -p --all | grep -cFf <(printf '%s\n' "${lits[@]}"))))
  fi
  [[ "$hits" == 0 ]] && ok "secret scan clean over full git history" || fail "secret scan: $hits hit(s) in git log -p"
}

artifact_checks() {
  "$PY" "$REPO/scripts/readme_numbers.py" --check --root "$ROOT" || FAILS=$((FAILS + 1))
  "$PY" "$REPO/scripts/phase6_checks.py" facts "$ROOT" || FAILS=$((FAILS + 1))
  "$PY" "$REPO/scripts/phase6_checks.py" readme "$ROOT" || FAILS=$((FAILS + 1))
  "$PY" - "$ROOT/results/phase6/final_spend.json" <<'PY' || FAILS=$((FAILS + 1))
import json, sys
try:
    j = json.load(open(sys.argv[1]))
except FileNotFoundError:
    sys.exit("FAIL: results/phase6/final_spend.json missing (run scripts/final_spend.sh)")
bad = []
if j.get("eventbridge_rule_state") != "DISABLED": bad.append(f"rule {j.get('eventbridge_rule_state')}")
if j.get("ecr_image_count") != 1: bad.append(f"{j.get('ecr_image_count')} ECR images")
if j.get("make_destroy_run") is not False: bad.append("make_destroy_run not false")
if j.get("aws_cost_12mo_usd", 99) > j.get("aws_cost_limit_usd", 5): bad.append("AWS cost over limit")
if j.get("sf_used_credits", 99) > j.get("sf_credit_limit", 8): bad.append("Snowflake credits over limit")
if bad: sys.exit("FAIL: final_spend.json: " + ", ".join(bad))
print(f"ok: final_spend.json: AWS ${j['aws_cost_12mo_usd']}, {j['sf_used_credits']} credits, rule DISABLED, 1 image")
PY
}

online_checks() {
  local rule n
  rule=$("$AWS" events describe-rule --name filing-intel-schedule --query State --output text 2>&1)
  [[ "$rule" == DISABLED ]] && ok "rule filing-intel-schedule DISABLED" || fail "rule filing-intel-schedule is $rule, not DISABLED"
  n=$("$AWS" ecr describe-images --repository-name filing-intel --query 'length(imageDetails)' --output text 2>&1)
  [[ "$n" == 1 ]] && ok "ECR holds exactly 1 image" || fail "ECR holds $n image(s), want 1"
}

self_test() {
  local tmp; tmp=$(mktemp -d); trap 'rm -rf "$tmp"' RETURN
  local caught=0 planted=0
  copy() { mkdir -p "$1"; cp -r "$ROOT/README.md" "$ROOT/RESUME_FACTS.md" "$ROOT/results" "$1/"
           mkdir -p "$1/scripts"; cp "$ROOT"/scripts/check_*.sh "$1/scripts/"; }
  run() { GATE_ROOT="$1" GATE_SELFTEST_CHILD=1 bash "$REPO/scripts/check_phase6.sh" --offline 2>&1; }
  plant() {  # name, expected-reason-regex, python edit run inside the fresh copy
    local name=$1 want=$2 code=$3 d="$tmp/$1" out rc
    copy "$d"
    (cd "$d" && "$PY" -c "import pathlib, re; $code") || { echo "self-test plant $name: edit failed"; }
    out=$(run "$d"); rc=$?
    planted=$((planted + 1))
    if [[ $rc -ne 0 ]] && grep -qE "FAIL: .*$want" <<<"$out"; then
      echo "self-test caught: $name"; caught=$((caught + 1))
    else
      echo "self-test MISSED: $name (wanted /$want/)"; echo "$out" | grep FAIL | head -3
    fi
  }
  # 0. control: the unmodified copy must pass, or every "catch" below means nothing
  copy "$tmp/control"
  local out0; out0=$(run "$tmp/control") || { echo "self-test control copy FAILED:"; echo "$out0" | grep FAIL | head -5; return 1; }
  local R='p = pathlib.Path("README.md"); t = p.read_text()'
  local F='p = pathlib.Path("RESUME_FACTS.md"); t = p.read_text()'
  # 1. a README number in the generated block changed by 1 in its last digit
  plant readme_number_off "README numbers block differs" "$R
a = t.index('<!-- numbers:start -->'); m = re.compile(r'\| (\d+\.\d*[0-8]) \[\^n').search(t, a)
v = m.group(1); p.write_text(t[:m.start(1)] + v[:-1] + str(int(v[-1]) + 1) + t[m.end(1):])"
  # 2. a VERIFIED bullet citing a key that is not in its JSON
  plant missing_key "missing key no_such_key" "$F
p.write_text(t.replace('results/phase4/load.json:snowflake_rows', 'results/phase4/load.json:no_such_key', 1))"
  # 3. a VERIFIED bullet with a number that is not in its JSON (21,328 -> 21,329)
  plant number_not_in_json "number 21329 not in cited JSON" "$F
p.write_text(t.replace('Loaded 21,328 scored', 'Loaded 21,329 scored', 1))"
  # 4. a TODO in README
  plant readme_todo "contains TODO/TBD" "$R
p.write_text(t + '\nTODO: finish this section\n')"
  echo "self-test: caught $caught/$planted planted breaks"
  [[ $caught == "$planted" ]]
}

if [[ "$MODE" == --self-test ]]; then self_test; exit $?; fi

echo "== phase 6 gate ($MODE) on $ROOT =="
if [[ -z "${GATE_SELFTEST_CHILD:-}" ]]; then
  if timeout 3600 bash "$REPO/scripts/check_phase5.sh" --offline >/tmp/fi_p5.$$ 2>&1; then ok "phase 5 gate --offline"
  else tail -5 /tmp/fi_p5.$$; fail "phase 5 gate --offline"; fi
  rm -f /tmp/fi_p5.$$
  secret_scan_history
fi

artifact_checks

if [[ "$MODE" == online ]]; then
  if [[ -z "${AWS_ACCESS_KEY_ID:-}" ]]; then fail "online mode needs AWS_* env (use --offline)"
  else online_checks; fi
fi

if [[ -z "${GATE_SELFTEST_CHILD:-}" ]]; then
  self_test >/tmp/fi_selftest6.$$ 2>&1 && ok "$(tail -1 /tmp/fi_selftest6.$$)" ||
    { cat /tmp/fi_selftest6.$$; fail "self-test"; }
  rm -f /tmp/fi_selftest6.$$
fi

if [[ $FAILS -gt 0 ]]; then echo "PHASE 6 GATE: FAIL ($FAILS)"; exit 1; fi
echo "PHASE 6 GATE: PASS"
