#!/usr/bin/env bash
# Phase 5 gate. Exit 0 only when the Phase 5 done criteria hold.
#   (default)    everything below + live AWS: rule filing-intel-schedule DISABLED, ECR repo holds
#                exactly 1 image, Lambda tagged project=filing-intel and running the digest in
#                results/phase5/deploy.json (and ECR's one image is that digest)
#   --offline    phase 4 gate (offline), pytest, latency.json n >= 50 and median/p95 recompute from
#                latency_rows.csv to 1e-6, every row scored after accepted and accepted inside the
#                window, deploy.json/parity.json sanity, secret scan
#   --self-test  plant broken inputs in a temp copy; pass only if each is caught
# GATE_ROOT (internal) points the checks at a temp copy; FI_AWS swaps the aws CLI for a stub.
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
chk() { "$PY" "$REPO/scripts/phase5_checks.py" "$@" || FAILS=$((FAILS + 1)); }

secret_scan() {
  local pats=(-e 'AKIA[0-9A-Z]{16}' -e "-----BEGIN (RSA |EC |OPENSSH )?PRIVATE"" KEY" -e "-----BEGIN"" RSA")
  for v in KAGGLE_KEY HF_TOKEN; do [[ -n "${!v:-}" ]] && pats+=(-e "${!v}"); done
  local hits
  hits=$(git -C "$REPO" grep -lE "${pats[@]}" 2>/dev/null || true)
  if [[ -n "$hits" ]]; then fail "secret scan hit in: $(echo $hits)"; else ok "secret scan clean"; fi
}

online_checks() {
  local want rule n ecr_digest uri tag
  want=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['image_digest'])" "$ROOT/results/phase5/deploy.json")
  rule=$("$AWS" events describe-rule --name filing-intel-schedule --query State --output text 2>&1)
  [[ "$rule" == DISABLED ]] && ok "rule filing-intel-schedule DISABLED" || fail "rule filing-intel-schedule is $rule, not DISABLED"
  n=$("$AWS" ecr describe-images --repository-name filing-intel --query 'length(imageDetails)' --output text 2>&1)
  ecr_digest=$("$AWS" ecr describe-images --repository-name filing-intel --query 'imageDetails[0].imageDigest' --output text 2>&1)
  if [[ "$n" == 1 && "$ecr_digest" == "$want" ]]; then ok "ECR holds exactly 1 image = deploy.json digest"
  else fail "ECR holds $n image(s), first $ecr_digest; deploy.json digest $want"; fi
  uri=$("$AWS" lambda get-function --function-name filing-intel-scorer --query Code.ResolvedImageUri --output text 2>&1)
  [[ "$uri" == *"@$want" ]] && ok "Lambda image digest matches deploy.json" || fail "Lambda digest mismatch: runs $uri, deploy.json $want"
  tag=$("$AWS" lambda get-function --function-name filing-intel-scorer --query Tags.project --output text 2>&1)
  [[ "$tag" == filing-intel ]] && ok "Lambda tagged project=filing-intel" || fail "Lambda project tag is '$tag'"
}

self_test() {
  local tmp; tmp=$(mktemp -d); trap 'rm -rf "$tmp"' RETURN
  local digest; digest=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['image_digest'])" "$ROOT/results/phase5/deploy.json")
  # stub aws: a healthy deployment unless $tmp/<case>/rule_state says otherwise
  cat >"$tmp/aws" <<EOF
#!/bin/bash
case "\$*" in
  *describe-rule*) cat "\$STUB_DIR/rule_state" 2>/dev/null || echo DISABLED ;;
  *"length(imageDetails)"*) echo 1 ;;
  *imageDigest*) echo $digest ;;
  *ResolvedImageUri*) echo "272423022309.dkr.ecr.us-east-1.amazonaws.com/filing-intel@$digest" ;;
  *Tags.project*) echo filing-intel ;;
  *) exit 1 ;;
esac
EOF
  chmod +x "$tmp/aws"
  local caught=0 planted=0
  plant() {  # name, expected-reason-regex, setup (python, cwd = fresh copy of results/phase5)
    local name=$1 want=$2 code=$3
    local d="$tmp/$name"
    mkdir -p "$d/results"
    cp -r "$ROOT/results/phase5" "$d/results/"
    (cd "$d/results/phase5" && "$PY" -c "import csv, json, pathlib; $code") >/dev/null 2>&1
    local out rc; out=$(GATE_ROOT="$d" GATE_SELFTEST_CHILD=1 FI_AWS="$tmp/aws" STUB_DIR="$d" \
                        bash "$REPO/scripts/check_phase5.sh" online 2>&1); rc=$?
    planted=$((planted + 1))
    if [[ $rc -ne 0 ]] && grep -qE "FAIL: .*$want" <<<"$out"; then
      echo "self-test caught: $name"; caught=$((caught + 1))
    else
      echo "self-test MISSED: $name (wanted /$want/)"; echo "$out" | grep FAIL | head -3
    fi
  }
  local ROWS='L = list(csv.DictReader(open("latency_rows.csv"))); H = list(L[0])'
  local SAVE='w = csv.DictWriter(open("latency_rows.csv", "w", newline=""), fieldnames=H, lineterminator="\n"); w.writeheader(); w.writerows(L)'
  # 0. control: the unmodified copy must pass (otherwise every "catch" below is meaningless)
  local out0; out0=$(GATE_ROOT="$tmp/control" GATE_SELFTEST_CHILD=1 FI_AWS="$tmp/aws" STUB_DIR="$tmp/control" \
    bash -c "mkdir -p $tmp/control/results && cp -r '$ROOT/results/phase5' $tmp/control/results/ && bash '$REPO/scripts/check_phase5.sh' online" 2>&1) \
    || { echo "self-test control copy FAILED:"; echo "$out0" | grep FAIL | head -5; return 1; }
  # 1. a row scored before it was accepted
  plant scored_before_accepted "rows with scored_ts not after edgar_accepted_ts" "$ROWS
L[0]['scored_ts'] = '2000-01-01T00:00:00.000000Z'
$SAVE"
  # 2. p95 in latency.json off by 1e-3
  plant p95_off "p95_s recompute mismatch" "
p = pathlib.Path('latency.json'); j = json.loads(p.read_text()); j['p95_s'] = round(j['p95_s'] + 1e-3, 6)
p.write_text(json.dumps(j))"
  # 3. only 49 rows (n = 49 in both files)
  plant n49 "n = 49 < 50" "$ROWS
L = L[:49]
p = pathlib.Path('latency.json'); j = json.loads(p.read_text()); j['n'] = 49; p.write_text(json.dumps(j))
$SAVE"
  # 4. deploy.json digest differs from what Lambda/ECR run
  plant digest_mismatch "Lambda digest mismatch" "
p = pathlib.Path('deploy.json'); j = json.loads(p.read_text()); j['image_digest'] = 'sha256:' + '0' * 64
p.write_text(json.dumps(j))"
  # 5. the schedule left ENABLED (stubbed aws response)
  plant rule_enabled "rule filing-intel-schedule is ENABLED" "
pathlib.Path('../../rule_state').write_text('ENABLED\n')"
  echo "self-test: caught $caught/$planted planted breaks"
  [[ $caught == "$planted" ]]
}

if [[ "$MODE" == --self-test ]]; then self_test; exit $?; fi

echo "== phase 5 gate ($MODE) on $ROOT =="
if [[ -z "${GATE_SELFTEST_CHILD:-}" ]]; then
  if timeout 2400 bash "$REPO/scripts/check_phase4.sh" --offline >/tmp/fi_p4.$$ 2>&1; then ok "phase 4 gate --offline"
  else tail -5 /tmp/fi_p4.$$; fail "phase 4 gate --offline"; fi
  rm -f /tmp/fi_p4.$$
  if (cd "$REPO" && timeout 600 "$REPO/.venv/bin/pytest" -q -p no:cacheprovider tests >/tmp/fi_pytest.$$ 2>&1); then
    ok "pytest $(tail -1 /tmp/fi_pytest.$$)"
  else fail "pytest failed: $(tail -1 /tmp/fi_pytest.$$)"; fi
  rm -f /tmp/fi_pytest.$$
  secret_scan
fi

chk latency "$ROOT"
chk deploy "$ROOT"

if [[ "$MODE" == online ]]; then
  if [[ -z "${GATE_SELFTEST_CHILD:-}" && -z "${AWS_ACCESS_KEY_ID:-}" ]]; then fail "online mode needs AWS_* env (use --offline)"
  else online_checks; fi
fi

if [[ -z "${GATE_SELFTEST_CHILD:-}" ]]; then
  self_test >/tmp/fi_selftest5.$$ 2>&1 && ok "$(tail -1 /tmp/fi_selftest5.$$)" ||
    { cat /tmp/fi_selftest5.$$; fail "self-test"; }
  rm -f /tmp/fi_selftest5.$$
fi

if [[ $FAILS -gt 0 ]]; then echo "PHASE 5 GATE: FAIL ($FAILS)"; exit 1; fi
echo "PHASE 5 GATE: PASS"
