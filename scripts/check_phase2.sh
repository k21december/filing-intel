#!/usr/bin/env bash
# Phase 2 gate. Exit 0 only when the Phase 2 done criteria hold.
#   (default)    everything below + live check of the private HF model repo
#   --offline    phase 1 gate (offline), pytest, recompute metrics from committed
#                per-row predictions, leakage + fold checks, secret scan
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
chk() { (cd "$REPO" && "$PY" -m ml.phase2_checks "$@") || FAILS=$((FAILS + 1)); }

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
    mkdir -p "$d" && tar -C "$REPO" --exclude=.venv --exclude=.terraform --exclude=.state --exclude=.build \
      --exclude=./data/8k --exclude=./data/kaggle_out --exclude=./data/datasets --exclude=./data/models -cf - . | tar -C "$d" -xf -
    (cd "$d" && "$PY" -c "import pandas as pd, json, gzip; $code") >/dev/null 2>&1
    local out rc; out=$(GATE_ROOT="$d" GATE_SELFTEST_CHILD=1 bash "$REPO/scripts/check_phase2.sh" --offline 2>&1); rc=$?
    planted=$((planted + 1))
    if [[ $rc -ne 0 ]] && grep -qE "FAIL: .*$want" <<<"$out"; then
      echo "self-test caught: $name"; caught=$((caught + 1))
    else
      echo "self-test MISSED: $name (wanted /$want/)"; echo "$out" | grep FAIL | head -3
    fi
  }
  local B=results/phase2/task_b_predictions.csv.gz
  # 1. a task (b) row whose source release was accepted exactly at cutoff_ts
  plant src_at_cutoff "leakage: 1 rows with source accepted_ts >= cutoff_ts" "
from ml.metrics import load_labels
b = pd.read_csv('$B', dtype={'cik': str, 'period_end': str}); b['cik'] = b['cik'].str.zfill(10)
lab = load_labels(__import__('pathlib').Path('.')).set_index(['cik', 'period_end'])['cutoff_ts']
b.loc[0, 'src_accepted_ts'] = lab[(b.loc[0, 'cik'], b.loc[0, 'period_end'])]
b.to_csv('$B', index=False)"
  # 2. fold manifest where a text fold trains on its own scored year
  plant fold_own_year "fold manifest: text fold .* trains on test_year" "
p = 'results/phase2/folds.json'; f = json.load(open(p))
f['text'][-1]['train_test_years'].append(max(f['text'][-1]['scored_test_years']))
json.dump(f, open(p, 'w'))"
  # 3. metrics.json with the headline AUC nudged by 1e-4
  plant auc_nudged "metrics.json does not recompute: .task_b.auc" "
p = 'results/phase2/metrics.json'; m = json.load(open(p)); m['task_b']['auc'] += 1e-4
json.dump(m, open(p, 'w'))"
  # 4. an unmasked 'Item 2.02' in a task (a) text sample
  plant unmasked_item "unmasked item header in task_a sample" "
p = 'results/phase2/task_a_text_sample.jsonl.gz'; rows = [json.loads(l) for l in gzip.open(p, 'rt')]
rows[0]['text'] = 'Item 2.02 ' + rows[0]['text']
gzip.open(p, 'wt').write(''.join(json.dumps(r) + '\n' for r in rows))"
  echo "self-test: caught $caught/$planted planted breaks"
  [[ $caught == "$planted" ]]
}

if [[ "$MODE" == --self-test ]]; then self_test; exit $?; fi

echo "== phase 2 gate ($MODE) on $ROOT =="
if [[ -z "${GATE_SELFTEST_CHILD:-}" ]]; then
  if bash "$REPO/scripts/check_phase1.sh" --offline >/tmp/fi_p1.$$ 2>&1; then ok "phase 1 gate --offline"
  else tail -5 /tmp/fi_p1.$$; fail "phase 1 gate --offline"; fi
  rm -f /tmp/fi_p1.$$
  if (cd "$ROOT" && "$REPO/.venv/bin/pytest" -q -p no:cacheprovider tests >/tmp/fi_pytest.$$ 2>&1); then
    ok "pytest $(tail -1 /tmp/fi_pytest.$$)"
  else fail "pytest failed: $(tail -1 /tmp/fi_pytest.$$)"; fi
  rm -f /tmp/fi_pytest.$$
fi

chk inputs "$ROOT"
chk metrics "$ROOT"
chk leakage "$ROOT"
chk folds "$ROOT"
chk task_a "$ROOT"
chk artifacts "$ROOT"
secret_scan

if [[ "$MODE" == online ]]; then
  if [[ -z "${HF_TOKEN:-}" ]]; then fail "online mode needs HF_TOKEN (use --offline to skip live checks)"
  else chk hf_online "$ROOT"; fi
fi

if [[ -z "${GATE_SELFTEST_CHILD:-}" ]]; then
  self_test >/tmp/fi_selftest.$$ 2>&1 && ok "$(tail -1 /tmp/fi_selftest.$$)" ||
    { cat /tmp/fi_selftest.$$; fail "self-test"; }
  rm -f /tmp/fi_selftest.$$
fi

if [[ $FAILS -gt 0 ]]; then echo "PHASE 2 GATE: FAIL ($FAILS)"; exit 1; fi
echo "PHASE 2 GATE: PASS"
