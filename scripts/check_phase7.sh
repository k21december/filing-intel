#!/usr/bin/env bash
# Phase 7 gate (RAG: single-pass vs LangGraph). Exit 0 only when the Phase 7 done criteria hold.
#   (default)    everything below + live AWS: rule filing-intel-schedule DISABLED
#   --offline    phase 6 gate (offline); phase-7 results + RESUME_FACTS committed (match HEAD); secret scan over full git history (incl. OpenAI/NVIDIA keys);
#                RESUME_FACTS numbers trace to JSON (phase6_checks facts); phase-7 artifacts recompute
#                (phase7_checks artifacts); RAG unit tests; make destroy not run; self-test
#   --self-test  plant broken inputs in a temp copy; pass only if each is caught
# BUILDLOG.md and *.log are never part of any clean-tree check here.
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
  local pats=(-e 'AKIA[0-9A-Z]{16}' -e 'sk-[A-Za-z0-9_-]{20,}' -e "-----BEGIN (RSA |EC |OPENSSH )?PRIVATE"" KEY" -e "-----BEGIN"" RSA")
  local hits lits=()
  hits=$(git -C "$REPO" log -p --all | grep -cE "${pats[@]}")
  for v in KAGGLE_KEY HF_TOKEN OPENAI_API_KEY NVIDIA_API_KEY; do [[ -n "${!v:-}" ]] && lits+=("${!v}"); done
  # literal secret values go to grep via stdin (-f -), never on a command line
  if [[ ${#lits[@]} -gt 0 ]]; then
    hits=$((hits + $(git -C "$REPO" log -p --all | grep -cFf <(printf '%s\n' "${lits[@]}"))))
  fi
  [[ "$hits" == 0 ]] && ok "secret scan clean over full git history" || fail "secret scan: $hits hit(s) in git log -p"
}

if [[ "$MODE" == --self-test ]]; then "$PY" "$REPO/scripts/phase7_checks.py" selftest "$ROOT"; exit $?; fi

echo "== phase 7 gate ($MODE) on $ROOT =="
if timeout 3600 bash "$REPO/scripts/check_phase6.sh" --offline >/tmp/fi_p6.$$ 2>&1; then ok "phase 6 gate --offline"
else tail -5 /tmp/fi_p6.$$; fail "phase 6 gate --offline"; fi
rm -f /tmp/fi_p6.$$
secret_scan_history

"$PY" "$REPO/scripts/phase6_checks.py" facts "$ROOT" || FAILS=$((FAILS + 1))
"$PY" "$REPO/scripts/phase7_checks.py" artifacts "$ROOT" || FAILS=$((FAILS + 1))

# results must be committed, not just present: tracked and identical to HEAD (BUILDLOG.md/logs not involved)
need=(results/phase7/questions.jsonl results/phase7/comparison.json RESUME_FACTS.md)
for s in single_pass graph; do need+=("results/phase7/${s}_results.jsonl" "results/phase7/${s}_summary.json"); done
uncommitted=()
for f in "${need[@]}"; do
  git -C "$ROOT" ls-files --error-unmatch "$f" >/dev/null 2>&1 && git -C "$ROOT" diff --quiet HEAD -- "$f" || uncommitted+=("$f")
done
[[ ${#uncommitted[@]} == 0 ]] && ok "phase 7 results and RESUME_FACTS.md committed (match HEAD)" \
  || fail "not committed or differs from HEAD: ${uncommitted[*]}"

if (cd "$REPO" && "$PY" -m pytest -q tests/test_rag_retrieval.py tests/test_rag_graph.py tests/test_rag_grade.py >/tmp/fi_p7t.$$ 2>&1)
then ok "RAG unit tests: $(tail -1 /tmp/fi_p7t.$$)"; else tail -15 /tmp/fi_p7t.$$; fail "RAG unit tests"; fi
rm -f /tmp/fi_p7t.$$

# same make-destroy guard phase 6 uses: final_spend.json must say it was never run
"$PY" - "$ROOT/results/phase6/final_spend.json" <<'PY' || FAILS=$((FAILS + 1))
import json, sys
try:
    j = json.load(open(sys.argv[1]))
except FileNotFoundError:
    sys.exit("FAIL: results/phase6/final_spend.json missing")
if j.get("make_destroy_run") is not False:
    sys.exit("FAIL: final_spend.json make_destroy_run is not false")
print("ok: make destroy not run (final_spend.json)")
PY

if [[ "$MODE" == online ]]; then
  if [[ -z "${AWS_ACCESS_KEY_ID:-}" ]]; then fail "online mode needs AWS_* env (use --offline)"
  else
    rule=$("$AWS" events describe-rule --name filing-intel-schedule --query State --output text 2>&1)
    [[ "$rule" == DISABLED ]] && ok "rule filing-intel-schedule DISABLED" || fail "rule filing-intel-schedule is $rule, not DISABLED"
  fi
fi

if "$PY" "$REPO/scripts/phase7_checks.py" selftest "$ROOT" >/tmp/fi_selftest7.$$ 2>&1; then ok "$(grep 'self-test: caught' /tmp/fi_selftest7.$$)"
else cat /tmp/fi_selftest7.$$; fail "self-test"; fi
rm -f /tmp/fi_selftest7.$$

if [[ $FAILS -gt 0 ]]; then echo "PHASE 7 GATE: FAIL ($FAILS)"; exit 1; fi
echo "PHASE 7 GATE: PASS"
