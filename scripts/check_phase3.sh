#!/usr/bin/env bash
# Phase 3 gate. Exit 0 only when the Phase 3 done criteria hold.
#   (default)    everything below + live Kaggle status of the private kernel filing-intel-cuda-topk
#   --offline    phase 2 gate (offline), compile_cuda.sh (sm_75 + sm_80), pytest, committed
#                correctness/bench/neighbors JSON carry the current .cu SHA-256 and pass, README
#                table == bench.json, numpy recompute of precision@10 (if local embeddings exist),
#                secret scan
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
chk() { "$PY" "$REPO/scripts/phase3_checks.py" "$@" || FAILS=$((FAILS + 1)); }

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
      --exclude=./data -cf - . | tar -C "$d" -xf -
    (cd "$d" && "$PY" -c "import json, pathlib; $code") >/dev/null 2>&1
    local out rc; out=$(GATE_ROOT="$d" GATE_SELFTEST_CHILD=1 bash "$REPO/scripts/check_phase3.sh" --offline 2>&1); rc=$?
    planted=$((planted + 1))
    if [[ $rc -ne 0 ]] && grep -qE "FAIL: .*$want" <<<"$out"; then
      echo "self-test caught: $name"; caught=$((caught + 1))
    else
      echo "self-test MISSED: $name (wanted /$want/)"; echo "$out" | grep FAIL | head -3
    fi
  }
  local CU=cuda/topk_cosine.cu C=results/phase3/correctness.json
  # 1. the .cu edited after the Kaggle run (results are stale)
  plant cu_edited "stale results: sha256 of cuda/topk_cosine.cu" "
p = pathlib.Path('$CU'); p.write_text(p.read_text() + '\n// tweak after the run\n')"
  # 2. a correctness case whose index set does not match torch
  plant case_mismatch "correctness: case .* mismatching indices" "
p = pathlib.Path('$C'); c = json.loads(p.read_text())
x = next(x for x in c['cases'] if x['kind'] == 'random'); x['rows_bad'] = 1; x['rows_exact'] -= 1
p.write_text(json.dumps(c))"
  # 3. one README table cell changed
  plant readme_cell "README bench table differs from bench.json" "
p = pathlib.Path('README.md'); t = p.read_text(); s = t.index('<!-- phase3-bench-table:start -->')
row = t.index('| 1,000 |', s); cell = t.index(' | ', row + 9) + 3
p.write_text(t[:cell] + '9' + t[cell + 1:])"
  # 4. a .cu with a syntax error
  plant cu_syntax "compile_cuda.sh failed" "
p = pathlib.Path('$CU'); p.write_text(p.read_text().replace('return v;', 'return v', 1))"
  echo "self-test: caught $caught/$planted planted breaks"
  [[ $caught == "$planted" ]]
}

if [[ "$MODE" == --self-test ]]; then self_test; exit $?; fi

echo "== phase 3 gate ($MODE) on $ROOT =="
if [[ -z "${GATE_SELFTEST_CHILD:-}" ]]; then
  if bash "$REPO/scripts/check_phase2.sh" --offline >/tmp/fi_p2.$$ 2>&1; then ok "phase 2 gate --offline"
  else tail -5 /tmp/fi_p2.$$; fail "phase 2 gate --offline"; fi
  rm -f /tmp/fi_p2.$$
  if (cd "$ROOT" && "$REPO/.venv/bin/pytest" -q -p no:cacheprovider tests >/tmp/fi_pytest.$$ 2>&1); then
    ok "pytest $(tail -1 /tmp/fi_pytest.$$)"
  else fail "pytest failed: $(tail -1 /tmp/fi_pytest.$$)"; fi
  rm -f /tmp/fi_pytest.$$
fi

cout=$(mktemp -d)
if COMPILE_OUT="$cout" bash "$REPO/scripts/compile_cuda.sh" "$ROOT/cuda/topk_cosine.cu" >"$cout/log" 2>&1; then
  ok "compile_cuda.sh: $(grep -c '^ok:' "$cout/log") targets (sm_75, sm_80)"
else fail "compile_cuda.sh failed: $(grep -m1 -i error "$cout/log")"; fi
rm -rf "$cout"

chk correctness "$ROOT"
chk bench "$ROOT"
chk readme "$ROOT"
chk neighbors "$ROOT"
if [[ -z "${GATE_SELFTEST_CHILD:-}" ]]; then
  if [[ -f "$REPO/data/kaggle_out/a/embeddings_a.npy" ]]; then
    "$PY" "$REPO/scripts/neighbors.py" --check "$ROOT/results/phase3/neighbors.json" | sed 's/^/  /' ||
      fail "neighbors.json does not recompute locally"
  else echo "skip: numpy recompute of neighbors (data/kaggle_out/a not present)"; fi
fi
secret_scan

if [[ "$MODE" == online ]]; then
  if [[ -z "${KAGGLE_USERNAME:-}" || -z "${KAGGLE_KEY:-}" ]]; then fail "online mode needs KAGGLE_USERNAME/KAGGLE_KEY (use --offline)"
  else
    s=$(timeout 90 "$REPO/.venv/bin/kaggle" kernels status "$KAGGLE_USERNAME/filing-intel-cuda-topk" 2>&1 | tail -1)
    if grep -qi complete <<<"$s"; then ok "kaggle kernel filing-intel-cuda-topk complete"; else fail "kaggle kernel status: $s"; fi
  fi
fi

if [[ -z "${GATE_SELFTEST_CHILD:-}" ]]; then
  self_test >/tmp/fi_selftest3.$$ 2>&1 && ok "$(tail -1 /tmp/fi_selftest3.$$)" ||
    { cat /tmp/fi_selftest3.$$; fail "self-test"; }
  rm -f /tmp/fi_selftest3.$$
fi

if [[ $FAILS -gt 0 ]]; then echo "PHASE 3 GATE: FAIL ($FAILS)"; exit 1; fi
echo "PHASE 3 GATE: PASS"
