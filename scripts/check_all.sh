#!/usr/bin/env bash
# Whole-project check: every phase gate offline, then the Phase 6 gate (live AWS checks
# unless --offline is passed). Each gate also chains its predecessors and runs its own --self-test.
set -uo pipefail
cd "$(dirname "$0")/.."
P6_MODE="${1:-online}"
rc=0
for n in 1 2 3 4 5; do
  if bash "scripts/check_phase$n.sh" --offline >"/tmp/fi_all_p$n.$$" 2>&1; then echo "ok: phase $n gate --offline"
  else tail -8 "/tmp/fi_all_p$n.$$"; echo "FAIL: phase $n gate --offline"; rc=1; fi
  rm -f "/tmp/fi_all_p$n.$$"
done
bash scripts/check_phase6.sh "$P6_MODE" || rc=1
[[ $rc == 0 ]] && echo "CHECK ALL: PASS" || echo "CHECK ALL: FAIL"
exit $rc
