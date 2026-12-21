#!/usr/bin/env bash
# Phase 5 measurement-window watchdog. Start it detached so it survives this shell:
#   setsid nohup bash scripts/latency_window.sh >/dev/null 2>&1 < /dev/null &
# It (1) sleeps until START_UTC (default: next US weekday 08:00 ET, or now if inside 08:00-16:00 ET),
# (2) sets DEADLINE_UTC / WINDOW_START_UTC on the Lambda via terraform, enables filing-intel-schedule,
# (3) every POLL_S counts scored/ objects written since the start, and (4) when the count reaches
# TARGET or the deadline passes, disables the rule, whatever else happened (EXIT/TERM trap too),
# and writes .state/window_done. Hard cap 72 h. Log: .state/logs/latency_window.log.
# Credentials come only from the inherited environment; nothing here writes them anywhere.
# Test hooks (tests/test_latency_window.py): FI_AWS / FI_TF stubs, FI_STATE / FI_TFVARS temp paths.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/bin:/usr/local/bin:/usr/bin:/bin"  # terraform's local-exec calls `aws` by name
export AWS_REGION="${AWS_REGION:-us-east-1}" AWS_DEFAULT_REGION="${AWS_REGION:-us-east-1}"
AWS="${FI_AWS:-$HOME/bin/aws}"
TF="${FI_TF:-$HOME/bin/terraform}"
STATE="${FI_STATE:-$ROOT/.state}"
TFVARS="${FI_TFVARS:-$ROOT/infra/app/phase5.auto.tfvars.json}"
BUCKET=filing-intel-38d1bbd7
RULE=filing-intel-schedule
TARGET="${TARGET:-100}"
HOURS="${HOURS:-24}"
POLL_S="${POLL_S:-300}"
(( HOURS <= 72 )) || HOURS=72  # never more than 72 h, whatever the caller asked for
mkdir -p "$STATE/logs"
LOG="$STATE/logs/latency_window.log"
exec >>"$LOG" 2>&1
log() { echo "$(date -u +%FT%TZ) $*"; }

next_window_start() {  # now if inside a weekday 08:00-16:00 ET, else the next weekday 08:00 ET
  local dow h d
  dow=$(TZ=America/New_York date +%u); h=$(TZ=America/New_York date +%H)
  if (( dow <= 5 && 10#$h >= 8 && 10#$h < 16 )); then date -u +%FT%TZ; return; fi
  for i in 0 1 2 3 4 5 6 7; do
    d=$(TZ=America/New_York date -d "today +$i day" +%F)
    (( $(TZ=America/New_York date -d "$d" +%u) <= 5 )) || continue
    if (( $(date -d "TZ=\"America/New_York\" $d 08:00" +%s) > $(date +%s) )); then
      date -u -d "TZ=\"America/New_York\" $d 08:00" +%FT%TZ; return
    fi
  done
}

START_UTC="${START_UTC:-$(next_window_start)}"
START_S=$(date -d "$START_UTC" +%s)
END_UTC=$(date -u -d "@$((START_S + HOURS * 3600))" +%FT%TZ)
STARTED=0
REASON=killed
COUNT=0
echo $$ >"$STATE/latency_window.pid"
rm -f "$STATE/window_done"
log "armed: start=$START_UTC end=$END_UTC target=$TARGET poll=${POLL_S}s pid=$$"

finish() {
  local st=UNKNOWN
  for i in 1 2 3 4 5; do
    "$AWS" events disable-rule --name "$RULE" && st=$("$AWS" events describe-rule --name "$RULE" --query State --output text)
    [[ "$st" == DISABLED ]] && break
    sleep 10
  done
  printf '{"window_start_utc": "%s", "window_end_utc": "%s", "deadline_utc": "%s", "reason": "%s", "scored_count": %s, "started": %s, "rule_state": "%s"}\n' \
    "$START_UTC" "$(date -u +%FT%TZ)" "$END_UTC" "$REASON" "$COUNT" "$STARTED" "$st" >"$STATE/window_done"
  rm -f "$STATE/latency_window.pid"
  log "done: reason=$REASON scored=$COUNT rule=$st"
}
trap finish EXIT
trap 'REASON=signal; exit 1' TERM INT HUP

while (( $(date +%s) < START_S )); do
  sleep $(( START_S - $(date +%s) < 600 ? START_S - $(date +%s) : 600 ))
done

# arm the Lambda's own deadline (guard #2) before turning the schedule on
"$ROOT/.venv/bin/python" - "$TFVARS" "$END_UTC" "$START_UTC" <<'PY' || { REASON=tfvars_failed; exit 1; }
import json, sys
p, end, start = sys.argv[1:]
v = json.load(open(p)); v.update(deadline_utc=end, window_start_utc=start)
open(p, "w").write(json.dumps(v, indent=1, sort_keys=True) + "\n")
PY
if ! "$TF" -chdir="$ROOT/infra/app" apply -input=false -auto-approve -no-color >"$STATE/logs/window_tf_apply.log" 2>&1; then
  REASON=terraform_failed; exit 1
fi
"$AWS" lambda wait function-updated-v2 --function-name filing-intel-scorer || true
"$AWS" events enable-rule --name "$RULE" || { REASON=enable_failed; exit 1; }
STARTED=1
REASON=deadline
log "rule enabled; Lambda DEADLINE_UTC=$END_UTC"

END_S=$(date -d "$END_UTC" +%s)
while (( $(date +%s) < END_S )); do
  sleep $(( END_S - $(date +%s) < POLL_S ? END_S - $(date +%s) : POLL_S ))
  n=$("$AWS" s3api list-objects-v2 --bucket "$BUCKET" --prefix scored/ \
        --query "length(Contents[?LastModified>='$START_UTC'] || \`[]\`)" --output text) || n=""
  [[ "$n" =~ ^[0-9]+$ ]] && COUNT=$n
  log "scored since start: $COUNT"
  if (( COUNT >= TARGET )); then REASON=target; break; fi
done
exit 0
