#!/usr/bin/env bash
# Close the AWS-bounded Phase 5 window: disable filing-intel-schedule (idempotent), confirm DISABLED,
# and write .state/window_done (same schema as latency_window.sh) for scripts/latency_report.py.
# end = min(now, Lambda deadline), so running it early also ends the window early.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/bin:/usr/local/bin:/usr/bin:/bin" AWS_DEFAULT_REGION="${AWS_REGION:-us-east-1}"
AWS="${FI_AWS:-$HOME/bin/aws}"
STATE="${FI_STATE:-$ROOT/.state}"
TFVARS="${FI_TFVARS:-$ROOT/infra/app/phase5.auto.tfvars.json}"
mkdir -p "$STATE/logs"
"$AWS" events disable-rule --name filing-intel-schedule
st=$("$AWS" events describe-rule --name filing-intel-schedule --query State --output text)
[[ "$st" == DISABLED ]] || { echo "rule still $st" >&2; exit 1; }
python3 - "$TFVARS" "$STATE/window_done" "$st" <<'PY'
import json, sys
from datetime import datetime, timezone
tfv, out, st = sys.argv[1:]
v = json.load(open(tfv))
now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
end = min(now, v["deadline_utc"])  # same ISO format, so string order = time order
assert v["window_start_utc"] < end, f"window has not started: {v['window_start_utc']} >= {end}"
json.dump({"window_start_utc": v["window_start_utc"], "window_end_utc": end, "deadline_utc": v["deadline_utc"],
           "reason": "aws_bounded", "scored_count": None, "started": 1, "rule_state": st}, open(out, "w"))
print(open(out).read())
PY
echo "$(date -u +%FT%TZ) window_close: rule=$st" >>"$STATE/logs/latency_window.log"
