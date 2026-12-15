#!/usr/bin/env bash
# AWS spend guard. Calls ce:GetCostAndUsage at most once per UTC day (each call
# is billed $0.01), caches the result in .state/, and exits 2 if month-to-date
# or 12-month total UnblendedCost passes the limit.
set -euo pipefail
cd "$(dirname "$0")/.."
LIMIT="${COST_LIMIT_USD:-5}"
AWS="${AWS_CLI:-$HOME/bin/aws}"
mkdir -p .state
TODAY=$(date -u +%F)
STAMP=".state/cost_guard.$TODAY"

if [[ ! -s "$STAMP" ]]; then
  # CE rejects End=today for the first hours after UTC midnight ("Data is not
  # available"), so End=yesterday (exclusive). CE lags about a day, so nothing is lost.
  END=$(date -u -d yesterday +%F)
  MONTH_START=$(date -u +%Y-%m-01)
  YEAR_START=$(date -u -d "$MONTH_START -11 months" +%F)
  sum() { [[ ! "$1" < "$END" ]] && { echo 0.000000; return; }   # empty range (1st/2nd of month)
    "$AWS" ce get-cost-and-usage --time-period "Start=$1,End=$END" \
      --granularity MONTHLY --metrics UnblendedCost \
      --query 'ResultsByTime[].Total.UnblendedCost.Amount' --output text |
      tr '\t' '\n' | awk '{s+=$1} END {printf "%.6f", s}'; }
  MTD=$(sum "$MONTH_START")
  TOTAL=$(sum "$YEAR_START")
  rm -f .state/cost_guard.*          # keep only today's stamp
  echo "$MTD $TOTAL" > "$STAMP"
  SRC=live
else
  read -r MTD TOTAL < "$STAMP"
  SRC="cached $TODAY"
fi

echo "AWS cost ($SRC): month_to_date=\$$MTD last_12_months=\$$TOTAL limit=\$$LIMIT"
if awk -v a="$MTD" -v b="$TOTAL" -v l="$LIMIT" 'BEGIN {exit !(a > l || b > l)}'; then
  echo "STOP: ping Krish. AWS cost over \$$LIMIT (mtd \$$MTD, 12mo \$$TOTAL)" >&2
  exit 2
fi
