#!/usr/bin/env bash
# Phase 6 cleanup readings -> results/phase6/final_spend.json.
# Runs both spend guards (cost_guard.sh uses its once-a-day cache), checks the schedule is
# DISABLED and ECR holds one image. Read-only on AWS/Snowflake: never enables or deletes anything.
set -euo pipefail
cd "$(dirname "$0")/.."
export AWS_DEFAULT_REGION="${AWS_REGION:-us-east-1}"
AWS="$HOME/bin/aws"
cg=$(bash scripts/cost_guard.sh)          # exits 2 (and so do we) above $5
sf=$(.venv/bin/python scripts/sf_credits.py 2>/dev/null)   # exits 2 above 8 credits
rule=$("$AWS" events describe-rule --name filing-intel-schedule --query State --output text)
n=$("$AWS" ecr describe-images --repository-name filing-intel --query 'length(imageDetails)' --output text)
digest=$("$AWS" ecr describe-images --repository-name filing-intel --query 'imageDetails[0].imageDigest' --output text)
mkdir -p results/phase6
CG="$cg" SF="$sf" RULE="$rule" N="$n" DIGEST="$digest" .venv/bin/python - <<'PY'
import json, os, re, datetime
cg, sf = os.environ["CG"], os.environ["SF"]
m = re.search(r"\((.*?)\): month_to_date=\$(\S+) last_12_months=\$(\S+) limit=\$(\S+)", cg)
s = re.search(r"used_credits=(\S+) quota=(\S+) limit=(\S+)", sf)
r6 = lambda x: round(float(x) + 0.0, 6)  # +0.0 turns -0.0 into 0.0
out = {
    "recorded_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "aws_cost_source": m.group(1),
    "aws_cost_mtd_usd": r6(m.group(2)),
    "aws_cost_12mo_usd": r6(m.group(3)),
    "aws_cost_limit_usd": r6(m.group(4)),
    "sf_used_credits": r6(s.group(1)),
    "sf_credit_quota": r6(s.group(2)),
    "sf_credit_limit": r6(s.group(3)),
    "eventbridge_rule_state": os.environ["RULE"],
    "ecr_image_count": int(os.environ["N"]),
    "ecr_image_digest": os.environ["DIGEST"],
    "make_destroy_run": False,
}
json.dump(out, open("results/phase6/final_spend.json", "w"), indent=1, sort_keys=True)
open("results/phase6/final_spend.json", "a").write("\n")
print(json.dumps(out))
PY
