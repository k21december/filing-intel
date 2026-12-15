#!/usr/bin/env bash
# One-time real test of `make destroy` -> `make up`. Writes
# results/phase1/destroy_test.log with each resource's state before, after
# destroy and after up. Resource probes print present/absent/error, never secrets.
source "$(dirname "$0")/../infra/common.sh"
need_creds
LOG="$ROOT/results/phase1/destroy_test.log"
mkdir -p "$(dirname "$LOG")"
ACCT=$(aws sts get-caller-identity --query Account --output text)

probe() {  # name, command...: present if it succeeds, absent on NotFound, else error
  local name=$1; shift; local out
  if out=$("$@" 2>&1 >/dev/null); then echo "$name: present"
  elif grep -qE 'NotFound|NoSuchEntity|does not exist|not found' <<<"$out"; then echo "$name: absent"
  else echo "$name: error ($(grep -oE '\(([A-Za-z]+)\)' <<<"$out" | head -1))"; fi
}
snapshot() {
  echo "== $1 =="
  echo "time: $(date -u +%FT%TZ)"
  probe "lambda filing-intel-scorer" aws lambda get-function --function-name filing-intel-scorer
  probe "rule filing-intel-schedule" aws events describe-rule --name filing-intel-schedule
  probe "ecr filing-intel" aws ecr describe-repositories --repository-names filing-intel
  probe "role filing-intel-lambda" aws iam get-role --role-name filing-intel-lambda
  probe "loggroup /aws/lambda/filing-intel-scorer" aws logs list-tags-for-resource \
    --resource-arn "arn:aws:logs:$AWS_REGION:$ACCT:log-group:/aws/lambda/filing-intel-scorer"
  probe "bucket $BUCKET" aws s3api head-bucket --bucket "$BUCKET"
  echo "bucket objects: $(aws s3api list-objects-v2 --bucket "$BUCKET" --query 'KeyCount' --output text 2>/dev/null)"
}
redact() { sed -E "s/$ACCT/<account>/g; s/AKIA[0-9A-Z]{16}/<key>/g"; }

# A destroy test only means something if the whole stack exists first.
before=$(snapshot "BEFORE DESTROY")
if grep -qE ': (absent|error)' <<<"$before"; then
  echo "destroy test refused: stack incomplete before destroy (run make up first)" >&2
  grep -E ': (absent|error)' <<<"$before" >&2; exit 5
fi

{
  echo "$before"
  echo "== RUN make destroy =="
  set +e; make -C "$ROOT" destroy 2>&1 | tee "$ROOT/.build/destroy_test_destroy.full.log" | grep -vE '^\s*$' | tail -40; rc=${PIPESTATUS[0]}; set -e
  echo "MAKE DESTROY EXIT $rc"
  [[ $rc == 0 ]] || exit $rc
  snapshot "AFTER DESTROY"
  echo "== RUN make up =="
  set +e; make -C "$ROOT" up 2>&1 | tee "$ROOT/.build/destroy_test_up.full.log" | grep -vE '^\s*$' | tail -40; rc=${PIPESTATUS[0]}; set -e
  echo "MAKE UP EXIT $rc"
  snapshot "AFTER UP"
} 2>&1 | redact | tee "$LOG"
