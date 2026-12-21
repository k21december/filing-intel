#!/usr/bin/env bash
# Phase 5 deploy: build -> RIE parity -> push (immutable tag) -> terraform apply -> delete every
# other image -> one smoke invoke (no deadline set, so it must return past_deadline and switch the
# rule off: tests guard #2) -> results/phase5/deploy.json.
# Never touches the schedule's enabled state except to disable it; scripts/latency_window.sh owns enabling.
source "$(dirname "$0")/../infra/common.sh"
need_creds
cd "$ROOT"
PY=.venv/bin/python
bash scripts/cost_guard.sh
IMG=$(bash scripts/lambda_build.sh)
TAG=${IMG#*:}
$PY scripts/lambda_local.py parity "$IMG" >/dev/null || { echo "parity failed, not deploying"; exit 1; }
REPO=$(tf app output -raw ecr_url)
aws ecr get-login-password | $DOCKER login --username AWS --password-stdin "${REPO%%/*}" >/dev/null
if ! aws ecr describe-images --repository-name filing-intel --image-ids imageTag="$TAG" >/dev/null 2>&1; then
  $DOCKER tag "$IMG" "$REPO:$TAG"
  $DOCKER push -q "$REPO:$TAG" >/dev/null
fi
DIGEST=$(aws ecr describe-images --repository-name filing-intel --image-ids imageTag="$TAG" \
         --query 'imageDetails[0].imageDigest' --output text)
SIZE=$(aws ecr describe-images --repository-name filing-intel --image-ids imageTag="$TAG" \
       --query 'imageDetails[0].imageSizeInBytes' --output text)
$PY - "$TAG" <<'PY'
import json, sys
p = "infra/app/phase5.auto.tfvars.json"; v = json.load(open(p)); v["image_tag"] = sys.argv[1]
open(p, "w").write(json.dumps(v, indent=1, sort_keys=True) + "\n")
PY
tf app apply -input=false -auto-approve -no-color >/tmp/fi_tf_apply.log || { tail -20 /tmp/fi_tf_apply.log; exit 1; }
aws lambda wait function-updated-v2 --function-name filing-intel-scorer
# delete every other image (the lifecycle policy would too, but only within ~24 h)
OTHERS=$(aws ecr describe-images --repository-name filing-intel \
  --query "imageDetails[?imageDigest!='$DIGEST'].imageDigest" --output text)
for d in $OTHERS; do aws ecr batch-delete-image --repository-name filing-intel --image-ids imageDigest="$d" >/dev/null; done
$DOCKER logout "${REPO%%/*}" >/dev/null 2>&1 || true  # drop the 12 h ECR token from /root/.docker
RESOLVED=$(aws lambda get-function --function-name filing-intel-scorer --query Code.ResolvedImageUri --output text)
[[ "$RESOLVED" == *"@$DIGEST" ]] || { echo "Lambda runs $RESOLVED, expected $DIGEST"; exit 1; }
SMOKE=$(mktemp)
aws lambda invoke --function-name filing-intel-scorer --payload '{}' "$SMOKE" >/dev/null
RULE=$(aws events describe-rule --name filing-intel-schedule --query State --output text)
$PY - "$TAG" "$DIGEST" "$SIZE" "$RESOLVED" "$SMOKE" "$RULE" <<'PY'
import json, sys
from datetime import datetime, timezone
tag, digest, size, uri, smoke, rule = sys.argv[1:]
par = json.load(open("results/phase5/parity.json"))
tfv = json.load(open("infra/app/phase5.auto.tfvars.json"))
out = {"image_tag": tag, "image_digest": digest, "image_uri": uri, "ecr_size_bytes": int(size),
       "ecr_size_mb": round(int(size) / 1e6, 1), "memory_mb": tfv["memory_mb"],
       "parity_max_abs_diff": par["max_abs_diff"], "smoke_invoke": json.load(open(smoke)),
       "rule_state_after_smoke": rule,
       "deployed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
json.dump(out, open("results/phase5/deploy.json", "w"), indent=1); open("results/phase5/deploy.json", "a").write("\n")
print(json.dumps(out, indent=1))
PY
