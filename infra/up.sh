#!/usr/bin/env bash
# terraform init+apply for both roots. Order matters: the Lambda needs an image
# in ECR, and ECR is created by the same root, so app/ is applied twice.
source "$(dirname "$0")/common.sh"
need_creds
bash "$ROOT/scripts/cost_guard.sh"

tf bucket init -input=false -no-color >/dev/null
if aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null &&
   ! tf bucket state list 2>/dev/null | grep -qx aws_s3_bucket.this; then
  echo "bucket exists but not in state: importing"
  tf bucket import -input=false -no-color aws_s3_bucket.this "$BUCKET"
fi
tf bucket apply -input=false -auto-approve -no-color

tf app init -input=false -no-color >/dev/null
# A destroy interrupted after it dropped the role from state leaves it orphaned.
if aws iam get-role --role-name filing-intel-lambda >/dev/null 2>&1 &&
   ! tf app state list 2>/dev/null | grep -qx aws_iam_role.lambda; then
  tf app import -input=false -no-color aws_iam_role.lambda filing-intel-lambda
fi
# The Lambda runs the tag in phase5.auto.tfvars.json (placeholder until Phase 5 deploys).
# First apply without the Lambda only when that image is missing; otherwise this
# apply would destroy an existing Lambda on every rerun.
TAG=$(python3 -c "import json; print(json.load(open('$ROOT/infra/app/phase5.auto.tfvars.json'))['image_tag'])")
if ! aws ecr describe-images --repository-name filing-intel --image-ids imageTag="$TAG" >/dev/null 2>&1; then
  tf app apply -input=false -auto-approve -no-color -var create_lambda=false
fi
REPO=$(tf app output -raw ecr_url)
aws ecr get-login-password | $DOCKER login --username AWS --password-stdin "${REPO%%/*}" >/dev/null
if [[ "$TAG" != placeholder ]] && ! aws ecr describe-images --repository-name filing-intel --image-ids imageTag="$TAG" >/dev/null 2>&1; then
  echo "image $TAG missing from ECR (fresh account?): run scripts/lambda_deploy.sh after this"
  TAG=placeholder
fi
if [[ "$TAG" == placeholder ]] && ! aws ecr describe-images --repository-name filing-intel --image-ids imageTag=placeholder >/dev/null 2>&1; then
  $DOCKER build -q --provenance=false -t "$REPO:placeholder" "$ROOT/infra/placeholder"
  $DOCKER push -q "$REPO:placeholder"
fi
tf app apply -input=false -auto-approve -no-color -var image_tag="$TAG"
echo "MAKE UP DONE"
