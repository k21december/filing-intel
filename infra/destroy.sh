#!/usr/bin/env bash
# Empty raw/ and scored/, delete ECR images, terraform destroy the app root.
# The bucket root is kept unless DESTROY_BUCKET=1 (see README "Two Terraform roots").
source "$(dirname "$0")/common.sh"
need_creds

# Refuse if the bucket holds anything this project didn't write.
if aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  foreign=$(aws s3api list-objects-v2 --bucket "$BUCKET" --query 'Contents[].Key' --output text |
    tr '\t' '\n' | grep -vE '^(raw|scored)/|^None$|^$' || true)
  if [[ -n "$foreign" ]]; then
    echo "STOP: ping Krish. Bucket has objects outside raw/ and scored/:" >&2
    echo "$foreign" | head -20 >&2
    exit 4
  fi
  aws s3 rm "s3://$BUCKET/raw/" --recursive --only-show-errors
  aws s3 rm "s3://$BUCKET/scored/" --recursive --only-show-errors
fi

ids=$(aws ecr list-images --repository-name filing-intel --query 'imageIds[].imageDigest' --output text 2>/dev/null || true)
for d in $ids; do
  [[ "$d" == None ]] || aws ecr batch-delete-image --repository-name filing-intel --image-ids imageDigest="$d" >/dev/null
done

tf app init -input=false -no-color >/dev/null
tf app destroy -input=false -auto-approve -no-color
if [[ "${DESTROY_BUCKET:-0}" == 1 ]]; then
  tf bucket init -input=false -no-color >/dev/null
  tf bucket destroy -input=false -auto-approve -no-color
fi
echo "MAKE DESTROY DONE"
