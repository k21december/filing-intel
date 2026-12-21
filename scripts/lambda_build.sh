#!/usr/bin/env bash
# Assemble the Lambda build context (.build/lambda) from the repo and build the image.
#   scripts/lambda_build.sh [tag]   -> prints the local image name
# The tag is the git short SHA + a hash of the build context, so a new image never reuses a tag
# (ECR tags are immutable).
set -euo pipefail
cd "$(dirname "$0")/.."
DOCKER="${DOCKER:-sudo --preserve-env=HF_TOKEN docker}"
[[ -n "${HF_TOKEN:-}" ]] || { echo "HF_TOKEN not set" >&2; exit 3; }
CTX=.build/lambda
rm -rf "$CTX" && mkdir -p "$CTX/ml" "$CTX/stream" "$CTX/results/phase2"
cp lambda/Dockerfile lambda/requirements.txt lambda/fetch_models.py lambda/handler.py "$CTX/"
cp ml/__init__.py ml/scoring.py ml/masking.py "$CTX/ml/"
cp stream/__init__.py stream/edgar_feed.py "$CTX/stream/"
cp results/phase2/models_manifest.json "$CTX/results/phase2/"
CTX_HASH=$(cd "$CTX" && find . -type f | sort | xargs sha256sum | sha256sum | cut -c1-8)
TAG="${1:-scorer-$(git rev-parse --short HEAD)-$CTX_HASH}"
DOCKER_BUILDKIT=1 $DOCKER build -q --provenance=false --secret id=hf_token,env=HF_TOKEN \
  -t "filing-intel-scorer:$TAG" "$CTX" >&2
echo "filing-intel-scorer:$TAG"
