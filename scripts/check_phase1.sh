#!/usr/bin/env bash
# Phase 1 gate. Exit 0 only when the Phase 1 done criteria hold.
#   (default)    online: everything below + live AWS checks (needs AWS env vars)
#   --offline    pytest, terraform validate, committed results files, secret scan
#   --self-test  plant broken inputs in a temp copy; pass only if each is caught
# GATE_ROOT (internal) points the checks at a temp copy during --self-test.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="${GATE_ROOT:-$REPO}"
PY="$REPO/.venv/bin/python"
export PATH="$HOME/bin:$PATH" AWS_DEFAULT_REGION="${AWS_REGION:-us-east-1}"
export TF_PLUGIN_CACHE_DIR="$HOME/.terraform.d/plugin-cache"
MODE="${1:-online}"
FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
ok() { echo "ok: $*"; }
chk() { "$PY" "$REPO/scripts/phase1_checks.py" "$@" || FAILS=$((FAILS + 1)); }

secret_scan() {
  # Pattern split so this file doesn't match itself; PEM dashes so prose in PLAN.md doesn't.
  local pats=(-e 'AKIA[0-9A-Z]{16}' -e "-----BEGIN (RSA |EC |OPENSSH )?PRIVATE"" KEY" -e "-----BEGIN"" RSA")
  for v in KAGGLE_KEY HF_TOKEN; do [[ -n "${!v:-}" ]] && pats+=(-e "${!v}"); done
  local hits
  hits=$(git -C "$ROOT" grep -lE "${pats[@]}" 2>/dev/null || true)
  if [[ -n "$hits" ]]; then fail "secret scan hit in: $(echo $hits)"; else ok "secret scan clean"; fi
}

self_test() {
  local tmp; tmp=$(mktemp -d); trap 'rm -rf "$tmp"' RETURN
  local caught=0 planted=0
  plant() {  # name, expected-reason-regex, setup command (runs inside a fresh copy)
    local name=$1 want=$2; shift 2
    local d="$tmp/$name"
    mkdir -p "$d" && tar -C "$REPO" --exclude=.venv --exclude=.terraform --exclude=.state --exclude=.build \
      --exclude=./data -cf - . | tar -C "$d" -xf -
    (cd "$d" && eval "$*") >/dev/null 2>&1
    local out rc; out=$(GATE_ROOT="$d" GATE_SELFTEST_CHILD=1 bash "$REPO/scripts/check_phase1.sh" --offline 2>&1); rc=$?
    planted=$((planted + 1))
    if [[ $rc -ne 0 ]] && grep -qE "FAIL: .*$want" <<<"$out"; then
      echo "self-test caught: $name"; caught=$((caught + 1))
    else
      echo "self-test MISSED: $name (wanted /$want/)"; echo "$out" | grep FAIL | head -3
    fi
  }
  # 1. a 4/A entry in a fixture feed, with the code filter regressed to let it through
  plant form_4a "form filter let '4/A' through" \
    "cp tests/fixtures/mixed_forms.atom tests/fixtures/planted_4a.atom &&
     sed -i 's/ALLOWED_FORMS = frozenset({/ALLOWED_FORMS = frozenset({\"4\/A\", /' stream/edgar_feed.py"
  # 2. a sampled S3 object whose body is not gzip
  plant non_gzip "not gzip" \
    "mkdir -p results/phase1/sample_objects && printf 'plain text, not gzip' > results/phase1/sample_objects/bad.txt.gz"
  # 3. stream run that wrote nothing
  plant zero_objects "objects_written=0" \
    "mkdir -p results/phase1 && echo '{\"events_published\": 5, \"objects_written\": 0}' > results/phase1/stream_run.json"
  # 4. destroy log missing the ECR repo
  plant destroy_no_ecr "ecr filing-intel" \
    "mkdir -p results/phase1 && '$PY' '$REPO/scripts/phase1_checks.py' synth_log results/phase1/destroy_test.log &&
     sed -i '/^ecr filing-intel/d' results/phase1/destroy_test.log"
  # 5. fake AWS key in a tracked file
  plant fake_akia "secret scan hit" \
    "echo 'key=AKIA''ABCDEFGHIJKLMNOP' > planted.txt && git add planted.txt"
  echo "self-test: caught $caught/$planted planted breaks"
  [[ $caught == "$planted" ]]
}

if [[ "$MODE" == --self-test ]]; then self_test; exit $?; fi

echo "== phase 1 gate ($MODE) on $ROOT =="
# Phase 1 is the first phase: no previous gate to call.

if (cd "$ROOT" && "$REPO/.venv/bin/pytest" -q -p no:cacheprovider tests >/tmp/fi_pytest.$$ 2>&1); then
  ok "pytest $(tail -1 /tmp/fi_pytest.$$)"
else fail "pytest failed: $(tail -1 /tmp/fi_pytest.$$)"; fi
rm -f /tmp/fi_pytest.$$
chk forms "$ROOT"

for d in bucket app; do
  if [[ -d "$REPO/infra/$d/.terraform" ]] || terraform -chdir="$REPO/infra/$d" init -backend=false -input=false >/dev/null 2>&1; then
    terraform -chdir="$REPO/infra/$d" validate -no-color >/dev/null 2>&1 && ok "terraform validate infra/$d" ||
      fail "terraform validate infra/$d"
  else fail "terraform init infra/$d"; fi
done

chk stream_run "$ROOT/results/phase1/stream_run.json"
chk destroy_log "$ROOT/results/phase1/destroy_test.log"
# Committed sample objects (if any) must be gzip text; the self-test plants a bad one here.
[[ -d "$ROOT/results/phase1/sample_objects" ]] && chk objects "$ROOT/results/phase1/sample_objects"
secret_scan

if [[ "$MODE" == online ]]; then
  if [[ -z "${AWS_ACCESS_KEY_ID:-}" ]]; then
    fail "online mode needs AWS env vars (use --offline to skip live checks)"
  else
    B=filing-intel-38d1bbd7
    ACCT=$(aws sts get-caller-identity --query Account --output text)
    for d in bucket app; do
      terraform -chdir="$REPO/infra/$d" plan -detailed-exitcode -input=false -no-color -lock=false >/dev/null 2>&1
      case $? in 0) ok "no drift infra/$d" ;; 2) fail "terraform drift in infra/$d" ;; *) fail "terraform plan error infra/$d" ;; esac
    done
    lc=$(aws s3api get-bucket-lifecycle-configuration --bucket $B --output json 2>/dev/null)
    "$PY" -c 'import json,sys; r=json.loads(sys.argv[1])["Rules"]; sys.exit(not any(x["Status"]=="Enabled" and x.get("Filter",{}).get("Prefix")=="raw/" and x.get("Expiration",{}).get("Days")==30 for x in r))' "$lc" 2>/dev/null &&
      ok "lifecycle raw/ 30 days" || fail "bucket lifecycle rule (raw/ 30 days) missing"
    [[ $(aws s3api get-public-access-block --bucket $B --query 'PublicAccessBlockConfiguration.[BlockPublicAcls,IgnorePublicAcls,BlockPublicPolicy,RestrictPublicBuckets]' --output text 2>/dev/null) == $'True\tTrue\tTrue\tTrue' ]] &&
      ok "public access block" || fail "bucket public access block incomplete"
    tag() { [[ "$1" == filing-intel ]] && ok "tag project on $2" || fail "tag project=filing-intel missing on $2"; }
    tag "$(aws s3api get-bucket-tagging --bucket $B --query "TagSet[?Key=='project'].Value" --output text 2>/dev/null)" bucket
    tag "$(aws lambda get-function --function-name filing-intel-scorer --query 'Tags.project' --output text 2>/dev/null)" lambda
    tag "$(aws ecr list-tags-for-resource --resource-arn arn:aws:ecr:$AWS_DEFAULT_REGION:$ACCT:repository/filing-intel --query "tags[?Key=='project'].Value" --output text 2>/dev/null)" ecr
    tag "$(aws logs list-tags-for-resource --resource-arn arn:aws:logs:$AWS_DEFAULT_REGION:$ACCT:log-group:/aws/lambda/filing-intel-scorer --query 'tags.project' --output text 2>/dev/null)" "log group"
    tag "$(aws events list-tags-for-resource --resource-arn arn:aws:events:$AWS_DEFAULT_REGION:$ACCT:rule/filing-intel-schedule --query "Tags[?Key=='project'].Value" --output text 2>/dev/null)" rule
    tag "$(aws iam get-role --role-name filing-intel-lambda --query "Role.Tags[?Key=='project'].Value" --output text 2>/dev/null)" role
    [[ $(aws events describe-rule --name filing-intel-schedule --query State --output text 2>/dev/null) == DISABLED ]] &&
      ok "rule filing-intel-schedule DISABLED" || fail "rule filing-intel-schedule not DISABLED"
    keys=$(for p in raw/8-K/ raw/10-Q/; do aws s3api list-objects-v2 --bucket $B --prefix $p --max-items 2 --query 'Contents[].Key' --output text 2>/dev/null | tr '\t' '\n'; done | grep -v '^None$' | grep .)
    if [[ -z "$keys" ]]; then fail "no objects under raw/8-K or raw/10-Q"; else
      sd=$(mktemp -d)
      for k in $keys; do aws s3 cp --only-show-errors "s3://$B/$k" "$sd/$(basename "$k")"; done
      chk objects "$sd"; rm -rf "$sd"
    fi
  fi
fi

# Every gate runs its own self-test (but the self-test's child runs don't recurse).
if [[ -z "${GATE_SELFTEST_CHILD:-}" ]]; then
  self_test >/tmp/fi_selftest.$$ 2>&1 && ok "$(tail -1 /tmp/fi_selftest.$$)" ||
    { cat /tmp/fi_selftest.$$; fail "self-test"; }
  rm -f /tmp/fi_selftest.$$
fi

if [[ $FAILS -gt 0 ]]; then echo "PHASE 1 GATE: FAIL ($FAILS)"; exit 1; fi
echo "PHASE 1 GATE: PASS"
