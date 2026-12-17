#!/usr/bin/env bash
# Phase 2 Kaggle driver. Steps are separate so each finishes fast and can be rerun:
#   push.sh dataset        # create/version the private dataset from data/datasets/ (text + labels only)
#   push.sh kernel a|b     # render ml/kaggle/train.py with TASK=a|b into .build/ and push it (GPU, private)
#   push.sh poll a|b       # one status poll, appended to data/logs/kaggle_poll.log and BUILDLOG.md
#   push.sh wait a|b       # poll every 4 min for up to 9 min; exit 0 when the kernel finished, 3 if still running
#   push.sh output a|b     # download outputs into data/kaggle_out/<task>/
# Credentials: KAGGLE_USERNAME / KAGGLE_KEY env vars only (the kaggle CLI reads them).
set -euo pipefail
cd "$(dirname "$0")/../.."
K=.venv/bin/kaggle
U="${KAGGLE_USERNAME:?KAGGLE_USERNAME not set}"
DS="$U/filing-intel-data"
mkdir -p data/logs .build
slug() { echo "filing-intel-train-$1"; }

case "$1" in
dataset)
  cat > data/datasets/dataset-metadata.json <<J
{"title": "filing-intel-data", "id": "$DS", "licenses": [{"name": "other"}]}
J
  if $K datasets status "$DS" >/dev/null 2>&1; then
    $K datasets version -p data/datasets -m "rebuild $(date -u +%FT%TZ)" -r skip
  else
    $K datasets create -p data/datasets -r skip   # private by default (no --public)
  fi ;;
kernel)
  d=.build/kaggle_$2; rm -rf "$d"; mkdir -p "$d"
  sed "s/^TASK = \"a\"$/TASK = \"$2\"/" ml/kaggle/train.py > "$d/train.py"
  grep -q "^TASK = \"$2\"$" "$d/train.py"
  cat > "$d/kernel-metadata.json" <<J
{"id": "$U/$(slug "$2")", "title": "$(slug "$2")", "code_file": "train.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["$DS"], "competition_sources": [], "kernel_sources": []}
J
  $K kernels push -p "$d"
  echo "{\"task\": \"$2\", \"pushed_utc\": \"$(date -u +%FT%TZ)\"}" > "data/logs/kaggle_push_$2.json" ;;
poll)
  s=$($K kernels status "$U/$(slug "$2")" 2>&1 | tail -1)
  t0=$(sed -n 's/.*"pushed_utc": "\([^"]*\)".*/\1/p' "data/logs/kaggle_push_$2.json" 2>/dev/null)
  el=$(( $(date -u +%s) - $(date -u -d "${t0:-now}" +%s) ))
  line="$(date -u +%FT%TZ) task $2 elapsed $((el / 60))m$((el % 60))s: $s"
  echo "$line" | tee -a data/logs/kaggle_poll.log
  echo "- kaggle poll $line" >> BUILDLOG.md ;;
wait)  # poll every ${POLL_SECS:-240}s for at most ${WAIT_MINS:-9} min (keeps each call short); exit 0 once finished
  end=$(( $(date +%s) + ${WAIT_MINS:-9} * 60 ))
  while :; do
    out=$("$0" poll "$2"); echo "$out"
    grep -qiE 'complete|error|cancel' <<<"$out" && exit 0
    [[ $(( $(date +%s) + ${POLL_SECS:-240} )) -gt $end ]] && exit 3
    sleep "${POLL_SECS:-240}"
  done ;;
output)
  mkdir -p "data/kaggle_out/$2"
  $K kernels output "$U/$(slug "$2")" -p "data/kaggle_out/$2" ;;
*) echo "usage: $0 dataset|kernel a|b|poll a|b|output a|b"; exit 2 ;;
esac
