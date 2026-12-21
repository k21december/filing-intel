#!/usr/bin/env bash
# Phase 3 Kaggle driver (GPU, private kernel filing-intel-cuda-topk).
#   push.sh kernel   render cuda/kaggle/run_kaggle.py with the exact bytes of the kernel sources
#                    embedded (so the hash it reports is the hash of what it compiled) and push it
#   push.sh wait     poll every ${POLL_SECS:-240}s for up to ${WAIT_MINS:-9} min; 0 when finished, 3 if running
#   push.sh output   download outputs to data/kaggle_out/p3/ and copy the JSONs to results/phase3/
# Input: embeddings_a.npy from the Phase 2 kernel filing-intel-train-a, mounted via kernel_sources.
# Credentials: KAGGLE_USERNAME / KAGGLE_KEY env vars only (the kaggle CLI reads them).
set -euo pipefail
cd "$(dirname "$0")/../.."
K=.venv/bin/kaggle
U="${KAGGLE_USERNAME:?KAGGLE_USERNAME not set}"
SLUG=filing-intel-cuda-topk
D=.build/kaggle_p3
mkdir -p data/logs

case "${1:-}" in
kernel)
  rm -rf "$D"; mkdir -p "$D"
  .venv/bin/python - "$D/run.py" <<'PY'
import sys
from pathlib import Path
files = ["cuda/topk_cosine.cu", "cuda/binding.cpp", "cuda/filing_topk.py", "scripts/neighbors.py"]
src = {f: Path(f).read_text() for f in files}
Path(sys.argv[1]).write_text(f"SOURCES = {src!r}\n" + Path("cuda/kaggle/run_kaggle.py").read_text())
PY
  cat > "$D/kernel-metadata.json" <<J
{"id": "$U/$SLUG", "title": "$SLUG", "code_file": "run.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": [], "competition_sources": [], "kernel_sources": ["$U/filing-intel-train-a"]}
J
  $K kernels push -p "$D"
  echo "{\"pushed_utc\": \"$(date -u +%FT%TZ)\", \"cu_sha256\": \"$(sha256sum cuda/topk_cosine.cu | cut -d' ' -f1)\"}" > data/logs/kaggle_push_p3.json ;;
wait)
  end=$(( $(date +%s) + ${WAIT_MINS:-9} * 60 ))
  while :; do
    s=$($K kernels status "$U/$SLUG" 2>&1 | tail -1)
    echo "$(date -u +%FT%TZ) p3: $s" | tee -a data/logs/kaggle_poll.log
    grep -qiE 'complete|error|cancel' <<<"$s" && exit 0
    [[ $(( $(date +%s) + ${POLL_SECS:-240} )) -gt $end ]] && exit 3
    sleep "${POLL_SECS:-240}"
  done ;;
output)
  rm -rf data/kaggle_out/p3; mkdir -p data/kaggle_out/p3 results/phase3
  $K kernels output "$U/$SLUG" -p data/kaggle_out/p3 >/dev/null
  for f in bench.json correctness.json neighbors.json; do
    [[ -s data/kaggle_out/p3/$f ]] && cp data/kaggle_out/p3/$f results/phase3/$f || echo "missing $f"
  done
  ls -la results/phase3 ;;
*) echo "usage: $0 kernel|wait|output"; exit 2 ;;
esac
