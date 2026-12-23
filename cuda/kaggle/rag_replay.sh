#!/usr/bin/env bash
# Phase 7: replay the RAG retriever's top-k calls through the CUDA kernel on a Kaggle GPU.
#   rag_replay.sh data     upload data/rag/topk_log/*.npz as private dataset <user>/filing-intel-rag-topk
#   rag_replay.sh kernel   push private GPU kernel filing-intel-rag-replay (kernel sources embedded)
#   rag_replay.sh wait     poll until finished (WAIT_MINS, default 20)
#   rag_replay.sh output   download rag_replay.json to results/phase7/
# Credentials: KAGGLE_USERNAME / KAGGLE_KEY env vars only.
set -euo pipefail
cd "$(dirname "$0")/../.."
K=.venv/bin/kaggle
U="${KAGGLE_USERNAME:?KAGGLE_USERNAME not set}"
SLUG=filing-intel-rag-replay
DS=filing-intel-rag-topk
D=.build/kaggle_p7
case "${1:-}" in
data)
  rm -rf "$D/data"; mkdir -p "$D/data"
  cp data/rag/topk_log/*.npz "$D/data/"
  echo "{\"title\": \"$DS\", \"id\": \"$U/$DS\", \"licenses\": [{\"name\": \"other\"}]}" > "$D/data/dataset-metadata.json"
  if $K datasets status "$U/$DS" >/dev/null 2>&1; then $K datasets version -p "$D/data" -m "rag eval topk calls" -q
  else $K datasets create -p "$D/data" -q; fi ;;
kernel)
  mkdir -p "$D/k"
  .venv/bin/python - "$D/k/run.py" <<'PY'
import sys
from pathlib import Path
files = ["cuda/topk_cosine.cu", "cuda/binding.cpp", "cuda/filing_topk.py"]
src = {f: Path(f).read_text() for f in files}
Path(sys.argv[1]).write_text(f"SOURCES = {src!r}\n" + Path("cuda/kaggle/rag_replay.py").read_text())
PY
  cat > "$D/k/kernel-metadata.json" <<J
{"id": "$U/$SLUG", "title": "$SLUG", "code_file": "run.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["$U/$DS"], "competition_sources": [], "kernel_sources": []}
J
  $K kernels push -p "$D/k" ;;
wait)
  end=$(( $(date +%s) + ${WAIT_MINS:-20} * 60 ))
  while :; do
    s=$($K kernels status "$U/$SLUG" 2>&1 | tail -1); echo "$(date -u +%FT%TZ) p7: $s"
    grep -qiE 'complete|error|cancel' <<<"$s" && exit 0
    [[ $(( $(date +%s) + 60 )) -gt $end ]] && exit 3
    sleep 60
  done ;;
output)
  rm -rf "$D/out"; mkdir -p "$D/out" results/phase7
  $K kernels output "$U/$SLUG" -p "$D/out" >/dev/null
  cp "$D/out/rag_replay.json" results/phase7/rag_replay.json && .venv/bin/python -c \
    "import json;d=json.load(open('results/phase7/rag_replay.json'));print({k:v for k,v in d.items() if k!='calls'})" ;;
*) echo "usage: $0 data|kernel|wait|output"; exit 2 ;;
esac
