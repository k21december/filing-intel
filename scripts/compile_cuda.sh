#!/usr/bin/env bash
# Compile cuda/topk_cosine.cu for sm_75 (T4) and sm_80 (A100) to PTX and cubin. No GPU needed.
# Usage: compile_cuda.sh [path/to/topk_cosine.cu]   (default: the repo copy; the gate's self-test
# passes a planted broken copy). Writes to .build/cuda/. Exit 0 only if all four builds succeed.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${1:-$REPO/cuda/topk_cosine.cu}"
NVCC="${NVCC:-$HOME/tools/cuda-13.2/usr/local/cuda-13.2/bin/nvcc}"
[[ -x "$NVCC" ]] || bash "$REPO/scripts/install_nvcc.sh" >/dev/null
OUT="${COMPILE_OUT:-$REPO/.build/cuda}"
mkdir -p "$OUT"
for sm in 75 80; do
  "$NVCC" -std=c++17 -O3 -arch=sm_$sm -ptx "$SRC" -o "$OUT/topk_cosine.sm_$sm.ptx"
  "$NVCC" -std=c++17 -O3 -arch=sm_$sm -cubin -Xptxas -v "$SRC" -o "$OUT/topk_cosine.sm_$sm.cubin" 2>"$OUT/ptxas.sm_$sm.log"
  echo "ok: sm_$sm ptx $(wc -c <"$OUT/topk_cosine.sm_$sm.ptx")B cubin $(wc -c <"$OUT/topk_cosine.sm_$sm.cubin")B"
done
