#!/usr/bin/env bash
# Install a pinned CUDA 13.2 nvcc into ~/tools/cuda-13.2 without touching apt sources.
# Why not pip: the nvidia-cuda-nvcc-cu12 wheels ship only ptxas, not the nvcc driver.
# Why 13.x: this box is Debian 13 (glibc 2.41); CUDA 12.8 and 12.9 headers fail to compile
# against it (cospi/sinpi "exception specification is incompatible"), and NVIDIA's debian13
# repo only carries 13.x. 13.x still targets sm_75 and sm_80. The .debs are plain binaries:
# we download them, check SHA-256 against the repo's Packages index, unpack with dpkg -x.
set -euo pipefail
V=13.2; DV=13-2; PV=13.2.86-1
DEST="${CUDA_HOME_LOCAL:-$HOME/tools/cuda-$V}"
[[ -x "$DEST/usr/local/cuda-$V/bin/nvcc" ]] && { echo "nvcc already at $DEST"; exit 0; }
R=https://developer.download.nvidia.com/compute/cuda/repos/debian13/x86_64
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
curl -fsSL "$R/Packages.gz" | gunzip > "$tmp/Packages"
mkdir -p "$DEST"
for n in cuda-nvcc cuda-crt cuda-cudart cuda-cudart-dev cuda-cccl cuda-driver-dev cuda-culibos-dev libnvvm; do
  f="$n-${DV}_${PV}_amd64.deb"
  curl -fsSL -o "$tmp/$f" "$R/$f"
  want=$(awk -v f="./$f" '$1=="Filename:"{hit=($2==f)} hit && $1=="SHA256:"{print $2; exit}' "$tmp/Packages")
  got=$(sha256sum "$tmp/$f" | cut -d' ' -f1)
  [[ -n "$want" && "$want" == "$got" ]] || { echo "sha256 mismatch for $f" >&2; exit 1; }
  dpkg -x "$tmp/$f" "$DEST"
done
"$DEST/usr/local/cuda-$V/bin/nvcc" --version | tail -2
