#!/usr/bin/env bash
# Rebuild the experimental 275 W long-context engine. No inference or driver changes.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
out="$PWD/runs/lane134"
mkdir -p runs
mkdir "$out" || { echo "Use a fresh checkout or move the existing runs/lane134 first." >&2; exit 1; }
mkdir "$out/source" "$out/tmp"
export TMPDIR="$out/tmp"
archive="$out/v0.8.5.tar.gz"
if [[ -n ${SOURCE_ARCHIVE:-} ]]; then
    cp "$SOURCE_ARCHIVE" "$archive"
else
    curl --fail --location --proto '=https' --proto-redir '=https' --retry 2 \
      -o "$archive" https://codeload.github.com/sfumato-ai/seppia/tar.gz/refs/tags/v0.8.5
fi
echo "fff597062d34b0af2c3de3c4564fc2ca8049f21c4245137abc1899d2719f7b05  $archive" | sha256sum -c -
tar --no-same-owner -xzf "$archive" --strip-components=1 -C "$out/source"
cmp patches/LICENSE "$out/source/LICENSE"
patch --batch --forward --fuzz=0 -p1 -d "$out/source" < patches/lane134.patch
(cd "$out/source"; sha256sum -c ../../../patches/lane134.sha256)
if [[ ${1:-} == --source-only ]]; then exit 0; fi
nvcc=${NVCC:-$(command -v nvcc)}
cuda_root=$(dirname "$(dirname "$(realpath "$nvcc")")")
export CPLUS_INCLUDE_PATH="$cuda_root/targets/x86_64-linux/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
cmake -S "$out/source" -B "$out/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSEPPIA_BUILD_TESTS=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER="$nvcc"
cmake --build "$out/build" --target seppia --parallel "${JOBS:-3}"
sha256sum "$out/build/seppia"
