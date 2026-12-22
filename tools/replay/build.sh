#!/usr/bin/env bash
# Build the CPU replay harness. No CUDA compiler, GPU, server or model weights.
# usage: SOURCE_ARCHIVE=seppia.tar.gz tools/replay/build.sh [shipped|swarm57]
#   shipped  patches 01-04 only, total time only
#   swarm57  adds patch 30 with per-stage counters and the optional fast encoder
set -euo pipefail
cd "$(dirname "$0")/../.."
sha=3b9df2c1a4af151919df24aeccce57b369999e0aa85afa0b7fc079ad2725051a
profile=${1:-swarm57}
case "$profile" in shipped|swarm57) ;; *) echo 'Expected shipped or swarm57' >&2; exit 2;; esac
: "${SOURCE_ARCHIVE:?Set SOURCE_ARCHIVE to the pinned Seppia archive (see tools/build.sh)}"
printf '%s  %s\n' "$sha" "$SOURCE_ARCHIVE" | sha256sum -c - >/dev/null
out="$PWD/runs/replay-$profile"
mkdir -p runs
mkdir "$out" || { echo "Move $out first." >&2; exit 1; }
mkdir "$out/source" "$out/tmp"
export TMPDIR="$out/tmp"
tar --no-same-owner -xzf "$SOURCE_ARCHIVE" --strip-components=1 -C "$out/source"
for file in patches/0[1-4]*.patch; do
    patch --batch --forward --fuzz=0 -p1 -d "$out/source" < "$file"
done
if [[ "$profile" == swarm57 ]]; then
    patch --batch --forward --fuzz=0 -p1 -d "$out/source" < patches/30-swarm57-prompt-cache.patch
fi
cmake -S "$out/source" -B "$out/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSEPPIA_ENABLE_CUDA=OFF -DSEPPIA_BUILD_CLI=OFF -DSEPPIA_BUILD_TESTS="${ENGINE_TESTS:-OFF}" \
  -DCMAKE_PROJECT_seppia_INCLUDE="$PWD/tools/replay/replay.cmake"
cmake --build "$out/build" --target replay --parallel "${JOBS:-4}"
echo "$out/build/replay"
