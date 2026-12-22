#!/usr/bin/env bash
# Build and run Seppia's own CPU test suite on one prepared profile. No GPU, no CUDA compiler.
# Usage: PREPARE_ONLY=1 bash tools/build.sh stock   (or a full build), then bash tools/cputests.sh stock
set -euo pipefail
cd "$(dirname "$0")/.."
profile=${1:-daily}
src="$PWD/runs/$profile/source"
out="$PWD/runs/$profile/cpu-tests"
[[ -f "$src/CMakeLists.txt" ]] || { echo "Prepare runs/$profile/source first with tools/build.sh" >&2; exit 1; }
mkdir "$out" || { echo "Keep previous results. Move $out first." >&2; exit 1; }
mkdir -p "$PWD/runs/$profile/tmp"
export TMPDIR="$PWD/runs/$profile/tmp" CUDA_VISIBLE_DEVICES=
cmake -S "$src" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DSEPPIA_ENABLE_CUDA=OFF -DSEPPIA_BUILD_TESTS=ON -DSEPPIA_BUILD_CLI=OFF > "$out/configure.txt"
cmake --build "$out" --parallel "${JOBS:-4}" > "$out/build.txt"
# Serial run. Some upstream tests bind loopback ports.
ctest --test-dir "$out" -L cpu --output-on-failure --timeout "${TEST_TIMEOUT:-300}" | tee "$out/ctest.txt"
