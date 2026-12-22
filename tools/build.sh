#!/usr/bin/env bash
# Build in a fresh directory. No GPU inference or privileged installation.
set -euo pipefail
cd "$(dirname "$0")/.."
rev=f49050c08155100b75aa36db20d98ace8dd0c985
sha=3b9df2c1a4af151919df24aeccce57b369999e0aa85afa0b7fc079ad2725051a
profile=${1:-daily}
case "$profile" in stock|tune28|daily|replay) ;; *) echo 'Expected stock, tune28, daily or replay' >&2; exit 2;; esac
out="$PWD/runs/$profile"
mkdir -p runs
mkdir "$out" || { echo "Keep previous builds. Use another checkout or move $out first." >&2; exit 1; }
archive="$out/source.tar.gz"
if [[ -n ${SOURCE_ARCHIVE:-} ]]; then
    cp "$SOURCE_ARCHIVE" "$archive"
else
    curl -fLsS --proto '=https' --proto-redir '=https' -o "$archive" "https://codeload.github.com/zengjiajun0623/seppia/tar.gz/$rev"
fi
printf '%s  %s\n' "$sha" "$archive" | sha256sum -c -
mkdir "$out/source" "$out/tmp"
tar --no-same-owner -xzf "$archive" --strip-components=1 -C "$out/source"
for file in patches/0*.patch; do
    [[ "$profile" != stock ]] || break
    if [[ "$file" == patches/03* && "$profile" != daily ]]; then continue; fi
    if [[ "$file" == patches/04* && "$profile" == replay ]]; then continue; fi
    patch --batch --forward --fuzz=0 -p1 -d "$out/source" < "$file"
done
export TMPDIR="$out/tmp"
cmake -S "$out/source" -B "$out/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DSEPPIA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="${SM:-86}" -DCMAKE_CUDA_COMPILER="${NVCC:-$(command -v nvcc)}"
cmake --build "$out/build" --target seppia --parallel "${JOBS:-4}"
sha256sum "$out/build/seppia"
