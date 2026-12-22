#!/usr/bin/env bash
# Build in a fresh directory. No GPU inference or privileged installation.
set -euo pipefail
cd "$(dirname "$0")/.."
rev=f49050c08155100b75aa36db20d98ace8dd0c985
sha=3b9df2c1a4af151919df24aeccce57b369999e0aa85afa0b7fc079ad2725051a
profile=${1:-daily}
# Patch series per profile. daily is the published reference and stays as it was.
# fable is daily plus the fixes from the first development pass. See PATCHES.md.
# lab is fable plus speed candidates that are off unless a switch is set. It is for A/B runs, not for serving.
case "$profile" in
    stock) series=() ;;
    replay) series=(01 02) ;;
    tune28) series=(01 02 04) ;;
    daily) series=(01 02 03 04) ;;
    fable) series=(01 02 03 04 10 11 12 13 14 15 16 22) ;;
    fable23) series=(01 02 03 04 10 11 12 13 14 15 16 22 23) ;;  # fable plus the width-rule switch (rejected, kept for study)
    lab) series=(01 02 03 04 10 11 12 13 14 15 16 22 21 24 25 26 27 28 29) ;;
    head33) series=(01 02 03 04 10 11 12 13 14 15 16 22 23 33) ;;  # fable23 plus the pruned output head (a measured loss, kept for study)
    *) echo 'Expected stock, tune28, daily, fable, fable23, lab, head33 or replay' >&2; exit 2;;
esac
# OUT names the folder under runs/. Default is the profile name.
out="$PWD/runs/${OUT:-$profile}"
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
for number in "${series[@]}"; do
    files=(patches/"$number"-*.patch)
    [[ ${#files[@]} == 1 && -f ${files[0]} ]] || { echo "Expected one patch numbered $number" >&2; exit 1; }
    patch --batch --forward --fuzz=0 -p1 -d "$out/source" < "${files[0]}"
done
# PREPARE_ONLY=1 stops after the verified unpack and patch step. Used by tools/cputests.sh.
if [[ -n ${PREPARE_ONLY:-} ]]; then echo "Prepared $out/source"; exit 0; fi
export TMPDIR="$out/tmp"
# REPRO=1 maps the source directory to "." in host code. The original recipe (unset) embeds absolute paths.
# That is not enough for one hash from every checkout: nvcc names kernels in anonymous namespaces with a
# hash of the absolute source path, and it records the names of its temporary files, which carry its
# process id, in the symbol table. So REPRO=1 binaries of equal source differ from build to build.
# REPRO=2 also builds under bubblewrap, without network, with the output folder mounted at one fixed path,
# and writes build/seppia.id: the sha256 of the binary without its symbol table. Equal source then gives an
# equal id from any checkout. Compare ids, not the sha256 of the binary.
extra=() inside=() src="$out/source" bld="$out/build"
if [[ ${REPRO:-} == 2 ]]; then
    command -v bwrap >/dev/null || { echo 'REPRO=2 needs bubblewrap (bwrap)' >&2; exit 1; }
    fixed=/tmp/seppia-build
    inside=(bwrap --dev-bind / / --tmpfs /tmp --bind "$out" "$fixed" --unshare-net --die-with-parent
            --chdir "$fixed" --setenv TMPDIR "$fixed/tmp")
    src="$fixed/source" bld="$fixed/build"
fi
if [[ -n ${REPRO:-} ]]; then
    map="-ffile-prefix-map=$src=."
    extra=(-DCMAKE_C_FLAGS="$map" -DCMAKE_CXX_FLAGS="$map" -DCMAKE_CUDA_FLAGS="-Xcompiler=$map")
fi
"${inside[@]}" cmake -S "$src" -B "$bld" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DSEPPIA_BUILD_TESTS=OFF "${extra[@]}" \
  -DCMAKE_CUDA_ARCHITECTURES="${SM:-86}" -DCMAKE_CUDA_COMPILER="${NVCC:-$(command -v nvcc)}"
"${inside[@]}" cmake --build "$bld" --target seppia --parallel "${JOBS:-4}"
sha256sum "$out/build/seppia"
if [[ ${REPRO:-} == 2 ]]; then
    objcopy --strip-all "$out/build/seppia" "$out/tmp/seppia.stripped"
    sha256sum "$out/tmp/seppia.stripped" | cut -d' ' -f1 > "$out/build/seppia.id"
    rm "$out/tmp/seppia.stripped"
    echo "id $(cat "$out/build/seppia.id")  build/seppia.id: sha256 without the symbol table"
fi
