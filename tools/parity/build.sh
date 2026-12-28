#!/usr/bin/env bash
# Compile only. Never opens a model, loads the libraries, or modifies Seppia.
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=""
src=$(realpath "${1:?supply a Lane134 source directory}")
here=$(cd "$(dirname "$0")" && pwd)
out=${2:?supply a new output directory}
test -f "$src/src/kernels/gdn/prefill.cu"
test -f "$src/src/kernels/moe/wgemm_q8.cu"
mkdir -- "$out"
out=$(realpath "$out")
export TMPDIR="$out"
flags=(-std=c++20 -O3 -DNDEBUG -arch=sm_86 -Xcompiler=-fPIC "-I$src/src" "-I$src/include")
link=(-shared --cudart static -Xlinker=-z,defs)
for part in gdn/{prefill,recurrent,norm_gated,conv1d} moe/{route,wgemm_q8}; do
    nvcc "${flags[@]}" -c "$src/src/kernels/$part.cu" -o "$out/${part##*/}.o"
done
nvcc "${flags[@]}" "${link[@]}" "$here/rec36.cpp" \
    "$out"/{prefill,recurrent,norm_gated,conv1d}.o -o "$out/rec36.so"
nvcc "${flags[@]}" "${link[@]}" "$here/experts37.cu" \
    "$out"/{route,wgemm_q8}.o -o "$out/kernels37.so"
nvcc "${flags[@]}" "${link[@]}" "$here/merge37.cu" -o "$out/blend37.so"
