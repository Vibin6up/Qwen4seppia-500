#!/usr/bin/env bash
# Print a patch for the series: every file that differs between two unpacked source trees.
# Usage: bash tools/mkpatch.sh OLD_TREE NEW_TREE > patches/NN-topic.patch
# Stable order, a/ and b/ labels, no timestamps. Apply with patch --fuzz=0 -p1.
set -euo pipefail
old=$(realpath "$1") new=$(realpath "$2")
{ diff -rqN "$old" "$new" || true; } | sed -n 's/^Files \(.*\) and .* differ$/\1/p' | LC_ALL=C sort |
while IFS= read -r path; do
    rel=${path#"$old"/}
    a="a/$rel" b="b/$rel"
    [[ -e "$old/$rel" ]] || a=/dev/null
    [[ -e "$new/$rel" ]] || b=/dev/null
    diff -uN --label "$a" --label "$b" "$old/$rel" "$new/$rel" || [[ $? == 1 ]]
done
