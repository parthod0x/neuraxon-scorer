#!/usr/bin/env bash
# build_check.sh — prove bit-identical scorer output across compilers and
# optimization/fast-math/arch settings. This is the determinism thesis: the
# integer core is invariant where a float twin would not be.
set -u
cd "$(dirname "$0")"
mkdir -p build
declare -a RESULTS
PASS=1
REF=""

run() {
  local tag="$1"; shift
  local bin="build/scorer_$tag"
  if ! "$@" -std=c++17 -I. scorer.cpp -o "$bin" 2> "build/err_$tag.txt"; then
    echo "[$tag] COMPILE FAILED"; cat "build/err_$tag.txt"; PASS=0; return
  fi
  local out; out="$("$bin")"
  local h; h="$(printf '%s' "$out" | sha256sum | cut -c1-16)"
  RESULTS+=("$tag  $h")
  if [ -z "$REF" ]; then REF="$out"; REFH="$h"; fi
  if [ "$out" != "$REF" ]; then PASS=0; echo "[$tag] DIVERGES"; fi
}

# g++ matrix
run "gpp_O0"            g++     -O0
run "gpp_O2"            g++     -O2
run "gpp_O3"            g++     -O3
run "gpp_O3_fast"       g++     -O3 -ffast-math
run "gpp_O3_native"     g++     -O3 -march=native
run "gpp_O3_fast_native" g++    -O3 -ffast-math -march=native
# clang++ matrix (point clang at the GCC 15 libstdc++)
CLANG="clang++ --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15"
run "clang_O0"          $CLANG -O0
run "clang_O2"          $CLANG -O2
run "clang_O3"          $CLANG -O3
run "clang_O3_fast"     $CLANG -O3 -ffast-math
run "clang_O3_native"   $CLANG -O3 -march=native
run "clang_O3_fast_native" $CLANG -O3 -ffast-math -march=native

echo "----------------------------------------"
echo "reference output:"
echo "$REF" | sed 's/^/    /'
echo "----------------------------------------"
printf '%s\n' "${RESULTS[@]}"
echo "----------------------------------------"
UNIQ="$(printf '%s\n' "${RESULTS[@]}" | awk '{print $2}' | sort -u | wc -l)"
echo "distinct output hashes across ${#RESULTS[@]} builds: $UNIQ"
if [ "$PASS" = 1 ] && [ "$UNIQ" = 1 ]; then
  echo "RESULT: PASS — bit-identical across all builds"
  exit 0
else
  echo "RESULT: FAIL"
  exit 1
fi
