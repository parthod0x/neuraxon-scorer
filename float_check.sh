#!/usr/bin/env bash
# float_check.sh — the CONTROL: show the float twin is NOT build-invariant.
set -u
cd "$(dirname "$0")"
mkdir -p build
CL="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15"
declare -a OUT
run() {
  local tag="$1"; shift
  if "$@" -std=c++17 -I. float_twin.cpp -lm -o "build/ftx_$tag" 2>"build/fterr_$tag"; then
    local o; o="$(./build/ftx_$tag)"
    printf "%-20s %s\n" "$tag" "${o#FLOAT_WEIGHTS }"
    OUT+=("${o#FLOAT_WEIGHTS }")
  else
    printf "%-20s COMPILE FAILED\n" "$tag"
  fi
}
run gpp_O0               g++ -O0
run gpp_O3               g++ -O3
run gpp_O3_fast          g++ -O3 -ffast-math
run gpp_O3_native        g++ -O3 -march=native
run gpp_O3_fast_native   g++ -O3 -ffast-math -march=native
run clang_O0             clang++ $CL -O0
run clang_O3             clang++ $CL -O3
run clang_O3_fast        clang++ $CL -O3 -ffast-math
run clang_O3_native      clang++ $CL -O3 -march=native
run clang_O3_fast_native clang++ $CL -O3 -ffast-math -march=native
echo "----------------------------------------"
U="$(printf '%s\n' "${OUT[@]}" | sort -u | wc -l)"
echo "distinct FLOAT outputs across ${#OUT[@]} builds: $U"
if [ "$U" -gt 1 ]; then
  echo "RESULT: float twin DIVERGES (>=2 distinct) — fixed point is NECESSARY"
else
  echo "RESULT: float twin happened not to diverge on this box (still unsafe across archs)"
fi
