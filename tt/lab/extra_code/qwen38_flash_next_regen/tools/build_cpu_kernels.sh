#!/usr/bin/env bash
# tt-strata Q-L B3 (H2): Strata's CPU expert kernels for the CPU expert lane (src/qwen38_cpu_lane.cpp), built from this
# repository's own upstream sources (src/kernels/cpu, the vendored third_party/strata-ggml), unmodified, with Strata's CMake:
# the strata_kernels_cpu target with the native (ggml-cpu) expert rows, ggml-cpu and ggml-base, static and position-independent
# so libstrata_lab.so can take them in. No GPU backend, no tests. Output: _out/cpuk/ (the archives) and the stamp in $1.
# usage: tools/build_cpu_kernels.sh STAMP   (run from tt/lab/extra_code/qwen38_flash_next_regen)
set -eu
stamp=${1:?usage: build_cpu_kernels.sh STAMP}
repo=$(cd ../../../.. && pwd)
[ -f "$repo/cmake/backends/cpu.cmake" ] || { echo "build_cpu_kernels.sh: $repo is not the tt-strata checkout" >&2; exit 2; }
out=$(pwd)/_out/cpuk
cmake -S "$repo" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DGGML_OPENMP=OFF > "$out.configure.log" 2>&1 || { tail -30 "$out.configure.log" >&2; exit 1; }
cmake --build "$out" --target strata_kernels_cpu ggml-cpu ggml-base -j "$(nproc)" > "$out.build.log" 2>&1 \
  || { tail -30 "$out.build.log" >&2; exit 1; }
for a in libstrata_kernels_cpu.a ggml/src/libggml-cpu.a ggml/src/libggml-base.a; do
  [ -f "$out/$a" ] || { echo "build_cpu_kernels.sh: no $out/$a" >&2; exit 1; }
done
touch "$stamp"
