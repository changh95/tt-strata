#!/usr/bin/env bash
# Build tt/lab/convert/lab_check.cpp against tt-lab's vendored host sources with tt-lab's own options (rules.py:5-10). Host only: no
# firmware, no runtime. usage: build_lab_check.sh OUT_BINARY   (run it under the CPU guard)
set -eu
out=${1:?usage: build_lab_check.sh OUT_BINARY}
here=$(cd "$(dirname "$0")" && pwd)
src="$here/../extra_code/qwen38_flash_next_regen/src"
opts=(-O2 -std=gnu++20 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror -Wno-unused-parameter)
[ "$(uname -m)" = x86_64 ] && opts+=(-march=x86-64-v3)
g++ "${opts[@]}" -I"$src" "$here/lab_check.cpp" "$src/requant.cpp" "$src/json.cpp" "$src/unicode.cpp" "$src/qwen38_ref.cpp" \
    "$src/tensor.cpp" "$src/gguf.cpp" "$src/tokenizer.cpp" -o "$out" -lpthread
