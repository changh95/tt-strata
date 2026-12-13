#!/usr/bin/env bash
# Build tt/lab/convert/lab_convert.cpp with tt-lab's vendored requant.cpp, json.cpp and unicode.cpp (json's UTF-8 helpers) and tt-lab's
# own compile options (rules.py compile_opts, incl. -ffp-contract=off since Q-L U1-2).
# usage: build_lab_convert.sh OUT_BINARY   (host only: no SFPI, no firmware; run it under the CPU guard)
set -eu
out=${1:?usage: build_lab_convert.sh OUT_BINARY}
here=$(cd "$(dirname "$0")" && pwd)
src="$here/../extra_code/qwen38_flash_next_regen/src"
opts=(-O3 -std=gnu++20 -ffp-contract=off -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror -Wno-unused-parameter)
[ "$(uname -m)" = x86_64 ] && opts+=(-march=x86-64-v3)
g++ "${opts[@]}" -I"$src" "$src/requant.cpp" "$src/json.cpp" "$src/unicode.cpp" "$here/lab_convert.cpp" -o "$out"
