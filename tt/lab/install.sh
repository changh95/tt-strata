#!/usr/bin/env bash
# install.sh — tt-model-manager v6 bare-metal installer for Qwen3.8-Flash-Next (QuietBox 2)
# Invoked by `tt-model pull apbernalTT/qwen3.8-flash-next-qb2-regen` as:
#   bash "$HERE/install.sh" "$HERE/venv"
#
# tt-lab is a self-contained bare-metal C++20 binary with embedded Blackhole RISC-V
# firmware and a bundled glibc/libstdc++ loader — zero Python, PyTorch, TT-Metal, SFPI,
# Docker, or vLLM runtime dependencies are required.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${1:-$HERE/venv}"

# 1. Verify binary & bundled runtime loader integrity
if command -v sha256sum >/dev/null 2>&1; then
  (cd "$HERE" && sha256sum -c SHA256SUMS)
elif command -v shasum >/dev/null 2>&1; then
  (cd "$HERE" && shasum -a 256 -c SHA256SUMS)
else
  echo "install.sh: warning: sha256sum/shasum not found; skipping checksum verification" >&2
fi

chmod +x "$HERE/bin/tt-lab" "$HERE/runtime/ld-linux-x86-64.so.2" "$HERE/run.sh"

# 2. Host sanity checks
OS="$(uname -s)"
ARCH="$(uname -m)"
if [[ "$OS" == "Linux" && "$ARCH" != "x86_64" ]]; then
  echo "install.sh: error: tt-lab requires Linux x86_64 (detected $OS $ARCH)" >&2
  exit 1
fi
if [[ "$OS" == "Linux" && ! -e /dev/tenstorrent/0 ]]; then
  echo "install.sh: warning: /dev/tenstorrent/0 not found — QuietBox 2 (4x Blackhole p300c, KMD >= 2.11.0) is required to serve" >&2
fi

# 3. Populate lightweight $VENV marker directory (tt-model checks $VENV exists to detect installed state).
#    Record a Python with huggingface_hub if available so run.sh can fetch weights on demand when
#    `tt-model serve` is invoked without a prior `tt-model pull --with-weights`.
mkdir -p "$VENV/bin"
HF_PY=""
CANDIDATES=()
if [[ -r "/proc/${PPID:-0}/exe" ]]; then
  PP_DIR="$(dirname "$(readlink -f "/proc/${PPID}/exe" 2>/dev/null || true)")"
  [[ -n "$PP_DIR" ]] && CANDIDATES+=("$PP_DIR/python" "$PP_DIR/python3")
fi
if command -v tt-model >/dev/null 2>&1; then
  TTM_DIR="$(cd "$(dirname "$(command -v tt-model)")" && pwd)"
  CANDIDATES+=("$TTM_DIR/python" "$TTM_DIR/python3")
fi
if command -v python3 >/dev/null 2>&1; then
  CANDIDATES+=("$(command -v python3)")
fi
for cand in ${CANDIDATES[@]+"${CANDIDATES[@]}"}; do
  if [[ -x "$cand" ]] && "$cand" -c "import huggingface_hub" >/dev/null 2>&1; then
    HF_PY="$cand"
    break
  fi
done
if [[ -n "$HF_PY" ]]; then
  ln -sf "$HF_PY" "$VENV/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  ln -sf "$(command -v python3)" "$VENV/bin/python"
fi

cat > "$VENV/bare-metal.txt" <<'META'
engine=tt-lab
engine_commit=8669a268
runtime=bundled-glibc
META

echo "install.sh: tt-lab v6 bare-metal bundle ready at $HERE (full source in $HERE/extra_code/qwen38_flash_next_regen)" >&2
