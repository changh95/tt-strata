#!/usr/bin/env bash
# run.sh — tt-model-manager v6 bare-metal launcher for Qwen3.8-Flash-Next on QuietBox 2
# Invoked by `tt-model serve apbernalTT/qwen3.8-flash-next-qb2-regen` as:
#   bash "$HERE/run.sh" --port <PORT> [extra_args...]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

WEIGHTS_REPO="${TT_QWEN_WEIGHTS_REPO:-apbernalTT/Qwen3.8-Flash-Next-QB2-ttq}"
WEIGHTS_REV="${TT_MODEL_WEIGHTS_REVISION:-f7b1d598cbb84882743c3de3515fe68afbd413d4}"
NCHIPS=4

HOST="127.0.0.1"
PORT="20000"
MODEL_NAME="${WEIGHTS_REPO}"
HAS_USERS=0
HAS_CONTEXT=0
HAS_MTP=0
HAS_VISION=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="$2"; shift 2 ;;
    --host=*)
      HOST="${1#*=}"; shift ;;
    --port)
      PORT="$2"; shift 2 ;;
    --port=*)
      PORT="${1#*=}"; shift ;;
    --served-model-name)
      MODEL_NAME="$2"; shift 2 ;;
    --served-model-name=*)
      MODEL_NAME="${1#*=}"; shift ;;
    --users)
      HAS_USERS=1; EXTRA_ARGS+=(--users "$2"); shift 2 ;;
    --users=*)
      HAS_USERS=1; EXTRA_ARGS+=(--users "${1#*=}"); shift ;;
    --context|--max-seq)
      HAS_CONTEXT=1; EXTRA_ARGS+=(--context "$2"); shift 2 ;;
    --context=*|--max-seq=*)
      HAS_CONTEXT=1; EXTRA_ARGS+=(--context "${1#*=}"); shift ;;
    --mtp)
      HAS_MTP=1; EXTRA_ARGS+=(--mtp "$2"); shift 2 ;;
    --mtp=*)
      HAS_MTP=1; EXTRA_ARGS+=(--mtp "${1#*=}"); shift ;;
    --no-mtp)
      HAS_MTP=1; EXTRA_ARGS+=(--no-mtp); shift ;;
    --vision|--no-vision)
      HAS_VISION=1; EXTRA_ARGS+=("$1"); shift ;;
    --prefix-cache-slots=*)
      EXTRA_ARGS+=(--prefix-cache-slots "${1#*=}"); shift ;;
    --router-fmt=*)
      EXTRA_ARGS+=(--router-fmt "${1#*=}"); shift ;;
    --shexp-fmt=*)
      EXTRA_ARGS+=(--shexp-fmt "${1#*=}"); shift ;;
    *)
      EXTRA_ARGS+=("$1"); shift ;;
  esac
done

# Respect TT_VISIBLE_DEVICES if set (tt-model / scheduler convention) -> bridge to TT_LAB_DEVICES
if [[ -n "${TT_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -ra _GRANT <<< "$TT_VISIBLE_DEVICES"
  if (( ${#_GRANT[@]} < NCHIPS )); then
    echo "run.sh: this model needs $NCHIPS chip(s) but TT_VISIBLE_DEVICES grants ${#_GRANT[@]} ($TT_VISIBLE_DEVICES)" >&2
    exit 1
  fi
  if [[ -z "${TT_LAB_DEVICES:-}" ]]; then
    export TT_LAB_DEVICES="${TT_VISIBLE_DEVICES}"
  fi
fi

# Resolve default HF hub cache matching tt-model runtime.serve_hub_cache(dest)
DEFAULT_HUB_DIR="${HF_HUB_CACHE:-${HF_HOME:-$HERE/.hf}/hub}"
REPO_DIR_NAME="models--${WEIGHTS_REPO//\//--}"

has_weights() {
  local d="$1"
  [[ -d "$d" && -f "${d}/model-bfp4e-bfp8d-mtp.ttq" && -f "${d}/ple-table.bin" && -f "${d}/tokenizer.json" ]]
}

find_weights_dir() {
  if [[ -n "${TT_QWEN_WEIGHTS_DIR:-}" ]] && has_weights "${TT_QWEN_WEIGHTS_DIR}"; then
    echo "${TT_QWEN_WEIGHTS_DIR}"
    return 0
  fi

  local hub_dirs=()
  [[ -n "${HF_HUB_CACHE:-}" ]] && hub_dirs+=("$HF_HUB_CACHE")
  [[ -n "${HF_HOME:-}" ]] && hub_dirs+=("${HF_HOME}/hub")
  hub_dirs+=("$HERE/.hf/hub")
  [[ -n "${HOME:-}" ]] && hub_dirs+=("${HOME}/.cache/huggingface/hub")
  hub_dirs+=("/hf/hub")

  local hub model_root rev cand
  for hub in ${hub_dirs[@]+"${hub_dirs[@]}"}; do
    model_root="${hub}/${REPO_DIR_NAME}"
    if has_weights "${model_root}/snapshots/${WEIGHTS_REV}"; then
      echo "${model_root}/snapshots/${WEIGHTS_REV}"
      return 0
    fi
    if [[ -f "${model_root}/refs/main" ]]; then
      rev="$(tr -d '\r\n' < "${model_root}/refs/main")"
      if has_weights "${model_root}/snapshots/${rev}"; then
        echo "${model_root}/snapshots/${rev}"
        return 0
      fi
    fi
    if [[ -d "${model_root}/snapshots" ]]; then
      cand="$(ls -1dt "${model_root}/snapshots/"* 2>/dev/null | head -n 1 || true)"
      if [[ -n "$cand" ]] && has_weights "$cand"; then
        echo "$cand"
        return 0
      fi
    fi
  done
  return 1
}

download_weights() {
  local target_hub="$1"
  mkdir -p "$target_hub"
  echo "run.sh: weights not cached locally; downloading ${WEIGHTS_REPO}@${WEIGHTS_REV:0:8} into ${target_hub} ..." >&2

  local py=""
  for cand in "$HERE/venv/bin/python" "$(command -v python3 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]] && "$cand" -c "import huggingface_hub" >/dev/null 2>&1; then
      py="$cand"
      break
    fi
  done

  if [[ -n "$py" ]]; then
    "$py" - "$WEIGHTS_REPO" "$WEIGHTS_REV" "$target_hub" <<'PYDL'
import sys
from huggingface_hub import snapshot_download
repo_id, rev, cache_dir = sys.argv[1], sys.argv[2], sys.argv[3]
path = snapshot_download(repo_id=repo_id, revision=rev, cache_dir=cache_dir)
print(path)
PYDL
    return 0
  fi

  if command -v hf >/dev/null 2>&1; then
    HF_HUB_CACHE="$target_hub" hf download "$WEIGHTS_REPO" --revision "$WEIGHTS_REV" >/dev/null
    find_weights_dir
    return 0
  fi

  # Pure curl fallback (zero Python dependency)
  if command -v curl >/dev/null 2>&1; then
    local snap="${target_hub}/${REPO_DIR_NAME}/snapshots/${WEIGHTS_REV}"
    local refs="${target_hub}/${REPO_DIR_NAME}/refs"
    mkdir -p "$snap" "$refs"
    local auth_args=()
    local token="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
    if [[ -n "$token" ]]; then
      auth_args=(-H "Authorization: Bearer ${token}")
    fi
    local f
    for f in config.json tokenizer.json vision-bfp8.ttq ple-table.bin model-bfp4e-bfp8d-mtp.ttq; do
      if [[ ! -f "${snap}/${f}" ]]; then
        echo "run.sh: fetching ${f} ..." >&2
        curl -fL --retry 3 --continue-at - ${auth_args[@]+"${auth_args[@]}"} \
          "https://huggingface.co/${WEIGHTS_REPO}/resolve/${WEIGHTS_REV}/${f}" \
          -o "${snap}/${f}.part"
        mv "${snap}/${f}.part" "${snap}/${f}"
      fi
    done
    printf '%s\n' "$WEIGHTS_REV" > "${refs}/main"
    echo "$snap"
    return 0
  fi

  echo "run.sh: error: cannot download weights (no huggingface_hub, hf, or curl found)" >&2
  echo "hint:  run \`tt-model pull apbernalTT/qwen3.8-flash-next-qb2-regen --with-weights\` first" >&2
  return 1
}

WDIR="$(find_weights_dir || true)"

DEFAULT_ARGS=()
(( HAS_USERS == 0 )) && DEFAULT_ARGS+=(--users 4)
(( HAS_CONTEXT == 0 )) && DEFAULT_ARGS+=(--context 262144)
(( HAS_MTP == 0 )) && DEFAULT_ARGS+=(--mtp 3)

# Dry-run support for `tt-model serve --print`
if [[ "${TT_MODEL_PRINT:-0}" == "1" ]]; then
  PRINT_WDIR="${WDIR:-${DEFAULT_HUB_DIR}/${REPO_DIR_NAME}/snapshots/${WEIGHTS_REV}}"
  PRINT_VIS=()
  (( HAS_VISION == 0 )) && PRINT_VIS=(--vision)
  echo "TT_QWEN_WEIGHTS_REPO=${WEIGHTS_REPO} TT_MODEL_WEIGHTS_REVISION=${WEIGHTS_REV}"
  CMD=(
    "$HERE/runtime/ld-linux-x86-64.so.2" --library-path "$HERE/runtime"
    "$HERE/bin/tt-lab" serve
    --device
    --model-dir "${PRINT_WDIR}"
    --host "${HOST}"
    --port "${PORT}"
    --served-model-name "${MODEL_NAME}"
    ${DEFAULT_ARGS[@]+"${DEFAULT_ARGS[@]}"}
    ${PRINT_VIS[@]+"${PRINT_VIS[@]}"}
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  )
  printf '%q ' "${CMD[@]}"
  echo
  exit 0
fi

if [[ -z "$WDIR" ]]; then
  WDIR="$(download_weights "$DEFAULT_HUB_DIR")"
fi

if [[ -z "$WDIR" ]] || ! has_weights "$WDIR"; then
  echo "run.sh: error: weights not found (looked in '${WDIR}')" >&2
  echo "hint:   tt-model pull apbernalTT/qwen3.8-flash-next-qb2-regen --with-weights" >&2
  exit 1
fi

VIS_ARGS=()
if (( HAS_VISION == 0 )) && [[ -f "${WDIR}/vision-bfp8.ttq" ]]; then
  VIS_ARGS=(--vision)
fi

# Direct native exec: PID in .serve.pid IS tt-lab itself, and /proc/$PID/cmdline contains
# $HERE and --port $PORT (for `tt-model ps` and `tt-model stop`).
echo "run.sh: weights=${WDIR}" >&2
echo "run.sh: serving on http://${HOST}:${PORT} model=${MODEL_NAME} (args: ${DEFAULT_ARGS[*]:-} ${VIS_ARGS[*]:-} ${EXTRA_ARGS[*]:-})" >&2
exec "$HERE/runtime/ld-linux-x86-64.so.2" --library-path "$HERE/runtime" \
  "$HERE/bin/tt-lab" serve \
  --device \
  --model-dir "${WDIR}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --served-model-name "${MODEL_NAME}" \
  ${DEFAULT_ARGS[@]+"${DEFAULT_ARGS[@]}"} \
  ${VIS_ARGS[@]+"${VIS_ARGS[@]}"} \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
