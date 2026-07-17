#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${REPO_ROOT}/.env"

DASHSCOPE_API_KEY="${DASHSCOPE_API_KEY:-${QWEN_API_KEY:-}}"
if [ -z "${DASHSCOPE_API_KEY}" ]; then
    echo "[ERROR] DASHSCOPE_API_KEY or QWEN_API_KEY is not set in this WSL shell." >&2
    exit 1
fi

API_URL_QWEN="${API_URL_QWEN:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
QWEN_VLM_MODEL="${QWEN_VLM_MODEL:-qwen3-vl-plus}"
QWEN_MAX_TOKENS="${QWEN_MAX_TOKENS:-32768}"
LLM_API_KEY="${LLM_API_KEY:-${DASHSCOPE_API_KEY}}"
LLM_BASE_URL="${LLM_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
LLM_MODEL="${LLM_MODEL:-qwen3.7-max}"
TRELLIS_SERVER_URL="${TRELLIS_SERVER_URL:-http://127.0.0.1:8080}"
TRELLIS_TEXTURE_SIZE="${TRELLIS_TEXTURE_SIZE:-512}"
OBJATHOR_ASSETS_BASE_DIR="${OBJATHOR_ASSETS_BASE_DIR:-/mnt/f/models/SAGE/objathor-assets}"
ASSETS_VERSION="${ASSETS_VERSION:-2023_09_23}"
ISAAC_SIM_ON_WINDOWS="${ISAAC_SIM_ON_WINDOWS:-1}"
ISAAC_MCP_HOST="${ISAAC_MCP_HOST:-$(ip route show default | awk 'NR == 1 { print $3 }')}"
ISAAC_MCP_PORT="${ISAAC_MCP_PORT:-18080}"

umask 077
TEMP_FILE="$(mktemp "${ENV_FILE}.tmp.XXXXXX")"
trap 'rm -f "${TEMP_FILE}"' EXIT

VARIABLES=(
    DASHSCOPE_API_KEY
    API_URL_QWEN
    QWEN_VLM_MODEL
    QWEN_MAX_TOKENS
    LLM_API_KEY
    LLM_BASE_URL
    LLM_MODEL
    TRELLIS_SERVER_URL
    TRELLIS_TEXTURE_SIZE
    OBJATHOR_ASSETS_BASE_DIR
    ASSETS_VERSION
    ISAAC_SIM_ON_WINDOWS
    ISAAC_MCP_HOST
    ISAAC_MCP_PORT
)

{
    echo "# Generated from the current WSL environment by scripts/save_wsl_env.sh"
    for name in "${VARIABLES[@]}"; do
        printf '%s=%q\n' "${name}" "${!name}"
    done
} > "${TEMP_FILE}"

mv "${TEMP_FILE}" "${ENV_FILE}"
trap - EXIT
chmod 600 "${ENV_FILE}" 2>/dev/null || true
echo "Saved SAGE environment to ${ENV_FILE}"
