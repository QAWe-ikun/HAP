#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
CONDA_BIN="${CONDA_EXE:-${HOME}/miniforge3/bin/conda}"

# Export persisted hosted-model settings before validating credentials. The
# file is ignored by Git and can be generated with scripts/save_wsl_env.sh.
if [ -f "${REPO_ROOT}/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.env"
    set +a
fi

if [ ! -x "${CONDA_BIN}" ]; then
    CONDA_BIN="$(command -v conda)"
fi
source "$("${CONDA_BIN}" info --base)/etc/profile.d/conda.sh"
TARGET_CONDA_ENV="${CONDA_ENV_NAME:-simgen}"
if [ "${CONDA_DEFAULT_ENV:-}" != "${TARGET_CONDA_ENV}" ]; then
    conda activate "${TARGET_CONDA_ENV}"
fi
set -u

# These files keep downloads behind the Windows proxy and heavyweight models
# on F: (/mnt/f) even when this script is launched from a fresh shell.
source "${REPO_ROOT}/scripts/wsl_proxy_env.sh" on >/dev/null
source "${REPO_ROOT}/scripts/wsl_model_cache_env.sh"

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="${CONDA_PREFIX}/lib:${LIBRARY_PATH:-}"
export CPATH="${CONDA_PREFIX}/include:${CPATH:-}"
export PKG_CONFIG_PATH="${CONDA_PREFIX}/lib/pkgconfig:${PKG_CONFIG_PATH:-}"

if grep -qi microsoft /proc/version; then
    export ISAAC_SIM_ON_WINDOWS="${ISAAC_SIM_ON_WINDOWS:-1}"
    export ISAAC_MCP_HOST="${ISAAC_MCP_HOST:-$(ip route show default | awk 'NR == 1 { print $3 }')}"
    export ISAAC_MCP_PORT="${ISAAC_MCP_PORT:-18080}"
fi

if [ "${ISAAC_SIM_ON_WINDOWS:-0}" = "1" ]; then
    echo "Using Windows-hosted Isaac Sim at ${ISAAC_MCP_HOST}:${ISAAC_MCP_PORT}"
else
    echo "[ERROR] This launcher expects the Windows-hosted Isaac Sim setup." >&2
    exit 1
fi

if [ -z "${QWEN_API_KEY:-${DASHSCOPE_API_KEY:-}}" ]; then
    echo "[ERROR] Export DASHSCOPE_API_KEY in this WSL shell first." >&2
    exit 1
fi

ROOM_DESC="${1:-A small modern bedroom.}"
cd "${REPO_ROOT}/client"
exec python client_generation_room_desc.py \
    --room_desc "${ROOM_DESC}" \
    --server_paths ../server/layout_wo_robot.py
