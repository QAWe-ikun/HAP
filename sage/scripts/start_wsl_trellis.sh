#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BIN="${CONDA_EXE:-${HOME}/miniforge3/bin/conda}"

source "${REPO_ROOT}/scripts/wsl_proxy_env.sh" on >/dev/null
source "${REPO_ROOT}/scripts/wsl_model_cache_env.sh"
source "$("${CONDA_BIN}" info --base)/etc/profile.d/conda.sh"
if [ "${CONDA_DEFAULT_ENV:-}" != "trellis" ]; then
    conda activate trellis
fi
set -u

export CUDA_HOME="${CUDA_HOME:-${HOME}/.local/cuda-12.4}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${TRELLIS_DIR}:${PYTHONPATH:-}"
export ATTN_BACKEND="${ATTN_BACKEND:-xformers}"
export SPCONV_ALGO="${SPCONV_ALGO:-native}"

cd "${TRELLIS_DIR}"
exec python -u "${REPO_ROOT}/server/trellis_api_server.py" \
    --host "${TRELLIS_HOST:-127.0.0.1}" \
    --port "${TRELLIS_PORT:-8080}" \
    --model "${TRELLIS_MODEL}"
