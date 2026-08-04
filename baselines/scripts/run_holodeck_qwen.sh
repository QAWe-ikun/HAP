#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
baseline_root="$(cd -- "${script_dir}/.." && pwd)"

# shellcheck source=activate_storage.sh
source "${script_dir}/activate_storage.sh" >/dev/null

if [[ -n "${HOLODECK_ENV_FILE:-}" ]]; then
    if [[ ! -f "${HOLODECK_ENV_FILE}" ]]; then
        echo "HOLODECK_ENV_FILE does not exist: ${HOLODECK_ENV_FILE}" >&2
        exit 2
    fi
    set -a
    # Strip Windows CRLF while loading the explicitly supplied trusted file.
    # shellcheck disable=SC1090
    source <(sed 's/\r$//' "${HOLODECK_ENV_FILE}")
    set +a
fi

if [[ -z "${HOLODECK_QWEN_BASE_URL:-}" && -n "${API_URL_QWEN:-}" ]]; then
    export HOLODECK_QWEN_BASE_URL="${API_URL_QWEN}"
fi

conda_exe="${CONDA_EXE:-}"
if [[ -z "${conda_exe}" ]]; then
    conda_exe="$(command -v conda || true)"
fi
if [[ -z "${conda_exe}" && -x /home/llm/miniforge3/bin/conda ]]; then
    conda_exe=/home/llm/miniforge3/bin/conda
fi
if [[ -z "${conda_exe}" ]]; then
    echo 'Conda executable was not found.' >&2
    exit 2
fi

if [[ -z "${DASHSCOPE_API_KEY:-}" ]]; then
    echo 'DASHSCOPE_API_KEY is not set.' >&2
    exit 2
fi
if [[ -z "${HOLODECK_QWEN_BASE_URL:-}" ]]; then
    echo 'HOLODECK_QWEN_BASE_URL is not set.' >&2
    echo 'Use the compatible-mode/v1 endpoint for your Model Studio workspace.' >&2
    exit 2
fi

export OBJATHOR_ASSETS_BASE_DIR="${HAP_BASELINE_DATA_ROOT}/holodeck/objathor"
export HF_HOME="${HF_HOME:-/mnt/f/models/HAP/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TORCH_HOME="${TORCH_HOME:-/mnt/f/models/HAP/torch}"
export HOLODECK_QWEN_MODEL="${HOLODECK_QWEN_MODEL:-qwen3.7-max}"
export HOLODECK_QWEN_ENABLE_THINKING="${HOLODECK_QWEN_ENABLE_THINKING:-false}"
export HOLODECK_QWEN_TEMPERATURE="${HOLODECK_QWEN_TEMPERATURE:-0.7}"
export HOLODECK_QWEN_TOP_P="${HOLODECK_QWEN_TOP_P:-1.0}"
export HOLODECK_OBJECT_SELECTION_MULTIPROCESSING="${HOLODECK_OBJECT_SELECTION_MULTIPROCESSING:-false}"
export HOLODECK_SMALL_OBJECT_MULTIPROCESSING="${HOLODECK_SMALL_OBJECT_MULTIPROCESSING:-false}"
export PYTHONUNBUFFERED=1

safe_model="${HOLODECK_QWEN_MODEL//[^a-zA-Z0-9._-]/_}"
output_dir="${HAP_BASELINE_OUTPUT_ROOT}/holodeck-${safe_model}"
mkdir -p "${output_dir}"
marker="$(mktemp "${output_dir}/.run-start.XXXXXX")"
trap 'rm -f -- "${marker}"' EXIT

cd "${baseline_root}/upstreams/holodeck"
"${conda_exe}" run --no-capture-output -n holodeck \
    python "${baseline_root}/adapters/run_holodeck_qwen.py" \
    --query "a small living room with a sofa, a coffee table, and a floor lamp" \
    --save_dir "${output_dir}" \
    --generate_image True \
    --generate_video False \
    --use_milp False \
    --single_room True

"${conda_exe}" run --no-capture-output -n holodeck \
    python "${baseline_root}/scripts/verify_holodeck_qwen_run.py" \
    --output-dir "${output_dir}" \
    --marker "${marker}" \
    --model "${HOLODECK_QWEN_MODEL}" \
    --base-url "${HOLODECK_QWEN_BASE_URL}" \
    --enable-thinking "${HOLODECK_QWEN_ENABLE_THINKING}" \
    --temperature "${HOLODECK_QWEN_TEMPERATURE}" \
    --top-p "${HOLODECK_QWEN_TOP_P}"
