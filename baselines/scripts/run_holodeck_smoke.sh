#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
baseline_root="$(cd -- "${script_dir}/.." && pwd)"

# shellcheck source=activate_storage.sh
source "${script_dir}/activate_storage.sh" >/dev/null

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

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo 'OPENAI_API_KEY is not set. Export it in this WSL shell and retry.' >&2
    exit 2
fi

export OBJATHOR_ASSETS_BASE_DIR="${HAP_BASELINE_DATA_ROOT}/holodeck/objathor"
export HF_HOME="${HF_HOME:-/mnt/f/models/HAP/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TORCH_HOME="${TORCH_HOME:-/mnt/f/models/HAP/torch}"

output_dir="${HAP_BASELINE_OUTPUT_ROOT}/holodeck"
mkdir -p "${output_dir}"

cd "${baseline_root}/upstreams/holodeck"
exec "${conda_exe}" run --no-capture-output -n holodeck \
    python -m ai2holodeck.main \
    --query "a small living room with a sofa, a coffee table, and a floor lamp" \
    --save_dir "${output_dir}" \
    --generate_image True \
    --generate_video False \
    --use_milp False \
    --single_room True
