#!/usr/bin/env bash
set -euo pipefail

workspace_root="${HAP_WORKSPACE_ROOT:-/mnt/e/project/HAP}"
data_root="${HAP_HEATMAP_DATA_ROOT:-/mnt/f/scenerevis/output/heatmap_data}"
pretreatment_dir="${workspace_root}/hap/script/pretreatment"
run_log_dir="${workspace_root}/logs"
run_id="$(date +%Y%m%d_%H%M%S)"
run_log="${run_log_dir}/regenerate_heatmap_dataset_${run_id}.log"

mkdir -p "${run_log_dir}"
exec > >(tee -a "${run_log}") 2>&1

echo "HAP heatmap dataset regeneration started at $(date --iso-8601=seconds)"
echo "Output: ${data_root}"
echo "Log: ${run_log}"

if [[ -e "${data_root}" ]]; then
    echo "Refusing to mix with an existing output directory: ${data_root}" >&2
    exit 2
fi

source /home/llm/miniforge3/etc/profile.d/conda.sh
conda activate scenerevis
cd "${pretreatment_dir}"

python generate_data.py \
    --config config.yaml \
    --phase 1 \
    --output-dir "${data_root}"

touch "${data_root}/.phase1_complete"

python generate_data.py \
    --config config.yaml \
    --phase 2 \
    --output-dir "${data_root}" \
    --vlm-splits train,val,test \
    --vlm-batch-size 64

touch "${data_root}/.generation_complete"
echo "HAP heatmap dataset regeneration completed at $(date --iso-8601=seconds)"
