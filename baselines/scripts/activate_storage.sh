#!/usr/bin/env bash

# Source this file from WSL so the environment changes persist:
#   source baselines/scripts/activate_storage.sh

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "ERROR: source this script instead of executing it:" >&2
    echo "  source baselines/scripts/activate_storage.sh" >&2
    exit 2
fi

_hap_baseline_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_hap_baseline_root="$(cd -- "${_hap_baseline_script_dir}/.." && pwd)"
_hap_storage_config="${_hap_baseline_root}/storage.paths.json"

if [[ ! -f "${_hap_storage_config}" ]]; then
    echo "ERROR: storage config not found: ${_hap_storage_config}" >&2
    return 1
fi

_hap_storage_values="$({ python3 - "${_hap_storage_config}" <<'PY'
import json
import re
import sys

config_path = sys.argv[1]
with open(config_path, "r", encoding="utf-8") as handle:
    storage = json.load(handle)


def to_wsl_path(value: str) -> str:
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", value)
    if not match:
        return value
    drive = match.group(1).lower()
    remainder = match.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{remainder}"


for key in ("model_root", "dataset_root", "output_root", "hf_home", "torch_home"):
    print(to_wsl_path(str(storage[key])))
PY
} 2>&1)" || {
    echo "ERROR: failed to parse ${_hap_storage_config}" >&2
    echo "${_hap_storage_values}" >&2
    return 1
}

mapfile -t _hap_paths <<<"${_hap_storage_values}"
if [[ "${#_hap_paths[@]}" -ne 5 ]]; then
    echo "ERROR: expected five paths in ${_hap_storage_config}" >&2
    return 1
fi

export HAP_BASELINE_MODEL_ROOT="${_hap_paths[0]}"
export HAP_BASELINE_DATA_ROOT="${_hap_paths[1]}"
export HAP_BASELINE_OUTPUT_ROOT="${_hap_paths[2]}"
export HF_HOME="${_hap_paths[3]}"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"
export TORCH_HOME="${_hap_paths[4]}"

printf 'HAP_BASELINE_MODEL_ROOT=%s\n' "${HAP_BASELINE_MODEL_ROOT}"
printf 'HAP_BASELINE_DATA_ROOT=%s\n' "${HAP_BASELINE_DATA_ROOT}"
printf 'HAP_BASELINE_OUTPUT_ROOT=%s\n' "${HAP_BASELINE_OUTPUT_ROOT}"
printf 'HF_HOME=%s\n' "${HF_HOME}"
printf 'TORCH_HOME=%s\n' "${TORCH_HOME}"

unset _hap_baseline_script_dir _hap_baseline_root _hap_storage_config
unset _hap_storage_values _hap_paths

