#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
baseline_root="$(cd -- "${script_dir}/.." && pwd)"

if [[ -z "${HAP_BASELINE_MODEL_ROOT:-}" || -z "${HAP_BASELINE_DATA_ROOT:-}" ]]; then
    # shellcheck source=activate_storage.sh
    source "${script_dir}/activate_storage.sh" >/dev/null
fi

has_files() {
    local path="$1"
    [[ -d "${path}" ]] && [[ -n "$(find "${path}" -type f -print -quit 2>/dev/null)" ]]
}

printf '%-14s %-20s %-9s %-9s\n' 'Method' 'Source' 'Models' 'Data'
printf '%-14s %-20s %-9s %-9s\n' '--------------' '--------------------' '---------' '---------'

while IFS=$'\t' read -r method expected_revision; do
    source_path="${baseline_root}/upstreams/${method}"
    source_status='missing'
    if [[ -d "${source_path}/.git" ]]; then
        actual_revision="$(git -c safe.directory="${source_path}" -C "${source_path}" rev-parse HEAD 2>/dev/null || true)"
        if [[ "${actual_revision}" == "${expected_revision}" ]]; then
            source_status='ready'
        else
            source_status='revision-mismatch'
        fi
    fi

    model_status='missing'
    data_status='missing'
    has_files "${HAP_BASELINE_MODEL_ROOT}/${method}" && model_status='present'
    has_files "${HAP_BASELINE_DATA_ROOT}/${method}" && data_status='present'
    printf '%-14s %-20s %-9s %-9s\n' \
        "${method}" "${source_status}" "${model_status}" "${data_status}"
done < <(python3 - "${baseline_root}/UPSTREAM_LOCK.json" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as handle:
    repositories = json.load(handle)["repositories"]

for method in sorted(repositories):
    print(f'{method}\t{repositories[method]["revision"]}')
PY
)

if [[ -f /mnt/f/models/sam3/sam3.pt ]]; then
    echo 'Reusable local SAM3 checkpoint detected at /mnt/f/models/sam3/sam3.pt.'
fi

echo 'Source=ready verifies only the pinned checkout; it does not imply that dependencies, weights, datasets, API access, or native evaluation are ready.'

