#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BIN="${CONDA_EXE:-${HOME}/miniforge3/bin/conda}"

source "$("${CONDA_BIN}" info --base)/etc/profile.d/conda.sh"
if [ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV_NAME:-simgen}" ]; then
    conda activate "${CONDA_ENV_NAME:-simgen}"
fi
source "${REPO_ROOT}/scripts/wsl_proxy_env.sh" on >/dev/null
source "${REPO_ROOT}/scripts/wsl_model_cache_env.sh"

if ! python -c 'import objathor' >/dev/null 2>&1; then
    python -m pip install objathor
fi

echo "Objathor root: ${OBJATHOR_ASSETS_BASE_DIR}"
echo "Holodeck data version: ${ASSETS_VERSION}"

# Objathor's downloader uses os.rename rather than a cross-filesystem move.
# Keep its temporary extraction directory on F: as well, and pass --path
# explicitly because the downloader does not read OBJATHOR_ASSETS_BASE_DIR.
export TMPDIR="${OBJATHOR_ASSETS_BASE_DIR}/.tmp"
mkdir -p "${TMPDIR}"
python -m objathor.dataset.download_holodeck_base_data \
    --version "${ASSETS_VERSION}" \
    --path "${OBJATHOR_ASSETS_BASE_DIR}"

DOOR_DATABASE="${OBJATHOR_ASSETS_BASE_DIR}/holodeck/${ASSETS_VERSION}/doors/door-database.json"
if [ ! -f "${DOOR_DATABASE}" ]; then
    echo "[ERROR] Download completed but door database is missing: ${DOOR_DATABASE}" >&2
    exit 1
fi
DOOR_IMAGE="${OBJATHOR_ASSETS_BASE_DIR}/holodeck/${ASSETS_VERSION}/doors/images/Door_1.png"
if [ ! -f "${DOOR_IMAGE}" ]; then
    echo "[ERROR] Download completed but a required door image is missing: ${DOOR_IMAGE}" >&2
    exit 1
fi
echo "Objathor Holodeck base data is ready: ${DOOR_DATABASE}"
