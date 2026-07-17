#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_SCRIPT="${REPO_ROOT}/scripts/wsl_model_cache_env.sh"
MODEL_ROOT="${SAGE_MODEL_ROOT:-/mnt/f/models/SAGE}"
BASHRC="${HOME}/.bashrc"
START_MARKER='# >>> SAGE model cache >>>'
END_MARKER='# <<< SAGE model cache <<<'

if ! grep -qi microsoft /proc/version 2>/dev/null; then
    echo 'This installer must be run inside WSL.' >&2
    exit 1
fi

case "${MODEL_ROOT}" in
    /mnt/?/models/SAGE|/mnt/?/models/SAGE/*) ;;
    *)
        echo "[ERROR] Refusing unexpected model root: ${MODEL_ROOT}" >&2
        exit 1
        ;;
esac

mkdir -p "${MODEL_ROOT}"
MODEL_ROOT="$(realpath "${MODEL_ROOT}")"
printf 'Model root: %s\n' "${MODEL_ROOT}"
df -h "${MODEL_ROOT}"

temp="$(mktemp)"
touch "${BASHRC}"
awk -v start="${START_MARKER}" -v end="${END_MARKER}" '
    $0 == start { skipping = 1; next }
    $0 == end { skipping = 0; next }
    !skipping { print }
' "${BASHRC}" >"${temp}"
mv "${temp}" "${BASHRC}"
{
    printf '\n%s\n' "${START_MARKER}"
    printf '[ -f %q ] && . %q\n' "${ENV_SCRIPT}" "${ENV_SCRIPT}"
    printf '%s\n' "${END_MARKER}"
} >>"${BASHRC}"

echo "Installed model-cache environment in ${BASHRC}."
echo "Run: source ${ENV_SCRIPT}"
