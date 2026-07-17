#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_SCRIPT="${REPO_ROOT}/scripts/wsl_proxy_env.sh"
BASHRC="${HOME}/.bashrc"
START_MARKER='# >>> SAGE Windows proxy >>>'
END_MARKER='# <<< SAGE Windows proxy <<<'

if ! grep -qi microsoft /proc/version 2>/dev/null; then
    echo 'This installer must be run inside WSL.' >&2
    exit 1
fi

remove_existing_block() {
    local temp
    temp="$(mktemp)"
    awk -v start="${START_MARKER}" -v end="${END_MARKER}" '
        $0 == start { skipping = 1; next }
        $0 == end { skipping = 0; next }
        !skipping { print }
    ' "${BASHRC}" >"${temp}"
    mv "${temp}" "${BASHRC}"
}

touch "${BASHRC}"
remove_existing_block

if [ "${1:-install}" = 'remove' ]; then
    echo "Removed the SAGE proxy block from ${BASHRC}."
    echo 'Open a new shell, or run: source scripts/wsl_proxy_env.sh off'
    exit 0
fi

{
    printf '\n%s\n' "${START_MARKER}"
    printf '[ -f %q ] && . %q on >/dev/null\n' "${ENV_SCRIPT}" "${ENV_SCRIPT}"
    printf '%s\n' "${END_MARKER}"
} >>"${BASHRC}"

# Activate it for validation in this process. The caller can source it immediately.
# shellcheck source=wsl_proxy_env.sh
. "${ENV_SCRIPT}" on
. "${ENV_SCRIPT}" test

cat <<EOF

Proxy startup configuration installed in ${BASHRC}.
Activate it in the current terminal with:

  source ${ENV_SCRIPT} on

Useful commands:
  source ${ENV_SCRIPT} status
  source ${ENV_SCRIPT} off
  source ${ENV_SCRIPT} test

The environment variables are inherited by pip, Conda, Git, curl and wget.
For apt, preserve them with: sudo -E apt update
EOF
