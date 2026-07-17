#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT_NAME="sage-trellis.service"

if systemctl --user is-active --quiet "${UNIT_NAME}"; then
    echo "TRELLIS is already running."
    echo "Logs: journalctl --user -u ${UNIT_NAME} -f"
    exit 0
fi

systemctl --user reset-failed "${UNIT_NAME}" 2>/dev/null || true
systemd-run --user \
    --unit="${UNIT_NAME%.service}" \
    --collect \
    --property=Restart=no \
    bash "${REPO_ROOT}/scripts/start_wsl_trellis.sh"

echo "TRELLIS is starting under WSL systemd."
echo "Logs: journalctl --user -u ${UNIT_NAME} -f"
