#!/usr/bin/env bash
set -u

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
failures=0

check_command() {
    if command -v "$1" >/dev/null 2>&1; then
        printf '[OK]   %-14s %s\n' "$1" "$(command -v "$1")"
    else
        printf '[MISS] %-14s required\n' "$1"
        failures=$((failures + 1))
    fi
}

printf 'SAGE WSL preflight\nRepository: %s\n\n' "${REPO_ROOT}"

if grep -qi microsoft /proc/version; then
    echo '[OK]   WSL2 detected'
else
    echo '[WARN] This does not appear to be WSL'
fi

check_command nvidia-smi
check_command conda
check_command python

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -L || true
fi

python_version="$(python -c 'import sys; print(".".join(map(str, sys.version_info[:2])))' 2>/dev/null || true)"
if [ "${python_version}" = '3.10' ]; then
    echo '[OK]   Python 3.10'
else
    printf '[MISS] Python 3.10 required (active: %s)\n' "${python_version:-none}"
    failures=$((failures + 1))
fi

ISAACSIM_PATH="${ISAACSIM_PATH:-${HOME}/isaacsim}"
if [ "${ISAAC_SIM_ON_WINDOWS:-0}" = '1' ]; then
    echo '[OK]   Windows-hosted Isaac Sim mode'
    if [ -z "${ISAAC_MCP_HOST:-}" ]; then
        echo '[MISS] ISAAC_MCP_HOST must be the Windows host IP'
        failures=$((failures + 1))
    else
        printf '[OK]   Isaac MCP target: %s:%s\n' "${ISAAC_MCP_HOST}" "${ISAAC_MCP_PORT:-18080}"
    fi
elif [ -x "${ISAACSIM_PATH}/kit/kit" ]; then
    printf '[OK]   Isaac Sim: %s\n' "${ISAACSIM_PATH}"
else
    printf '[MISS] Isaac Sim 4.2.0: %s (override with ISAACSIM_PATH)\n' "${ISAACSIM_PATH}"
    failures=$((failures + 1))
fi

if [ -e "${REPO_ROOT}/server/isaacsim/isaac.sim.mcp_extension" ]; then
    echo '[OK]   Isaac Sim MCP extension source'
else
    echo '[MISS] Isaac Sim MCP extension source'
    failures=$((failures + 1))
fi

python - "${REPO_ROOT}/client/key.json" <<'PY' || failures=$((failures + 1))
import json, os, sys
path = sys.argv[1]
try:
    config = json.load(open(path, encoding='utf-8'))
except Exception as exc:
    print(f'[MISS] Invalid {path}: {exc}')
    raise SystemExit(1)
values = {
    'API_TOKEN': os.getenv('QWEN_API_KEY') or os.getenv('DASHSCOPE_API_KEY') or config.get('API_TOKEN'),
    'API_URL_QWEN': os.getenv('API_URL_QWEN') or config.get('API_URL_QWEN'),
    'MODEL_NAME': os.getenv('QWEN_VLM_MODEL') or config.get('MODEL_NAME'),
    'LLM_API_TOKEN': os.getenv('LLM_API_KEY') or os.getenv('DASHSCOPE_API_KEY') or config.get('LLM_API_TOKEN') or config.get('API_TOKEN'),
    'LLM_BASE_URL': os.getenv('LLM_BASE_URL') or config.get('LLM_BASE_URL'),
    'LLM_MODEL': os.getenv('LLM_MODEL') or config.get('LLM_MODEL'),
}
missing = sorted(k for k, value in values.items() if not value)
if missing:
    print('[MISS] model configuration: ' + ', '.join(missing))
    raise SystemExit(1)
print('[OK]   hosted model configuration')
PY

printf '\nPreflight completed with %d blocking issue(s).\n' "${failures}"
exit "${failures}"
