#!/usr/bin/env bash

# Source this file from WSL before running the integrated SAGE + HAP pipeline.
_hap_workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export HAP_WORKSPACE_ROOT="${HAP_WORKSPACE_ROOT:-${_hap_workspace_root}}"
export HAP_PROJECT_ROOT="${HAP_PROJECT_ROOT:-${HAP_WORKSPACE_ROOT}/hap}"
export SAGE_PROJECT_ROOT="${SAGE_PROJECT_ROOT:-${HAP_WORKSPACE_ROOT}/sage}"
export HAP_PHYSICS_SHARED_ROOT="${HAP_PHYSICS_SHARED_ROOT:-$(dirname "${HAP_WORKSPACE_ROOT}")}"

source "${HAP_PROJECT_ROOT}/setup_env.sh"
source "${SAGE_PROJECT_ROOT}/scripts/wsl_model_cache_env.sh"

# SAGE imports flat modules from server/. HAP entry points add their own source
# root, avoiding a collision between SAGE's utils.py and HAP's utils package.
export PYTHONPATH="${SAGE_PROJECT_ROOT}/server${PYTHONPATH:+:${PYTHONPATH}}"

echo ""
echo "Integrated HAP workspace ready:"
echo "  HAP_WORKSPACE_ROOT: ${HAP_WORKSPACE_ROOT}"
echo "  HAP_PROJECT_ROOT: ${HAP_PROJECT_ROOT}"
echo "  SAGE_PROJECT_ROOT: ${SAGE_PROJECT_ROOT}"
echo "  HAP_PHYSICS_BACKEND: ${HAP_PHYSICS_BACKEND}"
