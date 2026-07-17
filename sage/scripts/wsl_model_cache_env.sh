#!/usr/bin/env bash
# Keep heavyweight model files off the WSL virtual disk.

export SAGE_MODEL_ROOT="${SAGE_MODEL_ROOT:-/mnt/f/models/SAGE}"
export HF_HOME="${HF_HOME:-${SAGE_MODEL_ROOT}/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HUB_CACHE}}"
export SENTENCE_TRANSFORMERS_HOME="${SENTENCE_TRANSFORMERS_HOME:-${SAGE_MODEL_ROOT}/sentence-transformers}"
export TORCH_HOME="${TORCH_HOME:-${SAGE_MODEL_ROOT}/torch}"
export TAMING_TRANSFORMERS_DIR="${TAMING_TRANSFORMERS_DIR:-${SAGE_MODEL_ROOT}/sources/taming-transformers}"
export MATFUSE_CKPT_PATH="${MATFUSE_CKPT_PATH:-${SAGE_MODEL_ROOT}/checkpoints/matfuse-full.ckpt}"
export TRELLIS_DIR="${TRELLIS_DIR:-${SAGE_MODEL_ROOT}/sources/TRELLIS}"
export TRELLIS_MODEL="${TRELLIS_MODEL:-microsoft/TRELLIS-text-xlarge}"
export TRELLIS_SERVER_URL="${TRELLIS_SERVER_URL:-http://127.0.0.1:8080}"
export TRELLIS_TEXTURE_SIZE="${TRELLIS_TEXTURE_SIZE:-512}"
export SAGE_OBJECT_GENERATION_WORKERS="${SAGE_OBJECT_GENERATION_WORKERS:-1}"
export OBJATHOR_ASSETS_BASE_DIR="${OBJATHOR_ASSETS_BASE_DIR:-${SAGE_MODEL_ROOT}/objathor-assets}"
export ASSETS_VERSION="${ASSETS_VERSION:-2023_09_23}"

# HAP-Place is the default floor/on-surface placement backend. It settles
# through HAP-Sim inside the same Isaac process used by SAGE MCP.
export SAGE_OBJECT_PLACEMENT_BACKEND="${SAGE_OBJECT_PLACEMENT_BACKEND:-hap}"
export HAP_PROJECT_ROOT="${HAP_PROJECT_ROOT:-/mnt/e/project/HAP/hap}"
export HAP_MODEL_ROOT="${HAP_MODEL_ROOT:-/mnt/f/models/HAP}"
export HAP_CHECKPOINT_ROOT="${HAP_CHECKPOINT_ROOT:-${HAP_MODEL_ROOT}/checkpoints}"
export HAP_SIGLIP_MODEL="${HAP_SIGLIP_MODEL:-${HAP_MODEL_ROOT}/ckpt/google/siglip-so400m-patch14-384}"
export HAP_DINOV2_MODEL="${HAP_DINOV2_MODEL:-${HAP_MODEL_ROOT}/ckpt/facebook/dinov2-base}"
export SCENEREVIS_SIGLIP_MODEL="${HAP_SIGLIP_MODEL}"
export SCENEREVIS_DINOV2_MODEL="${HAP_DINOV2_MODEL}"
export HAP_PYTHON="${HAP_PYTHON:-${HOME}/miniforge3/envs/scenerevis/bin/python}"
export HAP_CHECKPOINT="${HAP_CHECKPOINT:-${HAP_CHECKPOINT_ROOT}/heatmap_dinov2_twoway_hd256/best_peak.pth}"
export HAP_PHYSICS_BACKEND="${HAP_PHYSICS_BACKEND:-hap_sim}"
export HAP_PHYSICS_SHARED_ROOT="${HAP_PHYSICS_SHARED_ROOT:-/mnt/e/project}"
export HAP_PHYSICS_QUEUE_ROOT="${HAP_PHYSICS_QUEUE_ROOT:-${HAP_PROJECT_ROOT}/outputs/hap_place_queue}"
export HAP_TOOL_TIMEOUT="${HAP_TOOL_TIMEOUT:-1800}"

mkdir -p \
    "${HF_HUB_CACHE}" \
    "${SENTENCE_TRANSFORMERS_HOME}" \
    "${TORCH_HOME}" \
    "$(dirname "${TAMING_TRANSFORMERS_DIR}")" \
    "$(dirname "${MATFUSE_CKPT_PATH}")" \
    "$(dirname "${TRELLIS_DIR}")" \
    "${OBJATHOR_ASSETS_BASE_DIR}" \
    "${HAP_PHYSICS_QUEUE_ROOT}"
