#!/usr/bin/env bash

# Environment used by HAP training, inference, and asset retrieval.
HAP_SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HAP_MODEL_ROOT="${HAP_MODEL_ROOT:-/mnt/f/models/HAP}"
export HAP_CHECKPOINT_ROOT="${HAP_CHECKPOINT_ROOT:-${HAP_MODEL_ROOT}/checkpoints}"

export PTH_3DFUTURE_ASSETS="${PTH_3DFUTURE_ASSETS:-/mnt/d/3D-Dataset/3D-FUTURE-model}"
export PTH_ASSETS_METADATA="${PTH_ASSETS_METADATA:-${HAP_SOURCE_ROOT}/metadata/model_info_3dfuture_assets.json}"
export PTH_ASSETS_METADATA_SCALED="${PTH_ASSETS_METADATA_SCALED:-${HAP_SOURCE_ROOT}/metadata/model_info_3dfuture_assets_scaled.json}"
export PTH_ASSETS_EMBED="${PTH_ASSETS_EMBED:-${HAP_SOURCE_ROOT}/metadata/model_info_3dfuture_assets_embeds.pickle}"
export HAP_SIGLIP_MODEL="${HAP_SIGLIP_MODEL:-${HAP_MODEL_ROOT}/ckpt/google/siglip-so400m-patch14-384}"
export HAP_DINOV2_MODEL="${HAP_DINOV2_MODEL:-${HAP_MODEL_ROOT}/ckpt/facebook/dinov2-base}"
export HAP_LEGACY_SCENEREVIS_MODEL="${HAP_LEGACY_SCENEREVIS_MODEL:-${HAP_MODEL_ROOT}/ckpt/SceneReVis-7B}"

# Keep legacy variable names for existing training scripts, but normalize stale
# Conda values to the canonical HAP model paths.
export SCENEREVIS_SIGLIP_MODEL="${HAP_SIGLIP_MODEL}"
export SCENEREVIS_DINOV2_MODEL="${HAP_DINOV2_MODEL}"
export SCENEREVIS_MODEL="${HAP_LEGACY_SCENEREVIS_MODEL}"

echo "HAP environment variables set:"
echo "  HAP_MODEL_ROOT: ${HAP_MODEL_ROOT}"
echo "  HAP_CHECKPOINT_ROOT: ${HAP_CHECKPOINT_ROOT}"
echo "  HAP_SIGLIP_MODEL: ${HAP_SIGLIP_MODEL}"
echo "  HAP_DINOV2_MODEL: ${HAP_DINOV2_MODEL}"
echo "  PTH_3DFUTURE_ASSETS: ${PTH_3DFUTURE_ASSETS}"
echo "  PTH_ASSETS_METADATA: ${PTH_ASSETS_METADATA}"
echo "  PTH_ASSETS_METADATA_SCALED: ${PTH_ASSETS_METADATA_SCALED}"
echo "  PTH_ASSETS_EMBED: ${PTH_ASSETS_EMBED}"
echo "  SCENEREVIS_SIGLIP_MODEL: ${SCENEREVIS_SIGLIP_MODEL}"
echo "  SCENEREVIS_DINOV2_MODEL: ${SCENEREVIS_DINOV2_MODEL}"
echo "  SCENEREVIS_MODEL: ${SCENEREVIS_MODEL}"

_hap_check_path() {
    local label="$1"
    local path="$2"
    if [ -e "${path}" ]; then
        echo "  [ok] ${label}"
    else
        echo "  [missing] ${label}: ${path}"
    fi
}

echo ""
echo "Verifying local assets:"
_hap_check_path "3D-FUTURE assets" "${PTH_3DFUTURE_ASSETS}"
_hap_check_path "asset metadata" "${PTH_ASSETS_METADATA}"
_hap_check_path "scaled asset metadata" "${PTH_ASSETS_METADATA_SCALED}"
_hap_check_path "asset embeddings" "${PTH_ASSETS_EMBED}"
_hap_check_path "SigLIP model" "${SCENEREVIS_SIGLIP_MODEL}"
_hap_check_path "DINOv2 model" "${SCENEREVIS_DINOV2_MODEL}"
_hap_check_path "legacy SceneReVis model (optional)" "${SCENEREVIS_MODEL}"
unset -f _hap_check_path
