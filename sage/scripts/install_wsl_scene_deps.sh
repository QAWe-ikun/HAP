#!/usr/bin/env bash
set -euo pipefail

if [ "$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')" != "3.10" ]; then
    echo "[ERROR] Activate the simgen Python 3.10 environment first." >&2
    exit 1
fi

# PyTorch Lightning 1.9 imports pkg_resources during startup. setuptools 81+
# removed that compatibility module, so keep the final pre-removal release.
python -m pip install --upgrade pip wheel ninja
python -m pip install setuptools==80.9.0

# Match the CUDA/PyTorch versions exported by the upstream SAGE environment.
python -m pip install \
    torch==2.5.1 \
    torchvision==0.20.1 \
    torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu124

python -m pip install \
    numpy==1.26.4 \
    scipy==1.15.3 \
    opencv-python-headless==4.10.0.84 \
    trimesh==4.8.1 \
    shapely==2.1.1 \
    rtree==1.4.1 \
    open3d==0.19.0 \
    open-clip-torch==2.32.0 \
    sentence-transformers==4.1.0 \
    transformers==4.41.2 \
    huggingface-hub==0.23.4 \
    compress-json==1.1.1 \
    compress-pickle==2.1.0 \
    editdistance==0.8.1 \
    plyfile==1.1.2 \
    xatlas==0.0.11 \
    manifold3d==3.1.1 \
    pygltflib==1.16.5

# MatFuse inference dependencies. Keep the project's PyTorch 2.5/CUDA 12.4
# installation instead of applying matfuse-sd's legacy torch 1.13/cu117 pins.
python -m pip install \
    einops==0.8.1 \
    omegaconf==2.3.0 \
    extcolors==1.0.0 \
    Pylette==2.0.1 \
    pytorch-lightning==1.9.5 \
    torchmetrics==0.11.4 \
    torch-fidelity==0.3.0 \
    webdataset==0.2.111 \
    wandb==0.17.0 \
    kornia==0.7.2

python -m pip install --no-deps \
    "git+https://github.com/openai/CLIP.git@main"

TAMING_DIR="${TAMING_TRANSFORMERS_DIR:-/mnt/f/models/SAGE/sources/taming-transformers}"
if [ ! -d "${TAMING_DIR}/.git" ]; then
    mkdir -p "$(dirname "${TAMING_DIR}")"
    git clone https://github.com/CompVis/taming-transformers.git "${TAMING_DIR}"
fi
git -C "${TAMING_DIR}" checkout 3ba01b241669f5ade541ce990f7650a3b8f65318

echo
echo "Wheel-based scene dependencies installed."
echo "Run: python scripts/check_wsl_dependencies.py"
echo "Then install compiled-3d dependencies with scripts/install_wsl_compiled_3d.sh."
