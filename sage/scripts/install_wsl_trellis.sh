#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BIN="${CONDA_EXE:-${HOME}/miniforge3/bin/conda}"

source "${REPO_ROOT}/scripts/wsl_proxy_env.sh" on >/dev/null
source "${REPO_ROOT}/scripts/wsl_model_cache_env.sh"
source "$("${CONDA_BIN}" info --base)/etc/profile.d/conda.sh"
export PIP_RETRIES="${PIP_RETRIES:-20}"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"

if ! conda env list | awk '{print $1}' | grep -qx trellis; then
    conda create -n trellis python=3.10 pip -y
fi
if [ "${CONDA_DEFAULT_ENV:-}" != "trellis" ]; then
    conda activate trellis
fi
set -u

export CUDA_HOME="${CUDA_HOME:-${HOME}/.local/cuda-12.4}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export MAX_JOBS="${MAX_JOBS:-8}"
export FORCE_CUDA=1
export CC="${SAGE_CC:-${CUDA_HOME}/bin/x86_64-conda-linux-gnu-cc}"
export CXX="${SAGE_CXX:-${CUDA_HOME}/bin/x86_64-conda-linux-gnu-c++}"
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS C_INCLUDE_PATH CPLUS_INCLUDE_PATH

if [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
    echo "[ERROR] CUDA 12.4 toolkit not found at ${CUDA_HOME}." >&2
    exit 1
fi

if [ ! -d "${TRELLIS_DIR}/.git" ]; then
    git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git "${TRELLIS_DIR}"
fi
git -C "${TRELLIS_DIR}" submodule update --init --recursive

python -m pip install --upgrade pip wheel ninja setuptools==80.9.0
python -m pip install \
    torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
    --index-url https://download.pytorch.org/whl/cu124

PYTHON_SITE_PACKAGES="$(python -c 'import site; print(site.getsitepackages()[0])')"
NVIDIA_INCLUDE_PATHS=()
for include_dir in "${PYTHON_SITE_PACKAGES}"/nvidia/*/include; do
    if [ -d "${include_dir}" ]; then
        NVIDIA_INCLUDE_PATHS+=("${include_dir}")
    fi
done
if [ "${#NVIDIA_INCLUDE_PATHS[@]}" -gt 0 ]; then
    NVIDIA_CPATH="$(IFS=:; echo "${NVIDIA_INCLUDE_PATHS[*]}")"
    export CPATH="${CUDA_HOME}/include:${NVIDIA_CPATH}"
else
    export CPATH="${CUDA_HOME}/include"
fi

python -m pip install \
    numpy==1.26.4 pillow imageio imageio-ffmpeg tqdm easydict \
    opencv-python-headless==4.10.0.84 \
    scipy rembg onnxruntime trimesh open3d xatlas pyvista pymeshfix igraph \
    transformers==4.53.2 flask werkzeug psutil flask-cors requests
python -m pip install \
    "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"

# These versions match the SAGE service supplied by the project authors.
python -m pip install xformers==0.0.27.post2
python -m pip install spconv-cu120
python -m pip install kaolin \
    -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html
# Newer plyfile releases force NumPy 2.x; SAGE and its mesh utilities were
# validated with the 1.26 ABI.
python -m pip install numpy==1.26.4 plyfile==1.1.2

EXT_ROOT="${SAGE_MODEL_ROOT}/sources/trellis-extensions"
mkdir -p "${EXT_ROOT}"

install_git_extension() {
    local name="$1" url="$2" subdir="${3:-.}"
    local src="${EXT_ROOT}/${name}"
    if [ ! -d "${src}/.git" ]; then
        git clone --recurse-submodules "${url}" "${src}"
    fi
    git -C "${src}" submodule update --init --recursive
    python -m pip install --no-build-isolation "${src}/${subdir}"
}

install_git_extension diffoctreerast https://github.com/JeffreyXiang/diffoctreerast.git
install_git_extension mip-splatting https://github.com/autonomousvision/mip-splatting.git submodules/diff-gaussian-rasterization
install_git_extension nvdiffrast https://github.com/NVlabs/nvdiffrast.git

python -m pip check
python - "${TRELLIS_DIR}" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import numpy, torch, xformers, spconv, kaolin, nvdiffrast, diffoctreerast
from trellis.pipelines import TrellisTextTo3DPipeline
print("TRELLIS imports: OK")
print("NumPy:", numpy.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch/CUDA:", torch.__version__, torch.version.cuda)
PY

echo
echo "TRELLIS environment is ready."
echo "Start it with: bash scripts/start_wsl_trellis.sh"
