#!/usr/bin/env bash
set -euo pipefail

if [ "$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')" != "3.10" ]; then
    echo "[ERROR] Activate the simgen Python 3.10 environment first." >&2
    exit 1
fi

python - <<'PY'
import torch
assert torch.__version__.startswith("2.5.1"), torch.__version__
assert torch.cuda.is_available(), "CUDA is not visible to PyTorch inside WSL"
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
PY
export TORCH_CUDA_VERSION="$(python -c 'import torch; print(torch.version.cuda)')"

CUDA_LABEL="${SAGE_CUDA_LABEL:-12.4.1}"
DEFAULT_CUDA_HOME="${HOME}/.local/cuda-${TORCH_CUDA_VERSION}"
export CUDA_HOME="${CUDA_HOME:-${DEFAULT_CUDA_HOME}}"
export MAX_JOBS="${MAX_JOBS:-8}"
export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"

nvcc_version=''
if [ -x "${CUDA_HOME}/bin/nvcc" ]; then
    nvcc_version="$("${CUDA_HOME}/bin/nvcc" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | tail -n 1)"
fi

if [ "${nvcc_version}" != "${TORCH_CUDA_VERSION}" ]; then
    if [ "${CUDA_HOME}" != "${DEFAULT_CUDA_HOME}" ]; then
        echo "[ERROR] CUDA_HOME=${CUDA_HOME} contains CUDA ${nvcc_version:-unknown}," >&2
        echo "        but PyTorch requires CUDA ${TORCH_CUDA_VERSION}." >&2
        echo "Unset CUDA_HOME and retry to install the isolated matching toolkit." >&2
        exit 1
    fi
    if ! command -v conda >/dev/null 2>&1; then
        echo '[ERROR] conda is required to install the matching CUDA build toolkit.' >&2
        exit 1
    fi

    echo "Installing an isolated CUDA ${TORCH_CUDA_VERSION} build toolkit at ${CUDA_HOME} ..."
    conda create -y -p "${CUDA_HOME}" --override-channels \
        -c "nvidia/label/cuda-${CUDA_LABEL}" -c conda-forge \
        "cuda-nvcc=${TORCH_CUDA_VERSION}.*" \
        "cuda-cudart-dev=${TORCH_CUDA_VERSION}.*" \
        "cuda-driver-dev=${TORCH_CUDA_VERSION}.*" \
        "cuda-cccl=${TORCH_CUDA_VERSION}.*"
fi

TOOLCHAIN_CC="${CUDA_HOME}/bin/x86_64-conda-linux-gnu-cc"
TOOLCHAIN_CXX="${CUDA_HOME}/bin/x86_64-conda-linux-gnu-c++"
if [ ! -x "${TOOLCHAIN_CC}" ] || [ ! -x "${TOOLCHAIN_CXX}" ]; then
    echo "Installing a CUDA-compatible GCC 12 and glibc sysroot at ${CUDA_HOME} ..."
    conda install -y -p "${CUDA_HOME}" --override-channels \
        -c conda-forge -c "nvidia/label/cuda-${CUDA_LABEL}" \
        gcc_linux-64=12 gxx_linux-64=12
fi

export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"
export CC="${SAGE_CC:-${TOOLCHAIN_CC}}"
export CXX="${SAGE_CXX:-${TOOLCHAIN_CXX}}"

# Do not leak CUDA 13.x include/library flags from the activated simgen env.
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS C_INCLUDE_PATH CPLUS_INCLUDE_PATH

# The cu124 PyTorch wheel ships matching CUDA library headers in nvidia/*/include.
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

"${CUDA_HOME}/bin/nvcc" --version
python - <<'PY'
import os
import torch
from torch.utils.cpp_extension import CUDA_HOME

assert CUDA_HOME == os.environ["CUDA_HOME"], (CUDA_HOME, os.environ["CUDA_HOME"])
assert torch.version.cuda == os.environ["TORCH_CUDA_VERSION"], (
    torch.version.cuda,
    os.environ["TORCH_CUDA_VERSION"],
)
print("Build CUDA_HOME:", CUDA_HOME)
PY
"${CXX:-g++}" --version | head -n 1

python -m pip install fvcore iopath

python -m pip install --no-build-isolation \
    "git+https://github.com/NVlabs/nvdiffrast.git"

python -m pip install --no-build-isolation \
    "git+https://github.com/facebookresearch/pytorch3d.git@stable"

python scripts/check_wsl_dependencies.py
python scripts/check_compiled_3d_runtime.py
