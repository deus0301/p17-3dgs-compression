#!/usr/bin/env bash
# Builds the "p17" environment inside WSL Ubuntu 22.04. Run from the repo root:
#   bash env/setup_env.sh
#
# Stack (newest versions that fit together, checked 2026-11-17):
#   Python 3.14 | PyTorch 2.15.0 + CUDA 13.2 | gsplat 1.6.0 (main @ 512d366, built from source)
#   nvcc 13.2 + gcc 14 from conda-forge (via micromamba), so no sudo and no system CUDA
#   toolkit are needed.
# gsplat has no prebuilt wheels newer than torch 2.4, so it is compiled here, only for the
# RTX 4050 (sm_89). Fallback if the build fails: torch 2.10.0 + cu130 + nvcc 13.0,
# the newest combination gsplat's own CI builds.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$HOME/p17"                     # data, outputs and sources live here (WSL disk)
MAMBA_BIN="$HOME/.local/bin/micromamba"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
GSPLAT_SHA=512d366b67073d77ca099ede742683c165dfc23b
mkdir -p "$WORK/src" "$HOME/.local/bin"

# 1. micromamba: single binary from conda-forge. (Miniforge's installer is hosted on
#    GitHub release servers, which this network refuses; conda.anaconda.org works.)
#    Unpacked with Python's tarfile because stock WSL Ubuntu has no bzip2.
if [ ! -x "$MAMBA_BIN" ]; then
    archive="$WORK/micromamba.tar.bz2"
    curl -fsSL -o "$archive" https://micro.mamba.pm/api/micromamba/linux-64/latest
    python3 -I -c 'import sys, tarfile; tarfile.open(sys.argv[1]).extract("bin/micromamba", sys.argv[2], filter="data")' \
        "$archive" "$HOME/.local"
    chmod +x "$MAMBA_BIN"
    rm -f "$archive"
fi
eval "$("$MAMBA_BIN" shell hook -s bash)"

# 2. Env with Python + the CUDA compiler pieces gsplat needs to build.
#    cuda-version=13.2 pins every CUDA library to the 13.2 release.
if [ ! -d "$MAMBA_ROOT_PREFIX/envs/p17" ]; then
    micromamba create -y -n p17 -c conda-forge \
        "python=3.14,!=3.14.1" "cuda-version=13.2" \
        cuda-nvcc cuda-cudart-dev cuda-cccl cuda-nvrtc-dev cuda-profiler-api \
        libcublas-dev libcusparse-dev libcusolver-dev \
        "gxx_linux-64=14" ninja git setuptools wheel
fi
set +u                               # conda-forge activate scripts read unset variables
micromamba activate p17
set -u

# 3. PyTorch (official CUDA 13.2 wheels; torchvision 0.29.1 is the newest on that index)
pip install --no-cache-dir torch==2.15.0 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cu132

# 4. gsplat from source, pinned commit
cd "$WORK/src"
if [ ! -d gsplat/.git ]; then
    git init -q gsplat
    git -C gsplat remote add origin https://github.com/nerfstudio-project/gsplat.git
fi
cd gsplat
git fetch -q --depth 1 origin "$GSPLAT_SHA"
git checkout -q FETCH_HEAD
git submodule update -q --init --depth 1 gsplat/cuda/csrc/third_party/glm

export CUDA_HOME="$CONDA_PREFIX"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CONDA_PREFIX/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"   # 8.9 = RTX 40 series; set it first for another GPU
export BUILD_EXPERIMENTAL=0         # skip the experimental inference renderer we don't use
export MAX_JOBS=1                   # 4 jobs ran out of memory with 7.6 GB of WSL RAM
pip install --no-cache-dir --no-build-isolation .

# 5. Project dependencies
cd "$REPO_DIR"
pip install --no-cache-dir -r env/requirements.txt

# 6. Clean up what piles up during install (keeps the gsplat source for its tests)
rm -rf "$WORK/src/gsplat/build" "$WORK/src/gsplat"/*.egg-info
pip cache purge || true
micromamba clean -a -y
rm -rf "$HOME/.cache/torch_extensions"

echo "Done. Activate with: eval \"\$($MAMBA_BIN shell hook -s bash)\" && micromamba activate p17"
