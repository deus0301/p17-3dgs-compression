#!/usr/bin/env bash
# Install what gsplat's example trainer needs. Run from the repo root after
# env/setup_env.sh, with the p17 environment active:
#   bash env/setup_trainer.sh
# gsplat's own requirements would replace our PyTorch, so those lines are left out.
# The CUDA packages are built against the PyTorch that's already installed.
set -euo pipefail
cd "${P17_EXAMPLES:-$HOME/p17/src/gsplat/examples}"
tmp=$(mktemp -d)
grep -vE '^(torch|torchvision|torchmetrics)==|fused-ssim|fused-bilagrid|ppisp' requirements.txt > "$tmp/plain.txt"
grep -E 'fused-ssim|fused-bilagrid|ppisp' requirements.txt > "$tmp/cuda.txt"
pip install -r "$tmp/plain.txt"
export CUDA_HOME="$CONDA_PREFIX" MAX_JOBS=1
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CONDA_PREFIX/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
pip install --no-build-isolation -r "$tmp/cuda.txt"
python -c "import torch, gsplat, fused_ssim, pycolmap; print('torch', torch.__version__, '| gsplat', gsplat.__version__, '| CUDA', torch.cuda.is_available())"
