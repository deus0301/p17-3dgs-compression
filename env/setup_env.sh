#!/usr/bin/env bash
# Creates the "p17" conda env inside WSL Ubuntu 22.04.
# Requires Miniconda already installed (see README).
set -euo pipefail
cd "$(dirname "$0")"

conda create -y -n p17 python=3.10
eval "$(conda shell.bash hook)"
conda activate p17

# PyTorch 2.4.1 + CUDA 12.4 (bundles its own CUDA runtime; no system toolkit needed)
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124

# gsplat 1.5.3 prebuilt for torch 2.4 / cu124 (no CUDA compile needed)
pip install gsplat==1.5.3 --index-url https://docs.gsplat.studio/whl/pt24cu124

pip install -r requirements.txt
