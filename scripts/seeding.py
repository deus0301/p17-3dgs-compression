"""One place to fix the random seed and print it, so it appears in every log."""

import os
import random
import sys

import numpy as np
import torch

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA
    print(f"[seed] {os.path.basename(sys.argv[0])}: random, numpy and torch set to {seed}", flush=True)
    return seed
