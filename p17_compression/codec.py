"""Decoder for evaluate.py: reads a .p17 file and returns gsplat-format torch tensors.

    python evaluate.py ... --decoder p17_compression.codec:decode
"""

import torch

from p17_compression.quant_codec import QuantCodec


def decode(path):
    return {k: torch.from_numpy(v) for k, v in QuantCodec().decode(path).items()}
