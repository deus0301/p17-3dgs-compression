"""Load a gsplat checkpoint (.pt) into a GaussianSet (dict of float32 numpy arrays).

Uses torch when it is installed. Without torch it reads the .pt file directly:
a .pt file is a zip archive holding a small pickle plus the raw tensor bytes,
so for a plain checkpoint of float tensors we can rebuild the arrays ourselves.
The fallback only accepts the handful of types such a checkpoint contains and
refuses anything else.
"""

import collections
import pickle
import zipfile

import numpy as np

from p17_compression.base import KEYS, GaussianSet, check_gaussians


def load_checkpoint(path: str) -> GaussianSet:
    """Return ckpt["splats"] from a gsplat checkpoint as a GaussianSet."""
    try:
        import torch
    except ImportError:
        torch = None

    if torch is not None:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        splats = {k: ckpt["splats"][k].detach().numpy() for k in KEYS}
    else:
        splats = {k: v for k, v in _load_without_torch(path)["splats"].items() if k in KEYS}

    g = {k: np.ascontiguousarray(splats[k], dtype=np.float32) for k in KEYS}
    check_gaussians(g)
    return g


# --- Fallback reader (no torch) -------------------------------------------

_STORAGE_DTYPES = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "BoolStorage": np.bool_,
    "ByteStorage": np.uint8,
}


class _StorageType:
    def __init__(self, name):
        self.dtype = _STORAGE_DTYPES[name]


def _rebuild_tensor(storage, offset, size, stride, *unused):
    data = storage
    itemsize = data.dtype.itemsize
    view = np.lib.stride_tricks.as_strided(
        data[offset:], shape=tuple(size), strides=tuple(s * itemsize for s in stride))
    return view.copy()


def _rebuild_parameter(data, *unused):
    return data


class _Unpickler(pickle.Unpickler):
    def __init__(self, file, archive, prefix):
        super().__init__(file)
        self.archive = archive
        self.prefix = prefix

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor
        if module == "torch._utils" and name == "_rebuild_parameter":
            return _rebuild_parameter
        if module == "torch" and name in _STORAGE_DTYPES:
            return _StorageType(name)
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")

    def persistent_load(self, pid):
        _, storage_type, key, _, numel = pid
        raw = self.archive.read(f"{self.prefix}/data/{key}")
        return np.frombuffer(raw, dtype=storage_type.dtype, count=numel)


def _load_without_torch(path):
    with zipfile.ZipFile(path) as archive:
        pkl_name = next(n for n in archive.namelist() if n.endswith("data.pkl"))
        prefix = pkl_name.rsplit("/", 1)[0]
        with archive.open(pkl_name) as f:
            return _Unpickler(f, archive, prefix).load()
