"""Portable runtime helpers shared by the two inference profiles."""

import ctypes
import os
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "geotransformer/bounded_radius.so"


def setup():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for registration")
    from geotransformer.utils import data

    torch.set_num_threads(1)
    if not getattr(data.radius_search, "bounded", False):
        data.radius_search = bounded(data.radius_search)
        data.radius_search.bounded = True


def check_points(points, path):
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 6 or not np.isfinite(points).all():
        raise ValueError(f"Invalid XYZ cloud: {path}")


def save_json(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, allow_nan=False) + "\n")
    temp.replace(path)


def bounded(original):
    import torch

    if not LIBRARY.is_file():
        raise RuntimeError("Missing bounded_radius.so. Run bash scripts/build.sh from the project root.")
    lib = ctypes.CDLL(str(LIBRARY))
    parallel = hasattr(lib, "bounded_neighbors_parallel")
    function = lib.bounded_neighbors_parallel if parallel else lib.bounded_neighbors
    threads = max(1, min(16, int(os.getenv("CERA_GRAPH_THREADS", "1"))))
    function.argtypes = (
        ([ctypes.c_int] if parallel else [])
        + [ctypes.c_void_p] * 4
        + [
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
    )
    function.restype = ctypes.c_int

    def radius(q, s, ql, sl, length, limit):
        if limit <= 0 or not len(q) or (sl <= 0).any():
            return original(q, s, ql, sl, length, limit)
        result = torch.empty((len(q), limit), dtype=torch.long)
        q, s, ql, sl = (t.contiguous() for t in (q, s, ql, sl))
        width = function(
            *([threads] if parallel else []),
            q.data_ptr(),
            s.data_ptr(),
            ql.data_ptr(),
            sl.data_ptr(),
            len(ql),
            len(s),
            length,
            limit,
            result.data_ptr(),
        )
        return result[:, :width]

    return radius
