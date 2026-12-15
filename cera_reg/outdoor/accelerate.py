"""Optional CUDA lookup on fixed, pair-local surfaces in metres."""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(None)
def library():
    path = ROOT / "geotransformer/outdoor_cuda.so"
    if not path.is_file() or os.getenv("CERA_DISABLE_OUTDOOR_CUDA") == "1":
        return None
    lib = ct.CDLL(str(path))
    lib.outdoor_nn.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 7 + [ct.c_void_p] * 3
    lib.outdoor_nn.restype = ct.c_int
    return lib


def make_grid(points):
    """CSR offsets over 2 m cells. Use SciPy for unusually large extents."""
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or points.dtype != np.float64
        or not len(points)
        or len(points) > 2**24
        or not np.max(np.abs(points)) < 1e8
    ):
        return None
    cells = np.floor(points * 0.5).astype(np.int64)
    origin = cells.min(0)
    shape = tuple(map(int, cells.max(0) - origin + 1))
    if shape[0] * shape[1] * shape[2] > 2**21:
        return None
    labels = np.ravel_multi_index((cells - origin).T, shape)
    order = np.argsort(labels, kind="stable").astype(np.int32)
    offsets = np.empty(int(np.prod(shape)) + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(np.bincount(labels, minlength=len(offsets) - 1), out=offsets[1:])
    p, starts, ids = [
        torch.from_numpy(np.ascontiguousarray(a)).cuda() for a in (points[order], offsets, order)
    ]
    return (p, starts, ids, tuple(map(int, origin)), shape)


def lookup(view, query):
    if (
        query.shape[-1] != 3
        or query.dtype != np.float64
        or not query.size
        or query.size > 3 * (2**27)
        or library() is None
    ):
        return None
    if "cuda_grid" not in view:
        if not torch.cuda.is_available():
            return None
        view["cuda_grid"] = make_grid(view["tree"].data)
    if view["cuda_grid"] is None:
        return None
    p, starts, ids, origin, shape = view["cuda_grid"]
    with torch.cuda.device(p.device):
        q = torch.from_numpy(np.ascontiguousarray(query)).to(p.device)
        # One device-to-host transfer, with separate, bit-preserving 64-bit views.
        storage = torch.empty((2, *q.shape[:-1]), dtype=torch.float64, device=p.device)
        d, j = storage[0], storage[1].view(torch.int64)
        status = library().outdoor_nn(
            q.data_ptr(),
            p.data_ptr(),
            starts.data_ptr(),
            ids.data_ptr(),
            d.numel(),
            *origin,
            *shape,
            d.data_ptr(),
            j.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(
                f"Outdoor CUDA lookup error {status}. Rebuild scripts/build_outdoor_cuda.sh."
            )
        host = storage.cpu().numpy()
        distance, index = host[0], host[1].view(np.int64)
    ties = index == -2
    if ties.any():
        distance[ties], index[ties] = view["tree"].query(query[ties], distance_upper_bound=2.0)
    return distance, index


@lru_cache(None)
def cpu_library():
    path = ROOT / "geotransformer/outdoor_cpu.so"
    if not path.is_file() or os.getenv("CERA_DISABLE_OUTDOOR_CPU") == "1":
        return None
    lib = ct.CDLL(str(path))
    lib.outdoor_support.argtypes = [ct.c_void_p] * 10 + [ct.c_int] * 4 + [ct.c_double, ct.c_void_p]
    lib.outdoor_support.restype = None
    return lib


def support(source, target, moved, rotated, d, k, pitch, global_only, workers):
    # One pose, larger custom radii or unusual arrays use the NumPy reference.
    if len(d) < 2 or not 0 < pitch <= 2.0 or cpu_library() is None or "queries" not in source:
        return None
    groups = 1 if global_only else 4
    arrays = [
        moved,
        rotated,
        d,
        k,
        target["points"],
        target["normal"],
        source["weight"],
        source["rel"],
        target["rel"],
        source["split"],
    ]
    if any(x.dtype != (np.int64 if i in (3, 9) else np.float64) for i, x in enumerate(arrays)):
        return None
    m, n = d.shape
    t = len(target["points"])
    if (
        m * n > 2**28
        or moved.shape != (m, n, 3)
        or rotated.shape != moved.shape
        or k.shape != d.shape
        or target["points"].shape != (t, 3)
        or target["normal"].shape != (t, 3)
        or source["weight"].shape != (n,)
        or source["rel"].shape != (n,)
        or target["rel"].shape != (t,)
        or source["split"].shape != (n,)
        or not t
        or not n
        or (not global_only and (source["split"].min() < 0 or source["split"].max() > 2))
        or k.max() >= t
    ):
        return None
    arrays = [np.ascontiguousarray(a) for a in arrays]
    out = np.empty((m, groups, 2), dtype=np.float64)
    cpu_library().outdoor_support(
        *[a.ctypes.data for a in arrays], m, n, groups, workers, pitch, out.ctypes.data
    )
    return out
