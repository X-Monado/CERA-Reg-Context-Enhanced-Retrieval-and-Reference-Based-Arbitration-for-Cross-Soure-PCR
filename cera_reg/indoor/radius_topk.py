"""Optional exact, radius-capped CUDA neighbors with per-row SciPy fallbacks."""

import ctypes as ct
from functools import lru_cache
import math
import os
import torch
from ..runtime import ROOT


@lru_cache(None)
def kernel():
    path = ROOT / "geotransformer/radius_topk.so"
    if not path.is_file() or os.getenv("CERA_DISABLE_TOPK") == "1":
        return None
    lib = ct.CDLL(str(path))
    f = lib.radius_topk_f32
    f.argtypes = [ct.c_void_p] * 2 + [ct.c_int] * 3 + [ct.c_double] + [ct.c_void_p] * 4
    f.restype = ct.c_int
    return f


def neighbors(x, y, k, radius):
    m, n = len(x), len(y)
    if (
        not x.is_cuda
        or x.device != y.device
        or x.dtype != torch.float32
        or y.dtype != x.dtype
        or x.shape != (m, 3)
        or y.shape != (n, 3)
        or not (1 <= k <= min(128, n))
        or not 0 < radius < math.inf
        or not 128 <= m <= 32768
        or not 32 <= n <= 32768
        or os.getenv("CERA_DENSE_CPU") == "1"
        or os.getenv("CERA_DISABLE_CUDA_SEARCH") == "1"
        or os.getenv("CERA_DISABLE_TOPK") == "1"
        or kernel() is None
    ):
        return None
    with torch.cuda.device(x.device):
        x, y = x.contiguous(), y.contiguous()
        dist = x.new_empty((m, k))
        ids = torch.empty((m, k), device=x.device, dtype=torch.long)
        retry = torch.zeros(m, device=x.device, dtype=torch.int32)
        err = kernel()(
            x.data_ptr(),
            y.data_ptr(),
            m,
            n,
            k,
            radius,
            dist.data_ptr(),
            ids.data_ptr(),
            retry.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if err:
            raise RuntimeError(f"CUDA radius query error {err}. Check scripts/build_radius_topk.sh")
        rows = retry.nonzero(as_tuple=True)[0]
        if len(rows):
            from scipy.spatial import cKDTree

            tree = cKDTree(y.detach().cpu().numpy())
            query = x[rows].detach().cpu().numpy()
            d, j = tree.query(query, k=k, distance_upper_bound=radius)
            dist[rows] = torch.as_tensor(d.reshape(-1, k), dtype=dist.dtype, device=x.device)
            ids[rows] = torch.as_tensor(j.reshape(-1, k), dtype=ids.dtype, device=x.device)
    return dist, ids
