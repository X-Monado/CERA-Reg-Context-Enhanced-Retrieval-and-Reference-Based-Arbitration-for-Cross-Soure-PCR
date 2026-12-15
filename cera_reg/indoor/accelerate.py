"""Optional precision-preserving GPU kernels for the indoor evidence stage."""

import ctypes as ct
from functools import lru_cache
import os

import numpy as np
import torch

from ..runtime import ROOT


@lru_cache(None)
def library():
    path = ROOT / "geotransformer/indoor_cuda.so"
    if not path.exists() or os.getenv("CERA_DISABLE_CUDA_SEARCH") == "1":
        return None
    lib = ct.CDLL(str(path))
    ptr, integer = ct.c_void_p, ct.c_int
    lib.csr_nearest.argtypes = [ptr, ptr, integer, integer, ptr, ptr, ptr]
    lib.csr_dots.argtypes = [ptr, ptr, integer, integer, ptr, ptr]
    lib.csr_forest.argtypes = [ptr, integer, integer, ptr, integer, integer, ct.c_double, ptr, ptr]
    return lib


def dot_table(src, dst, *, on_device=False):
    assert src.is_cuda and src.device == dst.device and src.dtype == dst.dtype == torch.float32
    assert src.shape[1] == dst.shape[1] == 512 and src.is_contiguous() and dst.is_contiguous()
    with torch.cuda.device(dst.device):
        out = src.new_empty(len(src), len(dst))
        status = library().csr_dots(
            src.data_ptr(),
            dst.data_ptr(),
            len(src),
            len(dst),
            out.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"csr_dots CUDA status {status}. Rebuild scripts/build_indoor.sh.")
        return out if on_device else out.cpu().numpy()


def nearest(moved, target, tree):
    if (
        not target.is_cuda
        or library() is None
        or moved.dtype != np.float32
        or target.dtype != torch.float32
    ):
        return tree.query(moved, workers=1)
    assert moved.shape[-1] == 3 and target.ndim == 2 and target.shape[1] == 3
    with torch.cuda.device(target.device):
        q = torch.from_numpy(np.ascontiguousarray(moved)).to(target.device)
        p = target.contiguous()
        dist = torch.empty(q.shape[:-1], dtype=torch.float64, device=p.device)
        ids = torch.empty_like(dist, dtype=torch.int32)
        status = library().csr_nearest(
            q.data_ptr(),
            p.data_ptr(),
            ids.numel(),
            len(p),
            dist.data_ptr(),
            ids.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"csr_nearest CUDA status {status}. Rebuild scripts/build_indoor.sh.")
        d, j = dist.cpu().numpy(), ids.cpu().numpy()
    tie = j < 0
    if tie.any():
        d[tie], j[tie] = tree.query(moved[tie], workers=1)
    return d, j


@lru_cache(None)
def cpu_library():
    path = ROOT / "geotransformer/indoor_cpu.so"
    if not path.exists() or os.getenv("CERA_DISABLE_CPU_LOOPS") == "1":
        return None
    lib = ct.CDLL(str(path))
    ptr, integer = ct.c_void_p, ct.c_int
    lib.csr_members.argtypes = [ptr] * 5 + [integer, integer, ptr, ptr]
    lib.csr_members.restype = None
    lib.csr_cover.argtypes = [ptr, integer, integer, integer, ptr]
    lib.csr_cover.restype = None
    return lib


def cover(points, first, count):
    p = np.ascontiguousarray(points)
    ids = np.empty(count, np.int64)
    cpu_library().csr_cover(p.ctypes.data, len(p), first, count, ids.ctypes.data)
    return ids


def unique_members(rr, ss, arr, orders, weights):
    rows, width = arr.shape
    chosen = np.zeros((rows, 16), np.int64)
    mass = np.zeros((rows, 16), np.float32)
    inputs = [np.ascontiguousarray(a, dtype=np.int64) for a in (rr, ss, arr, orders)]
    inputs.append(np.ascontiguousarray(weights, dtype=np.float32))
    cpu_library().csr_members(
        *(a.ctypes.data for a in inputs), rows, width, chosen.ctypes.data, mass.ctypes.data
    )
    return chosen, mass > 0, mass


def pack_forest(model, device):
    """Translate the frozen numeric, single-output sklearn trees once at load."""
    loss = getattr(model, "_loss", None)
    if (
        getattr(model, "n_trees_per_iteration_", 0) != 1
        or type(loss).__name__ not in ("HalfSquaredError", "HalfBinomialLoss")
        or getattr(model, "is_categorical_", None) is not None
    ):
        return None
    trees = [stage[0].nodes for stage in model._predictors]
    data = np.zeros((len(trees), max(map(len, trees)), 4), dtype=np.float64)
    for i, tree in enumerate(trees):
        leaf = tree["is_leaf"].astype(bool)
        active = tree[~leaf]
        if (
            (active["feature_idx"] >= model.n_features_in_).any()
            or (active["feature_idx"] < 0).any()
            or (active["is_categorical"] != 0).any()
        ):
            return None
        for side in ("left", "right"):
            branch = active[side]
            if (branch >= len(tree)).any() or (branch <= np.flatnonzero(~leaf)).any():
                return None
        nodes = data[i, : len(tree)]
        nodes[:, 0] = np.where(leaf, -1, tree["feature_idx"])
        nodes[:, 1] = np.where(leaf, tree["value"], tree["num_threshold"])
        nodes[:, 2] = tree["left"]
        nodes[:, 3] = tree["right"]
    return torch.from_numpy(data).to(device), float(model._baseline_prediction.item())


def forest_score(x, packed):
    nodes, bias = packed
    out = x.new_empty(len(x), dtype=torch.float64)
    status = library().csr_forest(
        x.data_ptr(),
        len(x),
        x.shape[1],
        nodes.data_ptr(),
        len(nodes),
        nodes.shape[1],
        bias,
        out.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"csr_forest CUDA status {status}. Rebuild scripts/build_indoor.sh.")
    return out.cpu().numpy()


class FrozenHeads(dict):
    """Keep sklearn available for unsupported trees, CPU runs and missing data."""

    def __init__(self, models, device):
        super().__init__(models)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device.type == "cuda" and device.index is None
            else device
        )
        self.packed = {}
        if device.type == "cuda" and library() is not None:
            for key, heads in models.items():
                packed = tuple(pack_forest(m, self.device) for m in heads)
                if all(p is not None for p in packed):
                    self.packed[key] = packed

    def scores(self, key, features):
        from scipy.special import expit

        u, h = self[key]
        if (
            key not in self.packed
            or features.dtype != np.float32
            or features.shape[1] != u.n_features_in_
            or features.shape[1] != h.n_features_in_
            or not np.isfinite(features).all()
        ):
            return u.predict(features), h.predict_proba(features)[:, 1]
        with torch.cuda.device(self.device):
            batch = torch.from_numpy(np.ascontiguousarray(features)).to(self.device)
            reg, clf = self.packed[key]
            return forest_score(batch, reg), expit(forest_score(batch, clf))


def ascii_xyz(path):
    """Read only XYZ for ordinary, vertex-first ASCII PLY scans."""
    lib = cpu_library()
    if not hasattr(lib, "csr_xyz") or path.suffix.lower() != ".ply":
        return None
    with path.open("rb") as stream:
        if stream.readline(64).strip() != b"ply" or stream.readline(64).strip() != b"format ascii 1.0":
            return None
        for _ in range(100):
            line = stream.readline(1024).split()
            if line[:2] == [b"element", b"vertex"]:
                break
            if not line or line[0] not in (b"comment", b"obj_info"):
                return None
        else:
            return None
        if len(line) != 3 or not line[2].isdigit():
            return None
        n = int(line[2])
        for field in (b"x", b"y", b"z"):
            col = stream.readline(1024).split()
            if (
                len(col) != 3
                or col[0] != b"property"
                or col[1] not in (b"float", b"double")
                or col[2] != field
            ):
                return None
        for _ in range(100):
            if stream.readline(1024).strip() == b"end_header":
                break
        else:
            return None
        data = stream.read()
    if n <= 0 or n > len(data) // 5 or n > 2**31 - 1:
        return None
    result = np.empty((n, 3), "d")
    lib.csr_xyz.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_int, ct.c_void_p]
    if lib.csr_xyz(data, len(data), n, result.ctypes.data):
        return result
    return None


def aggregate(moved, target, tree, dots, mapping):
    if (
        moved.dtype != np.float32
        or moved.shape[1:] != (128, 3)
        or target.dtype != torch.float32
        or target.shape != (len(target), 3)
        or dots.dtype != torch.float32
        or dots.shape != (128, len(target))
        or mapping.shape != (256,)
        or mapping.dtype != torch.int32
        or not dots.is_contiguous()
        or not mapping.is_contiguous()
        or not target.device == dots.device == mapping.device
    ):
        raise ValueError("Unexpected evidence tensor layout")
    lib = library()
    ptr, integer = ct.c_void_p, ct.c_int
    lib.csr_aggregate.argtypes = [ptr] * 4 + [integer, integer, ptr, ptr]
    with torch.cuda.device(target.device):
        q = torch.from_numpy(np.ascontiguousarray(moved)).to(target.device)
        p = target.contiguous()
        dist = torch.empty(q.shape[:-1], dtype=torch.float64, device=p.device)
        ids = torch.empty_like(dist, dtype=torch.int32)
        stream = torch.cuda.current_stream().cuda_stream
        status = lib.csr_nearest(
            q.data_ptr(), p.data_ptr(), ids.numel(), len(p), dist.data_ptr(), ids.data_ptr(), stream
        )
        if status:
            raise RuntimeError(f"csr_nearest CUDA status {status}")
        if ids.min().item() < 0:
            rows, cols = np.nonzero(ids.cpu().numpy() < 0)
            dd, ii = tree.query(moved[rows, cols])
            dist[rows, cols] = torch.as_tensor(dd, device=p.device)
            ids[rows, cols] = torch.as_tensor(ii, dtype=torch.int32, device=p.device)
        out = dist.new_empty((len(q), 42))
        status = lib.csr_aggregate(
            dist.data_ptr(),
            ids.data_ptr(),
            dots.data_ptr(),
            mapping.data_ptr(),
            len(q),
            len(p),
            out.data_ptr(),
            stream,
        )
        if status:
            raise RuntimeError(f"csr_aggregate CUDA status {status}")
        return out.cpu().numpy()


def dense_neighbors(reference, aligned, k, radius):
    """Exact radius-capped kNN. Preserve SciPy ordering on tied rows."""
    from scipy.spatial import cKDTree

    n = len(aligned)
    k = min(n, k)
    from .radius_topk import neighbors
    result = neighbors(reference, aligned, k, radius)
    if result is not None:
        return result
    if (
        not reference.is_cuda
        or library() is None
        or not 32768 <= n * len(reference) <= 5000000
        or os.getenv("CERA_DENSE_CPU") == "1"
    ):
        tree = cKDTree(aligned.detach().cpu().numpy())
        d, j = tree.query(
            reference.detach().cpu().numpy(),
            k=k,
            distance_upper_bound=radius,
            workers=max(1, min(8, int(os.getenv("CERA_GRAPH_THREADS", "1")))),
        )
        return (
            torch.as_tensor(d.reshape(-1, k), device=reference.device, dtype=torch.float32),
            torch.as_tensor(j.reshape(-1, k), device=reference.device),
        )
    distances, indices, ambiguous = [], [], []
    points = aligned.double()
    # Direct 3D distance avoids cancellation near a perfect alignment.
    for block in reference.double().split(max(64, min(4096, 8000000 // n))):
        d = torch.cdist(block, points, compute_mode="donot_use_mm_for_euclid_dist")
        vals, ids = d.topk(min(k + 1, n), dim=1, largest=False)
        ambiguous.append(((vals[:, 1:] == vals[:, :-1]) & (vals[:, 1:] < radius)).any(1))
        distances.append(vals[:, :k].contiguous())
        indices.append(ids[:, :k].contiguous())
    d, j = torch.cat(distances), torch.cat(indices)
    mask = d >= radius
    d.masked_fill_(mask, torch.inf)
    j.masked_fill_(mask, n)
    ties = torch.cat(ambiguous).nonzero().flatten()
    if len(ties):
        tree = cKDTree(aligned.detach().cpu().numpy())
        dd, jj = tree.query(reference[ties].detach().cpu().numpy(), k=k, distance_upper_bound=radius)
        d[ties] = torch.as_tensor(dd.reshape(-1, k), device=d.device)
        j[ties] = torch.as_tensor(jj.reshape(-1, k), device=j.device)
    return d.float(), j
