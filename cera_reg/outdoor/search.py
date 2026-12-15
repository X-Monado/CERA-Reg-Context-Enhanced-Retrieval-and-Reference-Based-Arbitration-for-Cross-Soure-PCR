"""Exact, pair-local spatial lookups for outdoor verification."""

import os

import numpy as np
from . import accelerate


def workers():
    return min(16, max(1, int(os.environ.get("CERA_GRAPH_THREADS", "1"))))


def cells(x, **kwargs):
    """Group integer XYZ cells in lexicographic order, retaining the first occurrence."""
    if (
        not len(x)
        or x.ndim != 2
        or x.shape[1] != 3
        or x.dtype.kind not in "iuf"
        or not (x.min() >= -(2**20) and x.max() < 2**20)
        or (x.dtype.kind == "f" and not np.array_equal(x, np.floor(x)))
    ):
        return np.unique(x, axis=0, **kwargs)
    a, b, c = x.astype(np.int64, copy=False).T + 2**20
    packed = (a << 42) | (b << 21) | c
    result = np.unique(packed, **kwargs)
    values = result[0] if isinstance(result, tuple) else result
    mask = (1 << 21) - 1
    unique = (np.stack([values >> 42, (values >> 21) & mask, values & mask], axis=1) - 2**20).astype(
        x.dtype, copy=False
    )
    return (unique, *result[1:]) if isinstance(result, tuple) else unique


def batch_nearest(source, target, poses, moved, radius=1.8, *, inverse=False):
    """The two immutable, ordered views each own one direction's lookup table.

    All active masks end by 1.8 m. Outside 2 m a zero kernel and a failed
    distance gate are guaranteed. Leave larger custom radii and uncached
    calls on the unbounded path. The -1 index is a safe gather placeholder.
    """
    cache = source.get("queries")
    tree = target["tree"]
    if cache is None or radius > 2.0 or not len(poses):
        return tree.query(moved)
    keys = [(tree, bool(inverse), p.dtype.str, p.tobytes()) for p in poses]
    missing = {k: i for i, k in enumerate(keys) if k not in cache}
    new = {}
    if missing:
        rows = list(missing.values())
        query = moved[rows] if len(rows) != len(poses) else moved
        result = accelerate.lookup(target, query)
        if result is None:
            parallel = workers() if query.size >= 3 * 16000 else 1
            d, j = tree.query(query, distance_upper_bound=2.0, workers=parallel)
            j[~np.isfinite(d)] = -1
        else:
            d, j = result
        for k, dist, idx in zip(missing, d, j):
            new[k] = (dist, idx)
            if len(cache) < 128:
                cache[k] = (dist, idx)
    pairs = [cache[k] if k in cache else new[k] for k in keys]
    if len(pairs) == 1:
        return pairs[0][0][None], pairs[0][1][None]
    return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])


def nearest(source, target, pose, moved, radius=1.8, *, inverse=False):
    d, i = batch_nearest(source, target, pose[None], moved[None], radius, inverse=inverse)
    return d[0], i[0]
