"""Rank a bounded subset of existing hypotheses by bidirectional coverage.
Uses observed XYZ only. All scoring is in native units and never changes a pose.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt, map_coordinates


def probe(a, n):
    if len(a) <= n:
        return a
    return a[np.random.default_rng(1401).choice(len(a), n, replace=False)]


def warp(x, batch, reverse):
    r = batch[:, :3, :3]
    t = batch[:, None, :3, 3]
    return (x - t) @ r if reverse else x @ r.transpose(0, 2, 1) + t


def field(a, step):
    h = a.mean(0) - step * 64
    u = np.rint((a - h) / step).astype(np.int64)
    grid = np.ones((128,) * 3, bool)
    grid[tuple(u[((u >= 0) & (u < 128)).all(1)].T)] = False
    return distance_transform_edt(grid).astype("float32"), h


def coarse(x, y, poses, step, n=64):
    val = np.zeros(len(poses))
    for a, b, rev in ((x, y, False), (y, x, True)):
        f, h = field(b, step)
        q = probe(a, n)
        for j in range(0, len(poses), 512):
            z = poses[j : j + 512]
            p = warp(q, z, rev)
            d = map_coordinates(f, ((p.reshape(-1, 3) - h) / step).T, cval=10, order=1, prefilter=False)
            val[j : j + 512] += np.exp(-0.5 * (d / 2.0) ** 2).reshape(len(z), -1).mean(1)
    return val * 0.5


def fine(x, y, poses, step, n=1024):
    val = []
    for a, b, rev in ((x, y, False), (y, x, True)):
        tree = cKDTree(b)
        q = probe(a, n)
        p = warp(q, poses, rev)
        d = tree.query(p.reshape(-1, 3), distance_upper_bound=step * 6, workers=2)[0].reshape(
            len(poses), -1
        )
        v = np.stack([np.exp(-0.5 * (d / (step * k)) ** 2).mean(1) for k in [1.0, 2.0]])
        val.append(v.mean(0))
    return np.array(val).T


def rank(x, y, poses, radius):
    step = radius / 48.0
    a = coarse(x, y, poses, step)
    pick = np.unique(np.r_[0:3, np.argsort(-a, kind="stable")[:64]])
    b = fine(x, y, poses[pick], step)
    merit = b.mean(1)
    good = (b - b[0]).min(1) >= -0.005
    j = np.argmax(np.where(good, merit, -np.inf))
    if merit[j] - merit[0] < 0.004:
        j = 0
    return poses[pick[j]], dict(
        index=int(pick[j]), initial=b[0].tolist(), chosen=b[j].tolist(), top=float(merit.max())
    )
