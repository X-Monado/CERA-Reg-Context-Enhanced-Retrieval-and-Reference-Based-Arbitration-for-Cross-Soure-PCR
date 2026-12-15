"""Regression tests for Cross3DReg cell grouping and bounded geometric evidence."""

from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cera_reg.outdoor import arbitration as arb, search, accelerate


def same(a, b):
    if isinstance(a, tuple):
        assert len(a) == len(b)
        for u, v in zip(a, b):
            same(u, v)
    else:
        np.testing.assert_array_equal(a, b)


def check_cells(rng):
    values = rng.integers(-25, 25, (1300, 3))
    values[:10] = values[-10:]
    lim = 2**20
    for x in (
        values,
        values.astype(float),
        values[:0],
        values + 0.5,
        values + 2 * lim,
        np.array([[-lim, lim - 1, 1], [lim - 1, lim - 1, lim - 1], [-1, 0, 0]]),
    ):
        for opts in ({}, dict(return_index=True), dict(return_inverse=True, return_counts=True)):
            same(search.cells(x, **opts), np.unique(x, axis=0, **opts))


def check_distance():
    src = {"queries": {}}
    tree = cKDTree(np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]))
    ref = {"tree": tree}
    poses = np.tile(np.eye(4), (132, 1, 1))
    poses[:, 0, 3] = np.linspace(-0.25, 0.25, len(poses))
    pts = np.array([[1.0, 0.0, 0.0], [0.0, 1.79999, 0.0], [0.0, 2.0, 0.0], [20.0, 0.0, 0.0]])
    moved = pts[None] + poses[:, None, :3, 3]
    moved[0] = pts
    poses[0, 0, 3] = 0.0
    d, j = tree.query(moved)
    for _ in range(2):
        q, k = search.batch_nearest(src, ref, poses, moved)
        same(q, np.where(d < 2, d, np.inf))
        same(k, np.where(d < 2, j, -1))
    assert len(src["queries"]) == 128
    same(search.batch_nearest(src, ref, poses, moved, radius=2.1), (d, j))


def check_scores(rng):
    x = rng.uniform(-6, 6, (2200, 3))
    y = x + rng.normal(size=x.shape) * 0.08
    views = [arb.cloud(p) for p in (x, y)]
    direct = [{k: v for k, v in q.items() if k != "queries"} for q in views]
    poses = np.tile(np.eye(4), (16, 1, 1))
    poses[1:, :3, :3] = Rotation.from_rotvec(rng.normal(size=(15, 3)) * 0.12).as_matrix()
    poses[1:, :3, 3] = rng.uniform(-1, 1, (15, 3))
    poses[3] = poses[1]
    poses[-1, 0, 3] = 60.0
    for a, b in ((views, direct), (views[::-1], direct[::-1])):
        for pitch in (0.52, 0.55, 0.65, 2.4):
            baseline = arb.geometry(b, poses, pitch)
            same(arb.geometry(a, poses, pitch), baseline)
            same(arb.geometry(a, poses, pitch, global_only=True), baseline[:, :, :1])
        same(arb.refinement_check(a, poses), arb.refinement_check(b, poses))
        same(arb.shared_geometry(a, poses[[0, -1]]), arb.shared_geometry(b, poses[[0, -1]]))
        for pose in poses[[0, 2, -1]]:
            for r in (0.35, 0.85, 2.4):
                same(arb.correspondences(a, pose, r), arb.correspondences(b, pose, r))
            for mode in ("translation", "rotation", "joint"):
                same(arb.path(a, pose, mode), arb.path(b, pose, mode))


def check_grid(rng):
    import torch

    if accelerate.library() is None or not torch.cuda.is_available():
        print("Outdoor CUDA checks skipped, SciPy fallback active")
        return
    points = rng.uniform(-28.0, 28.0, (5500, 3))
    points[:6] = [
        [-2.0, 0, 0],
        [2.0, 0, 0],
        [0.0, -2.0, 0],
        [0.0, 2.0, 0],
        [0.0, 1.0, 0],
        [0.0, -1.0, 0],
    ]
    points[6:60] = points[100:154]
    q = rng.uniform(-32, 32, (8, 3500, 3))
    q[0, :100] = points[:100]
    q[1, :5] = [
        [0.0, 0.0, 0.0],
        [-2.0, 1.0, 0.0],
        [2.0, -1.0, 0.0],
        [70.0, 0.0, 0.0],
        [-90.0, -80.0, -70.0],
    ]
    tree = cKDTree(points)
    ref = {"tree": tree}
    for query in (q, q[:, ::-2], q[:1, :1]):
        ref_d, ref_j = tree.query(query, distance_upper_bound=2.0)
        ref_j[~np.isfinite(ref_d)] = -1
        same(accelerate.lookup(ref, query), (ref_d, ref_j))
    assert accelerate.make_grid(np.array([[1.0e7] * 3, [-1.0e7] * 3])) is None
    print("Binary64 grid, exact ties, strided queries and large-extent fallback passed")


def check_upsampling(rng):
    import torch
    from geotransformer.utils import data
    from cera_reg.runtime import bounded
    from unittest.mock import patch

    xyz = rng.normal(size=(2000, 3)).astype("f")
    xyz[20:40] = xyz[40:60]
    args = (torch.from_numpy(xyz), torch.LongTensor([950, 1050]), 4, 0.025, 0.0625, [116, 27, 32, 32])
    with patch.object(data, "radius_search", bounded(data.radius_search)):
        full = data.precompute_data_stack_mode(*args)
        compact = data.precompute_data_stack_mode(*args, nearest_upsampling=True)
    for key in full:
        for truth, actual in zip(full[key], compact[key]):
            if key == "upsampling":
                truth = truth[:, :1]
            assert torch.equal(truth, actual), key
    print("Compact upsampling and unchanged backbone graph passed")


def check_replay(rng):
    views = [arb.cloud(rng.normal(size=(900, 3))) for _ in range(2)]
    poses = np.tile(np.eye(4), (9, 1, 1))
    poses[:, :3, 3] = rng.normal(size=(len(poses), 3))
    poses[1] = poses[0]
    ref = np.zeros((len(poses), 2, 3, 3))
    for i, p in enumerate(poses):
        for side, (a, b) in enumerate((views, views[::-1])):
            r, t = p[:3, :3], p[:3, 3]
            y = (a["points"] - t) @ r if side else a["points"] @ r.T + t
            d = b["tree"].query(y)[0]
            for h, rad in enumerate((0.35, 0.60, 1.0)):
                v = np.maximum(1 - (d / rad) ** 2, 0)
                for k in range(3):
                    take = a["split"] == k
                    if take.any():
                        ref[i, side, h, k] = np.average(v[take], weights=a["weight"][take])
    same(arb.refinement_check(views, poses), ref)
    print("Per-block replay matches the scalar reference")


if __name__ == "__main__":
    rng = np.random.default_rng(8075)
    check_cells(rng)
    check_distance()
    check_scores(rng)
    check_grid(rng)
    check_upsampling(rng)
    check_replay(rng)
    print("Outdoor cell grouping, support, mutual matches and fitted poses passed.")
