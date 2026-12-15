"""Validate large rotation changes with normals and reciprocal surface support."""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
import open3d as o3d
from . import search

REG = o3d.pipelines.registration


def read_cloud(path, pitch=0.32):
    raw = path if isinstance(path, o3d.geometry.PointCloud) else o3d.io.read_point_cloud(str(path))
    return raw.voxel_down_sample(pitch)


def prepare_blocks(source, reference):
    src = np.asarray(read_cloud(source).points).copy()
    refcloud = read_cloud(reference)
    if min(len(src), len(refcloud.points)) < 16:
        return []
    refcloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=12))
    ref = np.asarray(refcloud.points)
    normal = np.asarray(refcloud.normals)
    return src, ref, normal, cKDTree(ref)


def block_fits(pair, seed, blocks=None):
    if blocks is None:
        blocks = prepare_blocks(pair["pcd0"], pair["pcd1"])
    if not blocks:
        return []
    src, ref, normal, tree = blocks
    rel = src @ seed[:3, :3].T
    pos = rel + seed[:3, 3]
    d, j = tree.query(pos, distance_upper_bound=0.76)
    good = d < 0.75
    if not np.any(good):
        return []
    cells = np.floor(src[good] / 4).astype(np.int64)
    _, inverse, count = search.cells(cells, return_inverse=True, return_counts=True)
    blocks = (cells @ [17, 31, 43]) % 3
    n = normal[j[good]]
    a = np.c_[np.cross(rel[good], n), n]
    b = ((ref[j[good]] - pos[good]) * n).sum(1)
    weight = (1 - (d[good] / 0.75) ** 2) / np.sqrt(count[inverse])
    fits = []
    for k in range(3):
        mask = blocks == k
        if mask.sum() < 24 or len(np.unique(inverse[mask])) < 4:
            return []
        x = a[mask] * weight[mask, None]
        y = b[mask] * weight[mask]
        scale = np.linalg.norm(x, axis=0).clip(1e-6)
        x /= scale
        if np.linalg.cond(x) > 50:
            return []
        step = np.linalg.lstsq(x, y, rcond=None)[0] / scale
        fits.append(step)
    return np.stack(fits)


def agrees(fits, proposal):
    if len(fits) != 3 or np.linalg.norm(proposal) < 1e-7:
        return False
    norms = np.linalg.norm(fits, axis=1)
    target = np.linalg.norm(proposal)
    cosine = (fits @ proposal) / (norms.clip(1e-12) * target)
    return bool(np.all((cosine > 0.5) & (norms > 0.2 * target) & (norms < 3 * target)))


def prepare_polish(first, second):
    clouds = []
    for path in (first, second):
        cloud = read_cloud(path)
        if len(cloud.points) < 12:
            return []
        cloud.estimate_covariances(o3d.geometry.KDTreeSearchParamKNN(knn=12))
        # Retain the two tangent directions and suppress the normal direction.
        _, axes = np.linalg.eigh(np.asarray(cloud.covariances))
        normal = axes[:, :, 0]
        cloud.covariances = o3d.utility.Matrix3dVector(
            np.eye(3) - 0.98 * normal[:, :, None] * normal[:, None, :]
        )
        clouds.append(cloud)
    return clouds


def polish(first, second, seed, clouds=None):
    if clouds is None:
        clouds = prepare_polish(first, second)
    if not clouds:
        return seed
    fit = REG.registration_generalized_icp(
        *clouds,
        0.75,
        seed,
        REG.TransformationEstimationForGeneralizedICP(),
        REG.ICPConvergenceCriteria(max_iteration=8),
    )
    proposed = np.asarray(fit.transformation)
    if not np.isfinite(proposed).all() or fit.fitness <= 0:
        return seed
    angle = Rotation.from_matrix(proposed[:3, :3] @ seed[:3, :3].T).magnitude()
    if angle > np.deg2rad(2.0) or np.linalg.norm(proposed[:3, 3] - seed[:3, 3]) > 0.45:
        return seed
    return proposed


def view(path):
    cloud = read_cloud(path, 0.45)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=12))
    x = np.asarray(cloud.points).copy()
    n = np.asarray(cloud.normals).copy()
    cells = np.floor(x / 3).astype(int)
    _, idx = search.cells(cells, return_index=True)
    return x, n, idx, cells[idx] @ [13, 23, 37] % 4, cKDTree(x)


def evidence(a, b, poses):
    values = []
    for p in poses:
        sides = []
        for inv, (s, t) in enumerate(((a, b), (b, a))):
            x, n, idx, blocks, _ = s
            y, ny, _, _, tree = t
            rot, shift = p[:3, :3], p[:3, 3]
            pts = (x[idx] - shift) @ rot if inv else x[idx] @ rot.T + shift
            normal = n[idx] @ rot if inv else n[idx] @ rot.T
            d, j = tree.query(pts)
            ang = abs((normal * ny[j]).sum(1))
            plane = abs(((pts - y[j]) * ny[j]).sum(1))
            soft = np.maximum(1 - (d / 1.0) ** 2, 0) * np.maximum(1 - (plane / 0.45) ** 2, 0) * ang**2
            sides.append([soft[blocks == k].mean() if (blocks == k).any() else 0.0 for k in range(4)])
        values.append(sides)
    return np.asarray(values)


def support(a, b, pose):
    x, n, _, _, tx = a
    y, ny, _, _, ty = b
    R, t = pose[:3, :3], pose[:3, 3]
    moved = x @ R.T + t
    d, j = ty.query(moved)
    rev = tx.query((y - t) @ R)[1]
    valid = (rev[j] == np.arange(len(x))) & (d < 0.75) & (abs((n @ R.T * ny[j]).sum(1)) > 0.8)
    sx = x[valid]
    ry = y[j[valid]]
    scores = []
    for allpts, pts in ((x, sx), (y, ry)):
        allcells = search.cells(np.floor(allpts / 4).astype(int))
        cells = search.cells(np.floor(pts / 4).astype(int))
        block = lambda c: (c @ [11, 19, 31]) % 4
        scores.append(
            np.bincount(block(cells), minlength=4) / np.bincount(block(allcells), minlength=4).clip(1)
        )
    return np.array(scores), sx, ry
