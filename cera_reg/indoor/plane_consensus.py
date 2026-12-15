"""Refit frozen descriptor pairs with local plane axes and two spatial partitions.

Both normal lookups are within a single sensor observation. Cross-sensor
closest points are never used to update the pose. Surface queries only
compare a fixed list of hypotheses. Coordinates are in metres.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def local_frames(z, surface):
    points, tree, normals, reliability, _ = surface
    u, index = tree.query(z)
    return normals[index], reliability[index] * np.exp(-0.5 * (u / 0.06) ** 2)


def cells(p):
    return np.floor(p / 0.15).astype(np.int64)


def balance(p):
    _, a, b = np.unique(
        np.ascontiguousarray(cells(p)).view("V24").ravel(), return_inverse=True, return_counts=True
    )
    return b[a].astype(float)


def locked_edges(groups, src, ref, start):
    # One permissive spatial crop. No cross-cloud nearest-neighbour update.
    edges = []
    for x, y, c in groups:
        e = np.linalg.norm(x @ start[:3, :3].T + start[:3, 3] - y, axis=1)
        sel = (e < 0.5) & (c > 0)
        if not sel.any():
            continue
        x = x[sel].astype(float)
        y = y[sel].astype(float)
        c = c[sel].astype(float)
        w = np.sqrt(c / np.maximum(1e-10, np.median(c)))
        w /= np.sqrt(balance(x) * balance(y))
        edges.append((x, y, w))
    if not edges:
        return
    x, y, w = map(np.concatenate, zip(*edges))
    if len(x) < 20:
        return
    nx, sx = local_frames(x, src)
    ny, sy = local_frames(y, ref)
    return x, y, w, nx, ny, sx, sy


def support(a, b, t):
    p, _, n, rel, q = a
    v, tree, m, conf, _ = b
    moved = p[q] @ t[:3, :3].T + t[:3, 3]
    d, ind = tree.query(moved, distance_upper_bound=0.25)
    ind = np.minimum(ind, len(v) - 1)
    normal = np.sum(n[q] @ t[:3, :3].T * m[ind], 1)
    agreement = 1 - np.sqrt(rel[q] * conf[ind]) * (1 - normal**2)
    h = ((moved - v[ind]) * m[ind]).sum(1)
    return np.array(
        [
            np.mean(agreement * np.exp(-0.5 * (h / r) ** 2) * np.maximum(0, 1 - (d / dmax) ** 2))
            for r, dmax in [(0.06, 0.25), (0.025, 0.15)]
        ]
    )


def evaluate(src, ref, pose):
    return np.vstack((support(src, ref, pose), support(ref, src, np.linalg.inv(pose))))


def axis_fit(pack, seed, axis_weight=1.0):
    if pack is None:
        return seed
    x, y, w, nx, ny, sx, sy = pack
    pose = seed.copy()
    for dist, sigma, theta in (
        (0.38, 0.10, 0.34),
        (0.3, 0.065, 0.25),
        (0.26, 0.045, 0.20),
        (0.22, 0.035, 0.15),
        (0.2, 0.025, 0.12),
    ):
        r, t = pose[:3, :3], pose[:3, 3]
        a = x @ r.T + t
        e = y - a
        s = nx @ r.T
        cosine = (ny * s).sum(1)
        target = ny * np.where(cosine < 0.0, -1.0, 1.0)[:, None]
        angle = np.cross(s, target)
        dotabs = np.abs(cosine)
        # Use a wide spatial kernel to avoid letting tangential sampling bias the orientation.
        wt = w * np.maximum(0.0, 1.0 - (e * e).sum(1) / dist**2) ** 2
        if np.count_nonzero(wt) < 16:
            return seed
        center = np.average(a, axis=0, weights=wt)
        arm = a - center
        radius = max(0.2, np.sqrt(np.average((arm**2).sum(1), weights=wt)))
        h = (target * e).sum(1)
        planes = wt * sy * (1 - sx * (1 - dotabs**2)) / (1 + (h / sigma) ** 2)
        jac = np.column_stack((np.cross(arm, target) / radius, target))
        lhs = jac.T @ (planes[:, None] * jac)
        rhs = jac.T @ (planes * h)
        weights = planes * sx / (1 + 2 * (1 - dotabs) / theta**2)
        # A normal correspondence constrains only rotations transverse to its own axis.
        lhs[:3, :3] += axis_weight * (np.eye(3) * weights.sum() - s.T @ (weights[:, None] * s))
        rhs[:3] += axis_weight * radius * (angle.T @ weights)
        # Keep weakly observable motions near the input estimate.
        lhs += np.eye(6) * wt.sum() * 0.01
        v = np.linalg.solve(lhs, rhs)
        dr = Rotation.from_rotvec(v[:3] / radius).as_matrix()
        pose[:3, :3] = dr @ r
        pose[:3, 3] = dr @ (t - center) + center + v[3:]
    return pose


def blend(base, proposal, strength):
    t = base.copy()
    u = Rotation.from_matrix(proposal[:3, :3] @ base[:3, :3].T).as_rotvec()
    t[:3, :3] = Rotation.from_rotvec(strength * u).as_matrix() @ base[:3, :3]
    t[:3, 3] += strength * (proposal[:3, 3] - base[:3, 3])
    return t


def orientation(pack, p):
    x, y, w, nx, ny, sx, sy = pack
    cos = np.abs(((nx @ p[:3, :3].T) * ny).sum(1))
    weight = w * sx * sy
    return float(
        weight @ (1 / (1 + 2 * (1 - np.minimum(1.0, cos)) / 0.15**2)) / max(1.0e-10, weight.sum())
    )


def refine(seed, edges, src, ref):
    pack = locked_edges(edges, src, ref, seed)
    if pack is None:
        return seed, dict(
            poses=[seed] * 4, scores=np.zeros((4, 2, 2)), selected=0, spread=0.0, angle_gain=0.0
        )
    x = pack[0]
    # Two disjoint 30 cm checkerboard partitions test the stability of the proposed motion.
    group = (np.floor(x / 0.30).astype(np.int64) @ np.array([17, 23, 7])) % 2 == 0
    plane = axis_fit(pack, seed, 0)
    joint = axis_fit(pack, seed, 0.20)
    q = src[0][src[4]]
    spread = np.inf
    if min(group.sum(), (~group).sum()) >= 32:
        a, b = [axis_fit(tuple(z[mask] for z in pack), seed, 0.2) for mask in (group, ~group)]
        diff = q @ (a[:3, :3] - b[:3, :3]).T + a[:3, 3] - b[:3, 3]
        spread = float(np.sqrt((diff * diff).sum(1).mean()))
    poses = [seed, plane, joint, blend(seed, plane, 0.5)]
    scores = np.array([evaluate(src, ref, p) for p in poses])
    delta = scores.mean(2) - scores[0].mean(1)
    agree = np.linalg.norm(
        Rotation.from_matrix(plane[:3, :3] @ joint[:3, :3].T).as_rotvec()
    ) < np.deg2rad(2)
    gain = orientation(pack, joint) - orientation(pack, seed)
    # Require direction agreement before taking a full step. The backup uses only plane offsets.
    if spread < 0.10 and agree and gain > 0 and delta[2].min() >= -0.01:
        j = 2
    elif delta[3].min() >= -0.003 and delta[3].mean() > 0.002:
        j = 3
    else:
        j = 0
    return poses[j], dict(poses=poses, scores=scores, selected=j, spread=spread, angle_gain=gain)
