"""In-memory candidate fitting and held-out spatial verification.

The forward and reverse branches share surfaces only within this input pair.
No predictions or transforms are loaded from disk.
"""

import numpy as np
import open3d as o3d
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import os


def spatial_query(tree, moved, k, radius):
    workers = max(1, min(8, int(os.getenv("CERA_GRAPH_THREADS", "1"))))
    return tree.query(
        moved, k=k, distance_upper_bound=radius, workers=workers if len(moved) > 1500 else 1
    )


def cell_weights(x, y):
    weights = []
    for xyz in (x, y):
        cell = np.ascontiguousarray(np.floor(xyz / 0.15), dtype=np.int64)
        _, inv, n = np.unique(cell.view("V24").ravel(), return_inverse=True, return_counts=True)
        weights.append(1 / n[inv])
    return np.sqrt(weights[0] * weights[1])


def update(x, y, weights, seed):
    p = seed.copy()
    for radius in (0.15, 0.10, 0.075):
        d = np.linalg.norm(x @ p[:3, :3].T + p[:3, 3] - y, axis=1)
        w = weights * np.maximum(1 - (d / radius) ** 2, 0.0) ** 2
        if np.count_nonzero(w) > 5:
            w /= w.sum()
            cx, cy = w @ x, w @ y
            u, s, v = np.linalg.svd((x - cx).T @ (w[:, None] * (y - cy)))
            if s[1] < 1e-6:
                break
            sign = np.sign(np.linalg.det(v.T @ u.T))
            p = np.eye(4)
            p[:3, :3] = v.T @ np.diag([1, 1, sign]) @ u.T
            p[:3, 3] = cy - p[:3, :3] @ cx
    return p


def held_out_update(x, y, confidence, start):
    """Fit on separate source cells, compare with the seed on held-out cells."""
    if len(x) < 24:
        return start
    cells = np.floor(x / 0.15).astype(np.int64)
    val = (cells @ np.array([7, 17, 29])) % 3 == 0
    if min(val.sum(), (~val).sum()) < 12:
        return start
    w = cell_weights(x, y) * np.sqrt(np.maximum(confidence, 1e-8))
    p = update(x[~val], y[~val], w[~val], start)

    def assess(p):
        residual = np.linalg.norm(x[val] @ p[:3, :3].T + p[:3, 3] - y[val], axis=1)
        scores = [
            np.average(np.maximum(1.0 - (residual / r) ** 2, 0.0) ** 2, weights=w[val])
            for r in (0.05, 0.1, 0.15)
        ]
        return np.array(scores), residual < 0.10

    initial, _ = assess(start)
    score, mask = assess(p)
    if mask.sum() < 12 or len(np.unique(cells[val][mask], axis=0)) < 4:
        return start
    change = score - initial
    if change.mean() <= 0.002 or min(change) < -0.002:
        return start
    return p


def match(x, y, fx, fy, seed):
    # Restrict descriptor retrieval to a physical neighborhood of the seed.
    # Both original coordinates and descriptor rows keep the same IDs thereafter.
    moved = x @ seed[:3, :3].T + seed[:3, 3]
    tree = cKDTree(y)
    fx = F.normalize(fx, dim=1)
    fy = F.normalize(fy, dim=1)
    ids = []
    js = []
    scores = []
    ds, js_all = spatial_query(tree, moved, min(24, len(y)), 0.30)
    for start in range(0, len(x), 1024):
        d, j = ds[start : start + 1024], js_all[start : start + 1024]
        if d.ndim == 1:
            d, j = d[:, None], j[:, None]
        ok = np.isfinite(d)
        q, k = np.nonzero(ok)
        if not len(q):
            continue
        i = q + start
        jj = j[q, k]
        cos = (fx[i] * fy[jj]).sum(1).cpu().numpy()
        s = cos - 0.15 * (d[q, k] / 0.30) ** 2
        ids.append(i)
        js.append(jj)
        scores.append(s)
    if not ids:
        return seed, 0, False
    i, j, s = map(np.concatenate, (ids, js, scores))
    a = np.full(len(x), -np.inf)
    b = np.full(len(y), -np.inf)
    np.maximum.at(a, i, s)
    np.maximum.at(b, j, s)
    keep = (s == a[i]) & (s == b[j])
    order = np.flatnonzero(keep)
    order = order[np.argsort(-s[order], kind="stable")[:5000]]
    X, Y = x[i[order]], y[j[order]]
    if len(X) < 12:
        return seed, len(X), False
    cells = np.floor(X / 0.15).astype(np.int64)
    val = (cells @ np.array([7, 17, 29])) % 3 == 0
    if min(val.sum(), (~val).sum()) < 6:
        return seed, len(X), False
    w = cell_weights(X, Y) * np.maximum((1.0 + s[order]) / 2, 1e-6)
    p = update(X[~val], Y[~val], w[~val], seed)

    def scores(t):
        d = np.linalg.norm(X[val] @ t[:3, :3].T + t[:3, 3] - Y[val], axis=1)
        return np.array(
            [
                np.average(np.maximum(1.0 - (d / r) ** 2, 0.0) ** 2, weights=w[val])
                for r in (0.05, 0.10, 0.15)
            ]
        )

    delta = scores(p) - scores(seed)
    accepted = bool(delta.mean() > 0.002 and min(delta) >= -0.002)
    return (p if accepted else seed), len(X), accepted


def alternatives(x, y, fx, fy, anchor):
    tree = cKDTree(y)
    moved = x @ anchor[:3, :3].T + anchor[:3, 3]
    a = []
    b = []
    weights = []
    fx, fy = F.normalize(fx, dim=1), F.normalize(fy, dim=1)
    ds, js_all = spatial_query(tree, moved, min(80, len(y)), 0.60)
    # Compute descriptor similarities in larger tiles, then keep the original
    # 128-query traversal order to preserve tie breaks when assigning cells.
    ds = ds.reshape(len(x), -1)
    js_all = js_all.reshape(len(x), -1)
    for start in range(0, len(x), 1024):
        d, ids = ds[start : start + 1024], js_all[start : start + 1024]
        row, col = np.nonzero(np.isfinite(d))
        if not len(row):
            continue
        sim = (fx[start + row] * fy[ids[row, col]]).sum(1).cpu().numpy()
        scores = np.full(d.shape, -np.inf)
        scores[row, col] = sim - 0.06 * (d[row, col] / 0.60) ** 2
        ranks = np.full((len(d), 4), -1, np.int64)
        mass = np.zeros((len(d), 4))
        for rank in range(4):
            pos = scores.argmax(axis=1)
            best = scores[np.arange(len(d)), pos]
            loc = np.flatnonzero(np.isfinite(best))
            if not len(loc):
                break
            chosen = ids[loc, pos[loc]]
            ranks[loc, rank] = chosen
            mass[loc, rank] = np.maximum((1 + best[loc]) * 0.5, 0.001) ** 6
            if rank != 3:
                yy = y[np.minimum(ids[loc], len(y) - 1)]
                excludes = np.linalg.norm(yy - y[chosen, None], axis=2) < 0.09
                scores[loc] = np.where(excludes, -np.inf, scores[loc])
        for base in range(0, len(d), 128):
            r, idx = np.nonzero(ranks[base : base + 128].T >= 0)
            if len(idx):
                idx += base
                a.append(start + idx)
                b.append(ranks[idx, r])
                weights.append(mass[idx, r])
    if not a:
        return x[:0], y[:0], np.zeros(0)
    a, b, w = np.concatenate(a), np.concatenate(b), np.concatenate(weights)
    # Allocate one confident match per source cell per round before spending the remaining budget.
    order = np.argsort(-w, kind="stable")
    _, inv = np.unique(np.floor(x[a[order]] / 0.15), axis=0, return_inverse=True)
    grouped = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(inv[grouped])) + 1]
    level = np.empty(len(order), int)
    level[grouped] = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    chosen = order[np.argsort(level, kind="stable")[:5000]]
    return x[a[chosen]], y[b[chosen]], w[chosen]


def source_cells(x):
    return np.floor(x / 0.15).astype(np.int64)


def partition(x):
    return (source_cells(x) @ np.array([7, 17, 29])) % 3 == 0


def pick_regions(x, confidence, n):
    cells = source_cells(x)
    order = np.argsort(-confidence, kind="stable")
    _, idx = np.unique(cells[order], axis=0, return_index=True)
    reps = order[np.sort(idx)[:n]]
    if len(reps) < min(n, len(x)):
        extra = order[~np.isin(order, reps)][: n - len(reps)]
        reps = np.r_[reps, extra]
    return reps


def pose_from_edges(x, y, w):
    if len(x) < 3 or w.sum() <= 0:
        return None
    w = w / w.sum()
    a, b = w @ x, w @ y
    u, s, v = np.linalg.svd((x - a).T @ (w[:, None] * (y - b)))
    if s[1] < 1e-6:
        return None
    v[-1] *= np.sign(np.linalg.det(v.T @ u.T))
    p = np.eye(4)
    p[:3, :3] = v.T @ u.T
    p[:3, 3] = b - p[:3, :3] @ a
    return p


def generate(raw):
    x, y, w = raw
    keep = ~partition(x)
    x, y, w = x[keep], y[keep], w[keep]
    if len(x) < 8:
        return []
    reps = pick_regions(x, w, 512)
    a, b = x[reps], y[reps]
    sx, sy = cdist(a, a), cdist(b, b)
    common = np.maximum(1 - (abs(sx - sy) / 0.10) ** 2, 0.0) * ((sx > 0.12) & (sy > 0.12))
    graph = common * (common @ common)
    score = graph.sum(1) * np.sqrt(np.maximum(w[reps], 0))
    seeds = pick_regions(a, score, 32)
    out = []
    base_weights = cell_weights(x, y) * np.sqrt(np.maximum(w, 1e-8))
    for j in seeds:
        rank = graph[j] * np.sqrt(np.maximum(w[reps], 0))
        indices = np.argsort(-rank, kind="stable")[:32]
        good = indices[rank[indices] > 0]
        p = pose_from_edges(a[good], b[good], rank[good])
        if p is not None:
            out.append(update(x, y, base_weights, p))
    return out


def evidence(raw):
    x, y, w = raw
    mask = partition(x)
    x, y, w = x[mask], y[mask], w[mask]
    if not len(x):
        return lambda p: 0.0
    # Density balance in both sensor frames to prevent repeated matches from making a single surface decisive.
    w = cell_weights(x, y) * np.sqrt(np.maximum(w, 1e-8))

    values = {}

    def score(p):
        key = p.tobytes()
        if key in values:
            return values[key]
        d = np.linalg.norm(x @ p[:3, :3].T + p[:3, 3] - y, axis=1)
        values[key] = float(
            np.mean(
                [
                    np.average(np.maximum(1 - (d / r) ** 2, 0.0) ** 2, weights=w)
                    for r in (0.075, 0.15, 0.30)
                ]
            )
        )

        return values[key]

    return score


def metric_surfaces(clouds, i):
    seed = 7351 + i
    parts = []
    for cloud in clouds:
        p = np.asarray(cloud.points)
        if len(p) > 30000:
            p = p[np.random.RandomState(seed).permutation(len(p))[:30000]]
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))
        q = np.asarray(pc.voxel_down_sample(0.15).points)
        if len(q) > 1536:
            q = q[np.random.RandomState(seed).choice(len(q), 1536, replace=False)]
        parts.append((q, cKDTree(p)))
    (y, tree_y), (x, tree_x) = parts

    cache = {}

    def score(p):
        key = p.tobytes()
        if key in cache:
            return cache[key]
        r, t = p[:3, :3], p[:3, 3]
        forward = tree_y.query(x @ r.T + t, distance_upper_bound=0.20)[0]
        reverse = tree_x.query((y - t) @ r, distance_upper_bound=0.20)[0]
        cache[key] = np.array(
            [
                np.mean(np.maximum(1 - (d / rad) ** 2, 0.0))
                for d in (forward, reverse)
                for rad in (0.10, 0.20)
            ]
        )
        return cache[key]

    return score


def choose(anchor, proposals, measures, surface):
    """Require joint support; sparse geometry only ranks precomputed poses."""
    base = np.array([m(anchor) for m in measures])
    initial = surface(anchor)
    quality = 0.0
    best = anchor
    tag = "anchor"
    ranked = []
    for name, p in proposals:
        e = np.array([m(p) for m in measures])
        delta = e - base
        if delta.mean() <= 0.002 or min(delta) < -0.002:
            continue
        ranked.append((float(delta.mean()), name, p))
    for feature, name, p in sorted(ranked, key=lambda v: -v[0])[:6]:
        geom = surface(p) - initial
        if geom.mean() <= 0.001 or min(geom) < -0.005:
            continue
        merit = feature + geom.mean()
        if merit > quality:
            quality, best, tag = merit, p, name
    return best, tag


def _has_three_cells(points):
    # Stop the support check as soon as three distinct occupied cells exist.
    if len(points) < 3:
        return False
    cells = source_cells(points)
    flat = np.ascontiguousarray(cells).view("V24").ravel()
    first = np.flatnonzero(flat != flat[0])
    return bool(len(first) and np.any(flat[first] != flat[first[0]]))


def translations(x, y, c, anchor):
    # Each real correspondence votes for one translation at the predicted rotation.
    train = ~partition(x)
    a, b, w = x[train], y[train], np.sqrt(np.maximum(c[train], 1e-8))
    delta = b - (a @ anchor[:3, :3].T + anchor[:3, 3])
    valid = np.linalg.norm(delta, axis=1) < 0.8
    a, b, w, delta = a[valid], b[valid], w[valid], delta[valid]
    if len(delta) < 6:
        return []
    w *= cell_weights(a, b)
    centers = [np.zeros(3)]
    for offset in (0.0, 0.5):
        key = np.floor(delta / 0.12 + offset).astype(int)
        _, ix = np.unique(key, axis=0, return_inverse=True)
        votes = np.bincount(ix, weights=w)
        for j in np.argsort(-votes)[:8]:
            members = ix == j
            if members.sum() >= 3:
                centers.append(np.average(delta[members], axis=0, weights=w[members]))
    result = []
    for center in centers:
        for radius in (0.18, 0.12):
            d = np.linalg.norm(delta - center, axis=1)
            weights = w * np.maximum(1 - (d / radius) ** 2, 0.0) ** 2
            if np.count_nonzero(weights) < 6:
                break
            center = np.average(delta, axis=0, weights=weights)
        src = a[np.linalg.norm(delta - center, axis=1) < 0.12]
        if not _has_three_cells(src):
            continue
        if any(np.linalg.norm(center - prev) < 0.025 for prev in result):
            continue
        result.append(center)
    return result


def oriented_cloud(cloud, seed, query_offset=0, query_budget=2048):
    pc = cloud
    if len(pc.points) > 30000:
        pc = pc.select_by_index(np.random.RandomState(seed).permutation(len(pc.points))[:30000].tolist())
    pts = np.asarray(pc.points)
    tree = cKDTree(pts)
    d, ind = tree.query(pts, k=min(len(pts), 16))
    neighbors = pts[ind]
    neighbors -= neighbors.mean(1, keepdims=True)
    eigen, axes = np.linalg.eigh(neighbors.transpose(0, 2, 1) @ neighbors)
    stability = np.clip((eigen[:, 1] - eigen[:, 0]) / np.maximum(eigen[:, 2], 1e-8), 0, 1)
    normals = axes[:, :, 0]
    # One observed point nearest the center of each occupied cell.
    cell = np.floor(pts / 0.15)
    dist = ((pts / 0.15 - cell - 0.5) ** 2).sum(1)
    order = np.argsort(dist, kind="stable")
    _, first = np.unique(cell[order], axis=0, return_index=True)
    q = order[first]
    if len(q) > query_budget:
        q = q[np.random.RandomState(seed + query_offset).choice(len(q), query_budget, replace=False)]
    return pts, tree, normals, stability, q


def verify_sides(r, t, src, ref):
    a, _, na, sa, q = src
    b, tree, nb, sb, _ = ref
    moved = a[q] @ r.T + t
    dist, j = tree.query(moved, distance_upper_bound=0.25)
    return _agreement(moved, dist, j, r, na, sa, q, b, nb, sb)


def _agreement(moved, dist, j, r, na, sa, q, b, nb, sb):
    good = np.isfinite(dist)
    j = np.minimum(j, len(b) - 1)
    normal = np.abs(np.sum((na[q] @ r.T) * nb[j], axis=1))
    reliability = np.sqrt(sa[q] * sb[j])
    agreement = 1.0 - reliability * (1.0 - normal**2)
    # Point-to-plane residual helps when source and target sample the same tangent plane differently.
    height = np.abs(np.sum((moved - b[j]) * nb[j], axis=1))
    score = (
        agreement
        * np.exp(-0.5 * (height / 0.06) ** 2)
        * np.maximum(1.0 - (dist / 0.25) ** 2, 0.0)
        * good
    )
    return float(score.mean())


def angle_degrees(first, second):
    relative = first[:3, :3].T @ second[:3, :3]
    return float(np.rad2deg(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))))


def translation_vote(raw, anchor, surface):
    x, y, w = raw
    candidates = translations(x, y, w, anchor)
    # Validate on other feature cells; require agreement between observed surfaces in both directions.
    val = partition(x)
    weights = cell_weights(x[val], y[val]) * np.sqrt(np.maximum(w[val], 1e-8)) if val.any() else None

    def score(t):
        if weights is None:
            return 0.0
        residual = np.linalg.norm(x[val] @ t[:3, :3].T + t[:3, 3] - y[val], axis=1)
        return np.average(np.maximum(1 - (residual / 0.15) ** 2, 0.0) ** 2, weights=weights)

    base = surface(anchor)
    feat = score(anchor)
    best = anchor
    best_gain = 0.002
    for delta in candidates:
        p = anchor.copy()
        p[:3, 3] += delta
        g = surface(p) - base
        f = score(p) - feat
        if f < -0.002 or min(g) < -0.002:
            continue
        gain = g.mean() + 0.25 * f
        if gain > best_gain:
            best_gain, best = gain, p
    return best


def local_fit(raw, anchor, native, surface):
    x, y, c = raw
    learned = evidence(raw)
    base = surface(anchor)
    orig = native(anchor)
    local = learned(anchor)
    props = [("anchor_fit", anchor)]
    for d in translations(x, y, c, anchor):
        q = anchor.copy()
        q[:3, 3] += d
        props.append(("shift", q))
    train = ~partition(x)
    w = cell_weights(x[train], y[train]) * np.sqrt(np.maximum(c[train], 1e-8))
    best = anchor
    top = 0.002
    for k, p in props:
        for name0, t in [(k, p), (k + "_fit", update(x[train], y[train], w, p))]:
            l = learned(t) - local
            prior = native(t) - orig
            if l < -0.002 or prior < -0.005:
                continue
            ds = surface(t) - base
            if min(ds) < -0.005:
                continue
            merit = ds.mean() + 0.25 * l + 0.25 * prior
            if merit > top:
                best, top = t, merit
    return best


def fit_chain(raw, anchor, original, local_fit_pose, native, surface):
    if np.array_equal(anchor, original):
        return local_fit_pose
    x, y, c = raw
    own = evidence(raw)
    initial = [own(anchor), native(anchor)]
    base = surface(anchor)
    train = ~partition(x)
    w = cell_weights(x[train], y[train]) * np.sqrt(np.maximum(c[train], 1e-8))
    proposals = [anchor]
    for d in translations(x, y, c, anchor):
        q = anchor.copy()
        q[:3, 3] += d
        proposals.append(q)
    best = anchor
    top = 0.002
    for p in proposals:
        for t in (p, update(x[train], y[train], w, p)):
            local = own(t) - initial[0]
            support = native(t) - initial[1]
            if local < -0.002 or support < -0.005:
                continue
            geom = surface(t) - base
            value = geom.mean() + 0.25 * (local + support)
            if min(geom) >= -0.005 and value > top:
                top, best = value, t
    return best


def fusion(anchor, candidates, metrics, surface):
    initial = surface(anchor)
    base = np.array([m(anchor) for m in metrics])
    chosen = anchor
    score = 0.002
    for p in candidates:
        if np.array_equal(anchor, p):
            continue
        features = np.array([m(p) for m in metrics]) - base
        geom = surface(p) - initial
        if min(features) < -0.002 or min(geom) < -0.005:
            continue
        value = geom.mean() + 0.25 * features.mean()
        if value > score:
            chosen, score = p, value
    return chosen


def _support_batch(poses, src, ref, backward):
    """Batch tree queries while preserving each pose's original arithmetic."""
    a, _, na, sa, q = src
    b, tree, nb, sb, _ = ref
    transforms = [(p[:3, :3], p[:3, 3]) for p in poses]
    if backward:
        transforms = [(r.T, -r.T @ t) for r, t in transforms]
    moved = np.stack([a[q] @ r.T + t for r, t in transforms])
    dist, j = spatial_query(tree, moved.reshape(-1, 3), 1, 0.25)
    return [
        _agreement(x, d, idx, r, na, sa, q, b, nb, sb)
        for (r, t), x, d, idx in zip(
            transforms, moved, dist.reshape(len(poses), -1), j.reshape(len(poses), -1)
        )
    ]


def orient(anchor, poses, measures, clouds, cache=None):
    if cache is None:
        cache = {}
    feature = np.mean([m(anchor) for m in measures])
    choices = []
    missing = {anchor.tobytes(): anchor} if anchor.tobytes() not in cache else {}
    for _, p in poses:
        if np.array_equal(anchor, p):
            continue
        ev = np.mean([m(p) for m in measures]) - feature
        if ev < -0.01:
            continue
        key = p.tobytes()
        if key not in cache:
            missing[key] = p
        choices.append((key, p, ev))
    if not choices:
        return anchor
    if missing:
        batch = list(missing.values())
        fwd = _support_batch(batch, clouds[1], clouds[0], False)
        rev = _support_batch(batch, clouds[0], clouds[1], True)
        cache.update(zip(missing, np.stack((fwd, rev), axis=1)))
    base = cache[anchor.tobytes()]
    top, best = 0.004, anchor
    for key, p, ev in choices:
        ds = cache[key] - base
        val = ds.mean() + 0.25 * ev
        if min(ds) >= -0.003 and ev >= -0.01 and val > top:
            top, best = val, p
    return best


def build_surfaces(clouds, index, cached):
    # Preserve independent capped samples and their original order in each branch.
    coarse = cached or [pc.voxel_down_sample(0.03) for pc in clouds]
    return metric_surfaces(coarse, index), [oriented_cloud(pc, 7351 + index) for pc in coarse]


def prepare_forward(surfaces, anchor, edges, local):
    """All CPU evidence independent of the reverse network prediction."""
    raw = tuple(a.astype(float) for a in edges)
    surface, _ = surfaces
    native = evidence(raw)
    forward = [("community", p) for p in generate(raw)]
    single = choose(anchor, forward, [native], surface)[0]
    vote = translation_vote(raw, anchor, surface)
    first = fusion(anchor, [single, vote], [native], surface)
    fitted = None
    if local is not None:
        local = tuple(a.astype(float) for a in local)
        fitted = local_fit(local, anchor, native, surface)
    return native, forward, single, vote, first, local, fitted


def solve(surfaces, index, anchor, edges, reverse, reverse_edges, local, prepared=None):
    """Rank each direction first, then protect the forward pose against large jumps."""
    surface, oriented = surfaces
    if prepared is None:
        prepared = prepare_forward(surfaces, anchor, edges, local)
    native, forward, single, vote, first, local, fitted = prepared
    rev = tuple(a.astype(float) for a in reverse_edges)
    measures = [native, evidence(rev)]
    backward = [("reverse", reverse), ("reverse_fit", held_out_update(*rev, reverse))]
    dual = choose(anchor, [("community", single)] + backward, measures, surface)[0]
    proposals = forward + [("translation_votes", vote), ("single_fusion", first)]
    if local is not None:
        second = fusion(anchor, [single, vote, dual], measures, surface)
        proposals.append(("local_alternatives", fitted))
        chain = fit_chain(local, second, anchor, fitted, measures[0], surface)
        b = proposals + backward + [("chain_dual", chain)]
    else:
        a, b = proposals, proposals + backward
    cache = {}
    both = orient(anchor, b, measures, oriented, cache)
    # The forward-only reranking matters only on a large dual-direction jump.
    if angle_degrees(anchor, both) > 45:
        if local is not None:
            left = (
                chain
                if np.array_equal(first, second)
                else fit_chain(local, first, anchor, fitted, measures[0], surface)
            )
            a = proposals + [("chain_single", left)]
        fwd = orient(anchor, a, measures[:1], oriented, cache)
        if angle_degrees(fwd, both) > 15:
            return fwd
    return both
