"""Build spatially diverse hypotheses and rank them with directional probes."""

import os
import numpy as np
from scipy.spatial import cKDTree
import torch
from .constants import SCALE
from . import search
from geotransformer.modules.ops import apply_transform

CELL = 0.25
CELL_M = 5.0
RADII = (0.45, 0.75, 1.2)
STAGES = ("baseline", "earlier", "grid", "compatibility", "reserve")


def preserve(pose):
    """Remove only numerically identical poses, keeping an earlier strict solution."""
    _, first = np.unique(
        np.round(pose.detach().cpu().numpy().reshape(len(pose), -1), 5), axis=0, return_index=True
    )
    return sorted(first.tolist())


def local_early(lgr, captured, a, b, w, densities=None, *, defer=False):
    initial = captured[0].reshape(-1, 4, 4)
    d = residuals(a, b, initial) / SCALE
    score = []
    if densities is None:
        densities = [cell_weights(p)[0] for p in (a, b)]
    for rad in (0.45, 0.8, 1.5):
        support = (1 - (d / rad).square()).clamp_min(0)
        for density in densities:
            weight = density * w.sqrt()
            score.append(support @ weight / weight.sum().clamp_min(1e-8))
    ranks = torch.cat([s.topk(min(8, len(s))).indices for s in score])
    ids = list(dict.fromkeys(ranks.tolist()))
    selected = initial[ids]
    if defer:
        return selected, initial, len(ids)
    # Stress the truncation explicitly. Initial pose and all updates are retained.
    path = [selected]
    weight = (densities[0] * densities[1] * w).clamp_min(1e-12).sqrt()
    for rad in (1.2, 0.8, 0.5):
        path.append(refit(lgr, path[-1], a, b, weight, rad))
    return torch.cat(path), initial, len(ids)


def refit(lgr, poses, a, b, weights, radius):
    d = residuals(a, b, poses) / SCALE
    kernel = (1 - (d / radius).square()).clamp_min(0).square()
    weight = kernel * weights
    adequate = (weight > 0).sum(1) >= 3
    fit = lgr.procrustes(a.expand(len(poses), -1, -1), b.expand(len(poses), -1, -1), weight)
    return torch.where(adequate[:, None, None], fit, poses)


def reserve_edges(lgr, inputs, a, b, w):
    rp, sp, rm, sm, log_score, _ = inputs
    p = log_score.exp()
    original = lgr.compute_correspondence_matrix(p, rm, sm)
    valid = rm[:, :, None] & sm[:, None, :]
    row = torch.zeros_like(valid).scatter_(2, p.topk(min(5, p.shape[2]), 2).indices, True)
    col = torch.zeros_like(valid).scatter_(1, p.topk(min(5, p.shape[1]), 1).indices, True)
    options = (row | col) & valid & ~original & (p > 0.025)
    ix, iy, iz = options.nonzero(as_tuple=True)
    if not len(ix):
        return a, b, w
    # The reserve is only used for separate hypotheses. The old matches do not change.
    score = p[ix, iy, iz]
    keep = score.topk(min(1800, len(score))).indices
    joined = dict(
        src_corr_points=torch.cat([a, sp[ix[keep], iz[keep]]]),
        ref_corr_points=torch.cat([b, rp[ix[keep], iy[keep]]]),
        corr_scores=torch.cat([w, 0.65 * score[keep]]),
    )
    return balanced_pairs(joined)


def support_bank(lgr, seeds, a, b, w, densities=None, *, defer=False):
    if not len(seeds):
        return seeds
    # Use separate preselection lists by residual radius and endpoint side.
    d = residuals(a, b, seeds) / SCALE
    indices = []
    if densities is None:
        densities = [cell_weights(p)[0] for p in (a, b)]
    for radius in RADII:
        kernel = (1 - (d / radius).square()).clamp_min(0)
        for weight in densities:
            indices.append((kernel @ weight).topk(min(8, len(seeds))).indices)
    initial = seeds[list(dict.fromkeys(torch.cat(indices).tolist()))]
    weight = (densities[0] * densities[1] * w).clamp_min(1e-12).sqrt()
    if defer:
        return initial
    paths = [initial]
    for r in (0.9, 0.65, 0.45):
        paths.append(refit(lgr, paths[-1], a, b, weight, r))
    return torch.cat(paths)


def _joint_updates(lgr, initial, evidence):
    """Share small SVD transfers across four independent refinement paths."""
    from ..group_fit import fit_blocks
    active = [k for k in initial if len(initial[k])]
    tracks = {k: [seeds] for k, seeds in initial.items()}
    # The reserve path has different points. The others have different radii.
    schedule = {"earlier": (1.2, 0.8, 0.5)}
    for step in range(3):
        blocks, valid = [], []
        for key in active:
            x, y, mass = evidence[key]
            poses = tracks[key][-1]
            radius = schedule.get(key, (0.9, 0.65, 0.45))[step]
            d = residuals(x, y, poses) / SCALE
            weight = (1 - (d / radius).square()).clamp_min(0).square() * mass
            valid.append((weight > 0).sum(1) >= 3)
            blocks.append((x.expand(len(poses), -1, -1), y.expand(len(poses), -1, -1), weight))
        updates = fit_blocks(blocks, lgr.procrustes.eps, lgr.procrustes.weight_thresh)
        for key, ok, fit in zip(active, valid, updates):
            tracks[key].append(torch.where(ok[:, None, None], fit, tracks[key][-1]))
    return {k: torch.cat(v) for k, v in tracks.items()}


def candidate_bank(net, pred, captured, inputs, seed):
    a, b, w = balanced_pairs(pred)
    baseline, names = build_pool(net, pred, captured)
    if len(a) < 3 or len(captured) < 2:
        empty = baseline[:0]
        return {"baseline": baseline, **{k: empty for k in STAGES[1:]}}, {}, names
    out = {"baseline": baseline}
    densities = [cell_weights(p)[0] for p in (a, b)]
    grouped = (a.is_cuda and a.dtype == torch.float32 and not torch.is_grad_enabled()
               and os.getenv("CERA_SERIAL_UPDATES") != "1")
    local, all_initial, local_count = local_early(net.lgr, captured, a, b, w, densities, defer=grouped)
    out["earlier"] = local
    grid = cross_grid_seeds(net.lgr, a, b, w, seed, per_cell=8, draws=8192, max_seeds=1024)
    graph, _ = compatibility_seeds(net.lgr, a, b, w)
    aa, bb, ww = reserve_edges(net.lgr, inputs, a, b, w)
    additional, _ = compatibility_seeds(net.lgr, aa, bb, ww)
    out["grid"] = support_bank(net.lgr, grid, a, b, w, densities, defer=grouped)
    out["compatibility"] = support_bank(net.lgr, graph, a, b, w, densities, defer=grouped)
    reserve_density = [cell_weights(p)[0] for p in (aa, bb)] if len(additional) else None
    out["reserve"] = support_bank(net.lgr, additional, aa, bb, ww, reserve_density, defer=grouped)
    if grouped:
        shared = (a, b, (densities[0] * densities[1] * w).clamp_min(1e-12).sqrt())
        evidence = {k: shared for k in ("earlier", "grid", "compatibility")}
        if reserve_density:
            mass = (reserve_density[0] * reserve_density[1] * ww).clamp_min(1e-12).sqrt()
            evidence["reserve"] = (aa, bb, mass)
        out.update(_joint_updates(net.lgr, {k: out[k] for k in STAGES[1:]}, evidence))
    audit = dict(
        initial=all_initial,
        grid=grid,
        compatibility=graph,
        reserve=additional,
        local_count=local_count,
        reserve_edges=len(aa) - len(a),
    )
    return out, audit, names


def representatives(poses, labels, pred, cap):
    # Score fine correspondences already computed by the frozen model.
    # Interleave separate source pools before filling remaining slots.
    a, b, w = (pred[k] for k in ("src_corr_points", "ref_corr_points", "corr_scores"))
    move = a @ poses[:, :3, :3].transpose(1, 2) + poses[:, None, :3, 3]
    dist = (move - b).norm(dim=-1) / SCALE
    weight = w.sqrt()
    score = (1 - (dist / 0.6).square()).clamp_min(0) @ weight
    rank = score.argsort(descending=True, stable=True).tolist()
    paths = {}
    for index in rank:
        if index:
            paths.setdefault(labels[index], []).append(index)
    selected = [0]
    for n in range(max(map(len, paths.values()), default=0)):
        selected.extend(p[n] for p in paths.values() if n < len(p))
        if len(selected) >= cap:
            break
    return selected[:cap]


def pose_candidates(net, pred, steps, inputs, index):
    pools, _, _ = candidate_bank(net, pred, tuple(steps), inputs, index + 7823)
    poses = torch.cat(list(pools.values()))
    label = [name for name, values in pools.items() for _ in values]
    unique = preserve(poses)
    poses = poses[unique]
    close = pose_pair_ranking_shortlist(poses)
    return poses, close, [label[i] for i in unique]


def pose_change(poses):
    product = (poses[:, :3, :3] * poses[0, :3, :3]).sum((1, 2))
    angle = torch.acos(((product - 1) / 2).clamp(-1, 1)).rad2deg().cpu().numpy()
    shift = ((poses[:, :3, 3] - poses[0, :3, 3]).norm(dim=1) / SCALE).cpu().numpy()
    return angle, shift


def directional_next_score(probe, heads, angle, shift):
    by_side = np.column_stack([probe @ h for h in heads])
    by_side -= by_side[0].copy()
    return np.tanh(by_side.mean(1) / 2), (by_side > 0).sum(1), angle, shift


def residuals(a, b, t):
    return (apply_transform(a[None], t) - b[None]).norm(dim=2)


def pose_consensus_gate_choose(cache, min_agreement, max_angle, max_shift):
    gain, agreement, angle, shift = cache
    mask = (agreement >= min_agreement) & (angle <= max_angle) & (shift <= max_shift)
    mask[0] = True
    best = int(np.argmax(np.where(mask, gain, -np.inf)))
    return best, float(gain[best])


def dense_probes(pred, side):
    """Exclude the fitting point set and use sensor-frame spatial blocks."""
    xyz = pred[f"{side}_points"].cpu().numpy() / SCALE
    fine = pred[f"{side}_points_f"].cpu().numpy() / SCALE
    return make_probes(xyz, fine)


def make_probes(xyz, fine):
    dense = (
        xyz[cKDTree(fine).query(xyz, workers=search.workers(), distance_upper_bound=0.151)[0] > 0.15]
        if len(fine)
        else xyz
    )
    if len(dense) < 12:
        return None
    # Dense points are held out from the rigid fits, not the feature encoder.
    cell = np.floor(dense / 0.7).astype(np.int64)
    _, ids = search.cells(cell, return_index=True)
    cloud = dense[ids]
    if len(cloud) < 12:
        return None
    tree = cKDTree(cloud)
    neighborhoods = cloud[tree.query(cloud, k=8, workers=search.workers())[1]]
    centered = neighborhoods - neighborhoods.mean(1, keepdims=True)
    eigen, basis = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
    smooth = np.clip((eigen[:, 1] - eigen[:, 0]) / np.maximum(eigen[:, 2], 1e-8), 0, 1)
    cells = np.floor(cloud / 5).astype(np.int64)
    order = np.lexsort((np.arange(len(cloud)), -smooth))
    _, first = search.cells(cells[order], return_index=True)
    ids = np.sort(order[first])
    if len(ids) > 256:
        ids = ids[np.linspace(0, len(ids) - 1, 256).astype(int)]
    blocks = (cells[ids] @ [17, 31, 43]) % 3
    return cloud[ids], blocks, cloud, basis[:, :, 0], smooth, tree


def probe_scores(pred, candidates, views=None):
    if views is None:
        views = [dense_probes(pred, s) for s in ("src", "ref")]
    if any(v is None for v in views):
        return np.zeros((len(candidates), 72))
    r = candidates[:, :3, :3]
    t = candidates[:, :3, 3] / SCALE
    out = []
    for inverse in (False, True):
        query, blocks, *_ = views[inverse]
        _, _, cloud, normals, smooth, tree = views[not inverse]
        moved = (query[None] - t[:, None]) @ r if inverse else query @ r.transpose(0, 2, 1) + t[:, None]
        distance, near = tree.query(moved, distance_upper_bound=3.1)
        near[~np.isfinite(distance)] = -1
        plane = np.abs(((moved - cloud[near]) * normals[near]).sum(2))
        # Responses depend on distance and the radius only. The three
        # held-out regions use different masks on these same values.
        kernels = []
        near_smooth = smooth[near]
        for radius in (0.55, 1.0, 1.7):
            support = np.clip(1 - (distance / radius) ** 2, 0, 1)
            planar = support * np.clip(1 - (plane / (radius / 2)) ** 2, 0, 1) * near_smooth
            kernels.append((support, planar))
        for part in range(3):
            group = blocks == part
            # All candidates face the same reference mask, set by the native pose.
            common = group & (distance[0] < 3.0)
            for support, planar in kernels:
                for values in (support, planar):
                    out.append(values[:, group].mean(1) if group.any() else np.zeros(len(r)))
                    out.append(values[:, common].mean(1) if common.any() else np.zeros(len(r)))
    return np.stack(out, 1)


def pose_pair_ranking_shortlist(poses):
    cosine = ((poses[:, :3, :3] * poses[0, :3, :3]).sum((1, 2)) - 1) / 2
    rot = torch.acos(cosine.clamp(-1, 1)).rad2deg()
    shift = (poses[:, :3, 3] - poses[0, :3, 3]).norm(dim=1) / SCALE
    return ((rot <= 5) & (shift <= 1.0)).nonzero(as_tuple=True)[0]


def balanced_pairs(pred):
    a, b, w = (pred[k] for k in ("src_corr_points", "ref_corr_points", "corr_scores"))
    if len(a) == 0:
        return a, b, w
    # Lexicographic order is part of seeded sampling. NumPy lexsort preserves
    # full float coordinates without the many CUDA passes of unique(dim=0).
    if a.is_cuda and a.dtype == b.dtype == w.dtype == torch.float32 and not torch.is_grad_enabled():
        values = torch.cat((a, b, w[:, None]), 1).cpu().numpy()
        if np.isfinite(values).all():
            order = np.lexsort(values[:, 5::-1].T)
            rows = values[order]
            start = np.r_[0, 1 + np.flatnonzero((rows[1:, :6] != rows[:-1, :6]).any(1))]
            weights = np.maximum(np.maximum.reduceat(rows[:, 6], start), 0.)
            pairs = torch.from_numpy(rows[start, :6].copy()).to(a.device, non_blocking=True)
            scores = torch.from_numpy(weights).to(a.device, non_blocking=True)
            return pairs[:, :3], pairs[:, 3:], scores
    pair, inv = torch.unique(torch.cat([a, b], 1), dim=0, return_inverse=True)
    confidence = w.new_zeros(len(pair)).scatter_reduce_(0, inv, w, reduce="amax")
    return pair[:, :3], pair[:, 3:], confidence


def build_pool(net, pred, steps):
    native = pred["estimated_transform"]
    src, ref, w = (pred[key] for key in ("src_corr_points", "ref_corr_points", "corr_scores"))
    if len(src) < 3 or len(steps) < 2:
        return native[None], ["native"]
    initial, *iterations = steps
    if initial.ndim == 2:
        initial = initial[None]
    d = residuals(src, ref, initial) / SCALE
    broad = (d < 2).sum(1)
    tight = ((d < 0.6) * w).sum(1)
    winner = int(broad.argmax())
    selected = list(
        dict.fromkeys(
            [
                winner,
                *diverse_indices(initial, broad, 4),
                *diverse_indices(initial, tight, 4),
            ]
        )
    )
    robust = trajectory(net.lgr, initial[selected], src, ref, w)
    # Preserve the native and the intermediate winning path before adding alternate seeds.
    native_history = torch.stack(iterations[:-1])
    alternative = torch.cat([native_history, robust])
    labels = [f"native_iter_{i+1}" for i in range(len(native_history))]
    labels += [
        f"{'winner' if j == winner else 'other'}_robust_{step}" for j in selected for step in range(4)
    ]
    # Some early robust steps can be identical to the native endpoint; don't count duplicate poses twice.
    keep = ((alternative - native).abs().amax((1, 2)) > 1e-5).nonzero(as_tuple=True)[0].tolist()
    return torch.cat([native[None], alternative[keep]]), [
        "native",
        *(labels[j] for j in keep),
    ]


def cell_ids(x):
    return torch.unique(torch.floor(x / (CELL_M * SCALE)), dim=0, return_inverse=True)[1]


def balanced_edges(src, ref, confidence, budget=384, cell_cap=12, pair_cap=3):
    """Constrain quotas on both sensors and on each individual pair of cells."""
    # Equality is all the quotas use. XYZ tuples avoid four 3-D sorts.
    coords = torch.floor(torch.cat((src, ref)) / (CELL_M * SCALE)).tolist()
    src_ids, ref_ids = list(map(tuple, coords[:len(src)])), list(map(tuple, coords[len(src):]))
    order = confidence.argsort(descending=True, stable=True).tolist()
    src_total, ref_total, pair_total = {}, {}, {}
    chosen = []
    for i in order:
        a, b = src_ids[i], ref_ids[i]
        s, r, pair = src_total.get(a, 0), ref_total.get(b, 0), pair_total.get((a, b), 0)
        if s >= cell_cap or r >= cell_cap or pair >= pair_cap:
            continue
        chosen.append(i)
        src_total[a], ref_total[b], pair_total[a, b] = s + 1, r + 1, pair + 1
        if len(chosen) == budget:
            break
    return torch.tensor(chosen, device=src.device, dtype=torch.long)


def compatibility_seeds(lgr, src, ref, confidence):
    """Choose an anchor, then several non-redundant neighbors sharing rigid distances."""
    keep = balanced_edges(src, ref, confidence)
    a, b, w = src[keep], ref[keep], confidence[keep]
    if len(keep) < 3:
        return src.new_empty((0, 4, 4)), keep
    da, db = torch.cdist(a, a) / SCALE, torch.cdist(b, b) / SCALE
    sa, sb = (torch.floor(x / (CELL_M * SCALE)) for x in (a, b))
    mismatch = (da - db).abs()
    valid = (da >= 5) & (db >= 5) & (mismatch < 0.9)
    valid &= (sa[:, None] != sa[None]).any(-1) & (sb[:, None] != sb[None]).any(-1)
    # Use both endpoint geometry and confidence but avoid promoting the densest region alone.
    compatibility = torch.exp(-0.5 * (mismatch / 0.45).square()) * valid
    baseline_weight = torch.minimum(da, db).clamp(max=22) / 22
    quality = (w / w.max().clamp_min(1e-8)).sqrt()
    priority = compatibility * (0.5 + 0.5 * baseline_weight) * (0.5 + 0.5 * quality[None])
    order = priority.argsort(descending=True, dim=1, stable=True)[:, : min(12, len(keep))]

    # Enumerate neighbors for every anchor with tensor operations; the triangle rejects
    # collinear supports and pairs that are individually compatible with the anchor only.
    i, j = torch.triu_indices(order.shape[1], order.shape[1], offset=1, device=src.device)
    u, v = order[:, i], order[:, j]
    anchor = torch.arange(len(keep), device=src.device)[:, None]
    cross_src = torch.cross(a[u] - a[anchor], a[v] - a[anchor], dim=-1).norm(dim=-1) / SCALE**2
    cross_ref = torch.cross(b[u] - b[anchor], b[v] - b[anchor], dim=-1).norm(dim=-1) / SCALE**2
    usable = valid[anchor, u] & valid[anchor, v] & valid[u, v] & (cross_src >= 12) & (cross_ref >= 12)
    score = (priority[anchor, u] + priority[anchor, v] + compatibility[u, v]) * (
        0.75 + 0.25 * quality[:, None]
    )
    best = score.masked_fill(~usable, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :2]
    accepted = usable.gather(1, best)
    triples = torch.stack([anchor.expand_as(best), u.gather(1, best), v.gather(1, best)], -1)[accepted]
    if not len(triples):
        return src.new_empty((0, 4, 4)), keep
    triples = _unique_triples(triples.sort(dim=1).values, len(a))
    return lgr.procrustes(a[triples], b[triples]), keep


def _unique_triples(t, n):
    """Lexicographic order on the exact integer domain [0,n) cubed."""
    if n <= 0 or n > 2**21:
        return torch.unique(t, dim=0)
    rows = torch.unique((t[:, 0] * n + t[:, 1]) * n + t[:, 2], sorted=True)
    return torch.stack((rows // (n*n), (rows // n) % n, rows % n), 1)


def grids(x):
    return torch.floor(x / CELL).long()


def cell_weights(x):
    # Pack only bounded integer cells. The CPU helper falls back to a full
    # row comparison if a coordinate exceeds its exact packing range.
    cells = grids(x)
    if x.is_cuda:
        _, inv, freq = search.cells(cells.cpu().numpy(), return_inverse=True, return_counts=True)
        ids, counts = (torch.from_numpy(t).to(x.device, non_blocking=True) for t in (inv, freq))
    else:
        _, ids, counts = torch.unique(cells, dim=0, return_inverse=True, return_counts=True)
    return 1.0 / counts[ids].float(), ids, len(counts)


def cross_grid_seeds(lgr, a, b, w, seed, *, per_cell=4, draws=4096, max_seeds=512):
    if len(a) < 3:
        return a.new_empty((0, 4, 4))
    # Keep up to four high-confidence edges per source cell before compatibility sampling.
    # Stable grouping yields a rank inside each cell. Restore the global
    # confidence order before drawing triplets, including ties.
    order = w.argsort(descending=True, stable=True)
    cells = grids(a)[order].cpu().numpy()
    _, inv = search.cells(cells, return_inverse=True)
    inv = inv.reshape(-1)
    by_cell = np.argsort(inv, kind="stable")
    grouped = inv[by_cell]
    rank = np.arange(len(inv))
    start = np.maximum.accumulate(np.where(np.r_[True, grouped[1:] != grouped[:-1]], rank, 0))
    kept = np.sort(by_cell[rank-start < per_cell])
    ids = order[torch.from_numpy(kept).to(order.device)]
    x, y = a[ids], b[ids]
    da, db = torch.cdist(x, x), torch.cdist(y, y)
    compatible = (da > 5 * SCALE) & (db > 5 * SCALE) & ((da - db).abs() < 0.8 * SCALE)
    src_cells, dst_cells = grids(x), grids(y)
    for cell in (src_cells, dst_cells):
        compatible &= (cell[:, None] != cell[None, :]).any(-1)
    i, j = compatible.nonzero(as_tuple=True)
    if not len(i):
        return a.new_empty((0, 4, 4))
    rng = torch.Generator(device=a.device).manual_seed(seed)
    ij = torch.randint(len(i), (draws,), generator=rng, device=a.device)
    ii, jj = i[ij], j[ij]
    feasible = compatible[ii] & compatible[jj]
    viable = feasible.any(1)
    ids = viable.nonzero(as_tuple=True)[0]
    if not len(ids):
        return a.new_empty((0, 4, 4))
    ii, jj = ii[ids], jj[ids]
    probabilities = feasible[ids].float()
    kk = torch.multinomial(probabilities, 1, generator=rng)[:, 0]
    triplets = torch.stack([ii, jj, kk], 1).sort(dim=1).values
    triplets = _unique_triples(triplets, len(x))
    u, v = x[triplets[:, 1]] - x[triplets[:, 0]], x[triplets[:, 2]] - x[triplets[:, 0]]
    p, q = y[triplets[:, 1]] - y[triplets[:, 0]], y[triplets[:, 2]] - y[triplets[:, 0]]
    viable = (torch.cross(u, v, dim=-1).norm(dim=-1) > 10 * SCALE**2) & (
        torch.cross(p, q, dim=-1).norm(dim=-1) > 10 * SCALE**2
    )
    triplets = triplets[viable]
    if len(triplets) > max_seeds:
        sample = torch.randperm(len(triplets), generator=rng, device=a.device)[:max_seeds]
        triplets = triplets[sample]
    return lgr.procrustes(x[triplets], y[triplets]) if len(triplets) else a.new_empty((0, 4, 4))


def diverse_indices(poses, scores, limit):
    if not len(poses):
        return []
    mats = poses.cpu().numpy()
    order = scores.argsort(descending=True, stable=True).tolist()
    selected = []
    for i in order:
        if selected:
            prev = mats[selected]
            cos = ((prev[:, :3, :3] * mats[i, :3, :3]).sum((1, 2)) - 1.0) * 0.5
            near_rot = cos > np.cos(np.deg2rad(2))
            near_trans = np.linalg.norm(prev[:, :3, 3] - mats[i, :3, 3], axis=1) < 0.5 * SCALE
            if (near_rot & near_trans).any():
                continue
        selected.append(i)
        if len(selected) == limit:
            break
    return selected


def trajectory(lgr, seeds, a, b, w):
    poses = [seeds]
    r = residuals(a, b, seeds)
    balanced = cell_weights(a)[0]
    for radius in (2.0, 1.2, 0.8):
        weights = (1.0 - (r / (radius * SCALE)).square()).clamp_min(0.0).square() * w * balanced
        good = (weights > 0).sum(1) >= 3
        candidate = lgr.procrustes(a.expand(len(seeds), -1, -1), b.expand(len(seeds), -1, -1), weights)
        pose = torch.where(good[:, None, None], candidate, poses[-1])
        poses.append(pose)
        r = residuals(a, b, pose)
    return torch.stack(poses, 1).flatten(0, 1)
