"""Batch small CUDA decompositions without padding or changing the sample order."""
import os
import torch
import numpy as np

from .early_global_matching import rigid_fit


def spread(points, priority, limit, separation):
    """Use the original device norm in the floating-point boundary band."""
    coords = points.detach().cpu().numpy()
    seeds = []
    for j in priority.argsort(descending=True).tolist():
        if seeds:
            gap = np.linalg.norm(coords[j] - coords[seeds], axis=1).min()
            if gap < separation - 1.e-5:
                continue
            if gap <= separation + 1.e-5 and any(
                float((points[j] - points[k]).norm()) < separation for k in seeds
            ):
                continue
        seeds.append(j)
        if len(seeds) == limit:
            break
    return seeds


def members(rows, seeds, k, endpoints=None, priority=None):
    """Keep top-k tie order per row. Copy the selected positions once."""
    if not seeds:
        return []
    keys = rows if priority is None else priority
    orders = torch.stack([keys[i].topk(min(k, rows.shape[1])).indices for i in seeds])
    positive = rows[seeds].gather(1, orders) > 0
    choices = orders.masked_fill(~positive, -1).tolist()
    if endpoints is None:
        return [[j for j in row if j >= 0] for row in choices]
    pairs = torch.stack(endpoints, 1).tolist()
    result = []
    for order in choices:
        used_ref, used_src, chosen = set(), set(), []
        for j in order:
            if j < 0:
                continue
            a, b = pairs[j]
            if a not in used_ref and b not in used_src:
                used_ref.add(a)
                used_src.add(b)
                chosen.append(j)
        result.append(chosen)
    return result


def solve_many(groups):
    """Only the 3x3 matrices are batched. Keep variable-length reductions intact."""
    if not groups:
        return []
    if (not groups[0][0].is_cuda or groups[0][0].dtype != torch.float32
            or torch.is_grad_enabled() or os.getenv('CERA_SERIAL_SEEDS') == '1'):
        return [rigid_fit(x, y, w) for x, y, w in groups]
    centers, cov = [], []
    for x, y, w in groups:
        w = w.clamp(min=0)
        w = w / w.sum().clamp(min=1e-8)
        a = (x * w[:, None]).sum(0)
        b = (y * w[:, None]).sum(0)
        centers.append((a, b))
        cov.append((x - a).T @ ((y - b) * w[:, None]))
    h = torch.stack(cov)
    u, sv, vh = torch.linalg.svd(h)
    v, ut = vh.transpose(1, 2), u.transpose(1, 2)
    identity = torch.eye(3, device=h.device, dtype=h.dtype).expand(len(h), 3, 3).clone()
    identity[:, 2, 2] = torch.sign(torch.linalg.det(v @ ut))
    rotations = v @ identity @ ut
    poses = torch.eye(4, device=h.device, dtype=h.dtype).expand(len(h), 4, 4).clone()
    poses[:, :3, :3] = rotations
    # GEMV and batched GEMM differ by a few ULPs for translation.
    poses[:, :3, 3] = torch.stack([b - r @ a for r, (a, b) in zip(rotations, centers)])
    return list(zip(poses.unbind(), sv.unbind()))


def fit_seeds(src, ref, rows, seeds, groups, weights=None):
    """Fit independent ragged neighborhoods and restore per-seed validity."""
    live = [i for i, g in enumerate(groups) if len(g) >= 6]
    mask = [False] * len(groups)
    if not live:
        return [], mask
    lengths = [len(groups[i]) for i in live]
    ids = torch.tensor([j for i in live for j in groups[i]], device=src.device)
    index = torch.tensor([seeds[i] for i in live for _ in groups[i]], device=src.device)
    w = rows[index, ids]
    if weights is not None:
        w = w * weights[ids]
    triplets = list(zip(src[ids].split(lengths), ref[ids].split(lengths), w.split(lengths)))
    fits = solve_many(triplets)
    valid = torch.stack([(s[1] > 1.e-5) & torch.isfinite(t).all() for t, s in fits]).tolist()
    for i, ok in zip(live, valid):
        mask[i] = ok
    return [t for (t, _), ok in zip(fits, valid) if ok], mask
