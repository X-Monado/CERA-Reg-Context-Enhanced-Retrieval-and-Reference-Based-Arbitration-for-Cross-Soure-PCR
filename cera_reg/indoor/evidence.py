"""Exact cached descriptor lookups for the frozen indoor evidence heads."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from .accelerate import dot_table, nearest, library, aggregate
from cera_reg.retrieval import fused, cover_indices


def lookup(features, source, target, ids, *, on_device=False):
    # Preserve the per-descriptor float32 reduction used in the release.
    src, dst = features[source][ids], features[target]
    if src.is_cuda and src.shape[1] == 512 and src.dtype == torch.float32 and library() is not None:
        return dot_table(src.contiguous(), dst.contiguous(), on_device=on_device)
    src, dst = src.cpu().numpy(), dst.cpu().numpy()
    return np.stack([(dst * q).sum(axis=-1) for q in src])


def features(output, poses, context=None):
    points = [output[side + "_points_f"] for side in ("ref", "src")]
    descriptors = [torch.nn.functional.normalize(f, dim=1) for f in (fused(output) if context is None else context)]
    ids = [cover_indices(p, 128).cpu().numpy() for p in points]
    global_ids = [cover_indices(p, 64).cpu().numpy() for p in points]
    # On tiny clouds the FPS helper returns native order at some budgets.
    all_queries = [np.union1d(i, j) for i, j in zip(ids, global_ids)]
    reg = [
        torch.cdist(p[q], p[cover_indices(p, 8)]).argmin(1).cpu().numpy() for p, q in zip(points, ids)
    ]
    xyz = [p.cpu().numpy() for p in points]
    trees = [cKDTree(p) for p in xyz]
    global_sides = []
    regional_sides = []
    for s, d in ((1, 0), (0, 1)):
        indices = all_queries[s]
        gi, ri = np.searchsorted(indices, global_ids[s]), np.searchsorted(indices, ids[s])
        q = xyz[s][indices]
        direct = (len(q) == 128 and len(ri) == 128 and np.array_equal(ri[:64], gi)
                  and points[s].dtype == points[d].dtype == torch.float32
                  and points[d].is_cuda and poses.dtype == np.float32
                  and hasattr(library(), "csr_aggregate"))
        dots = lookup(descriptors, s, d, indices, on_device=direct)
        fast = (
            len(q) == 128
            and len(ri) == 128
            and np.array_equal(ri[:64], gi)
            and dots.dtype in (np.float32, torch.float32)
            and points[s].dtype == torch.float32
            and poses.dtype == np.float32
            and points[d].is_cuda
            and points[d].dtype == torch.float32
            and hasattr(library(), "csr_aggregate")
        )
        if fast:
            mapping = torch.as_tensor(
                np.concatenate((ri, reg[s])), device=points[d].device, dtype=torch.int32
            )
            dots = torch.as_tensor(dots, device=points[d].device)
        column = np.arange(len(q))
        globals_ = []
        regions = []
        block = 8192 if fast else 512
        for start in range(0, len(poses), block):
            t = poses[start : start + block]
            rot = t[:, :3, :3]
            shift = t[:, None, :3, 3]
            moved = q[None] @ rot.transpose(0, 2, 1) + shift if s == 1 else (q[None] - shift) @ rot
            if fast:
                stats = aggregate(moved, points[d], trees[d], dots, mapping)
                globals_.append(stats[:, :10])
                regions.append(stats[:, 10:].reshape(-1, 8, 4))
                continue
            dist, nn = nearest(moved, points[d], trees[d])
            cosine = dots[column, nn]
            dd, cc = dist[:, gi].copy(order="C"), cosine[:, gi].copy(order="C")
            stats = [(dd < r).mean(1) for r in (0.025, 0.05, 0.1, 0.2)]
            stats.extend(np.minimum(np.quantile(dd, [0.25, 0.5, 0.75], axis=1), 1.0))
            stats.extend(
                [
                    cc.mean(1),
                    np.quantile(cc, 0.25, axis=1),
                    (cc * np.exp(-0.5 * (dd / 0.1) ** 2)).mean(1),
                ]
            )
            globals_.append(np.stack(stats, axis=1))
            dd, cc = dist[:, ri], cosine[:, ri]
            support = np.exp(-0.5 * (dd / 0.1) ** 2)
            by_region = []
            for k in range(8):
                mask = reg[s] == k
                if mask.any():
                    by_region.append(
                        np.stack(
                            [
                                (dd[:, mask] < 0.1).mean(1),
                                support[:, mask].mean(1),
                                (support[:, mask] * cc[:, mask]).mean(1),
                                (dd[:, mask] < 0.025).mean(1),
                            ],
                            axis=1,
                        )
                    )
                else:
                    by_region.append(np.zeros((len(t), 4)))
            regions.append(np.stack(by_region, 1))
        global_sides.append(np.concatenate(globals_))
        regional_sides.append(np.concatenate(regions))
    x, y = global_sides
    global_feats = np.concatenate((x, y, np.minimum(x, y), abs(x - y)), axis=1).astype("float32")
    region = np.stack(regional_sides, 1)
    for d in range(2):
        region[:, d] = region[:, d, np.argsort(-region[-1, d, :, 1], kind="stable")]
    return global_feats, region.reshape(len(poses), -1).astype("float32")
