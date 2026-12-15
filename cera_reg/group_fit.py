"""Group the host SVD across independent hypotheses, not their reductions."""

import torch


def fit_blocks(blocks, eps=1e-5, threshold=0.0):
    """Each input block holds a separate B x N x 3 batch, with its own B and N.

    Keep reductions and matrix-vector products in their original shapes. This
    matters for cuBLAS dispatch, particularly when one block has B=1.
    """
    if not blocks:
        return []
    moments, centers, sizes = [], [], []
    for src, ref, w in blocks:
        sizes.append(len(src))
        w = torch.where(w < threshold, torch.zeros_like(w), w)
        w = (w / (w.sum(1, keepdim=True) + eps)).unsqueeze(2)
        a = (src * w).sum(1, keepdim=True)
        b = (ref * w).sum(1, keepdim=True)
        moments.append((src - a).transpose(1, 2) @ (w * (ref - b)))
        centers.append((a.transpose(1, 2), b.transpose(1, 2)))
    h = torch.cat(moments)
    u, _, v = torch.svd(h.cpu())
    ut = u.transpose(1, 2)
    fix = torch.eye(3, dtype=h.dtype).expand(len(h), 3, 3).clone()
    fix[:, -1, -1] = torch.sign(torch.det(v @ ut))
    # Keep the same column-major SVD factor layout after the transfer.
    packed = torch.stack((u, v.transpose(1, 2), fix)).to(h.device, non_blocking=True)
    rotations = packed[1].transpose(1, 2) @ packed[2] @ packed[0].transpose(1, 2)
    out = torch.eye(4, dtype=h.dtype, device=h.device).expand(len(h), 4, 4).clone()
    out[:, :3, :3] = rotations
    out[:, :3, 3:4] = torch.cat([b - r @ a for (a, b), r in zip(centers, rotations.split(sizes))])
    return out.split(sizes)


def fit_subsets(reg, ref, src, weights, subsets):
    """Run the independent robust updates in lockstep, keeping each subset's order."""
    if not subsets:
        return []

    def points(i):
        return src[i][None], ref[i][None], weights[i][None]

    transforms = [t[0] for t in fit_blocks([points(i) for i in subsets])]
    active = list(range(len(subsets)))
    for step in range(reg.num_refinement_steps):
        # The release refines on every subset's original data, in subset order.
        masks = []
        for k in active:
            i, t = subsets[k], transforms[k]
            trans = t[:3, 3].unsqueeze(0)
            moved = (src[i] - trans) @ t[:3, :3].T + trans
            masks.append(torch.linalg.norm(ref[i] - moved, dim=1) < reg.acceptance_radius)
        lengths = [len(m) for m in masks]
        idx = torch.cat(masks).nonzero(as_tuple=True)[0]
        counts = torch.stack([m.sum() for m in masks]).tolist()
        offset, next_ids, blocks = 0, [], []
        for k, ids, length in zip(active, idx.split(counts), lengths):
            if len(ids) >= reg.correspondence_threshold:
                next_ids.append(k)
                blocks.append(points(subsets[k][ids - offset]))
            offset += length
        if not blocks:
            break
        for k, t in zip(next_ids, fit_blocks(blocks)):
            transforms[k] = t[0]
        active = next_ids
    return transforms
