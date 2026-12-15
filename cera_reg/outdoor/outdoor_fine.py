"""Cross-source fine affinities and predicted-region supervision."""

import math

import numpy as np

import torch
from torch import nn
from torch.nn import functional as F


class FineMatchingRepair(nn.Module):
    """Zero-initialized residual with shared, bidirectional patch attention."""

    def __init__(self, feature_dim=256, width=48):
        super().__init__()
        self.embed = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, width), nn.GELU())
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.null = nn.Parameter(torch.zeros(1, 1, width))
        self.residual = nn.Linear(2 * width, feature_dim, bias=False)
        nn.init.zeros_(self.residual.weight)

    def context(self, x, y, mask, prior):
        memory = torch.cat([y, self.null.expand(len(y), -1, -1)], dim=1)
        valid = F.pad(mask, (0, 1), value=True)
        affinity = self.query(x) @ self.key(memory).transpose(1, 2) / math.sqrt(x.shape[-1])
        affinity = affinity + F.pad(prior, (0, 1))
        context = affinity.masked_fill(~valid[:, None], float("-inf")).softmax(dim=-1) @ self.value(
            memory
        )
        return self.residual(torch.cat([x, context], dim=-1))

    def embed_patches(self, ref, src, ref_mask, src_mask, ref_points, src_points):
        return self.embed(ref), self.embed(src)

    def forward(self, ref, src, ref_mask, src_mask, ref_points=None, src_points=None):
        scale = math.sqrt(ref.shape[-1])
        original = ref @ src.transpose(1, 2) / scale
        a, b = self.embed_patches(ref, src, ref_mask, src_mask, ref_points, src_points)
        prior = F.normalize(ref, dim=-1) @ F.normalize(src, dim=-1).transpose(1, 2)
        update_ref = self.context(a, b, src_mask, prior) * ref_mask[..., None]
        update_src = self.context(b, a, ref_mask, prior.transpose(1, 2)) * src_mask[..., None]
        return (
            original
            + (update_ref @ src.transpose(1, 2) + (ref + update_ref) @ update_src.transpose(1, 2))
            / scale
        )


class LocalSelfAttentionFineMatching(FineMatchingRepair):
    """Add three within-patch attention heads before the existing cross-attention."""

    def __init__(self, *, coordinate_scale, use_metric):
        super().__init__()
        width = self.query.in_features
        self.use_metric = use_metric
        self.coordinate_scale = coordinate_scale
        self.register_buffer("radii_m", torch.tensor([0.6, 1.2, 2.4]), persistent=False)
        self.local_qkv = nn.Linear(width, 3 * width, bias=False)
        self.local_output = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.local_output.weight)

    def local_context(self, x, points, mask):
        patches, count, width = x.shape
        heads = len(self.radii_m)
        depth = width // heads
        q, k, v = self.local_qkv(x).reshape(patches, count, 3, heads, depth).permute(2, 0, 3, 1, 4)
        score = (q @ k.transpose(-2, -1)) / math.sqrt(depth)
        if self.use_metric:
            distance = torch.cdist(points, points, compute_mode="donot_use_mm_for_euclid_dist")
            radius = self.radii_m[None, :, None, None] * self.coordinate_scale
            score = score - 0.5 * (distance[:, None] / radius).square()
        score = score.masked_fill(~mask[:, None, None, :], -1e4)
        value = (score.softmax(-1) @ v).transpose(1, 2).reshape(patches, count, width)
        return x + self.local_output(value) * mask[..., None]

    def embed_patches(self, ref, src, ref_mask, src_mask, ref_points, src_points):
        return (
            self.local_context(self.embed(ref), ref_points, ref_mask),
            self.local_context(self.embed(src), src_points, src_mask),
        )


@torch.no_grad()
def choose_predicted_regions(ref, src, ref_mask, src_mask, src_centers, truth, *, spread_positive=False):
    """Take high-ranked positives and whole-negative regions across separate source cells."""
    aligned = src @ truth[:3, :3].T + truth[:3, 3]
    distance = torch.cdist(ref, aligned, compute_mode="donot_use_mm_for_euclid_dist")
    valid = ref_mask[:, :, None] & src_mask[:, None, :]
    positive = ((distance < 0.03) & valid).flatten(1).any(1)
    negative = ~((distance < 0.05) & valid).flatten(1).any(1)
    # The outdoor input is in 0.05-scaled coordinates. Each training cell spans 5 m.
    cells = torch.floor(src_centers / 0.25).long().cpu().tolist()

    def diverse(mask):
        picked, seen, spill = [], set(), []
        for i in torch.where(mask)[0].cpu().tolist():
            cell = tuple(cells[i])
            if cell in seen:
                spill.append(i)
            else:
                seen.add(cell)
                picked.append(i)
        return picked + spill

    pos, neg = diverse(positive), diverse(negative)
    if spread_positive and pos:
        # Start at the descriptor's first positive, then maximize distance to existing
        # representatives. Continue only while sampling a new 5 m source cell.
        first_by_cell = {}
        for i in pos:
            first_by_cell.setdefault(tuple(cells[i]), i)
        options = list(first_by_cell.values())
        points = src_centers[options]
        distances = torch.cdist(points, points).cpu().numpy()
        farthest = [0]
        spacing = distances[0].copy()
        spacing[0] = -1.0
        while len(farthest) < min(16, len(options)):
            i = int(spacing.argmax())
            farthest.append(i)
            spacing = np.minimum(spacing, distances[i])
            spacing[farthest] = -1.0
        selected = [options[i] for i in farthest]
        selected_set = set(selected)
        pos = selected + [i for i in pos if i not in selected_set]
    ids = pos[:16] + neg[:16]
    return (
        torch.tensor(ids, dtype=torch.long, device=src.device),
        distance[ids],
        len(pos[:16]),
        len(neg[:16]),
    )


def mixed_region_loss(result):
    """Average directional positive and negative losses independently per region."""
    scores, distance, ref_mask, src_mask, npos, nneg = result["outdoor_predicted"]
    zero = result["matching_scores"].sum() * 0.0
    if not len(scores):
        return zero, dict(pos_regions=0, neg_regions=0, positive_endpoints=0)
    point_scores = scores[:, :-1, :-1]
    valid = ref_mask[:, :, None] & src_mask[:, None, :]
    pos = valid & (distance < 0.03)
    hard_neg = valid & (distance >= 0.05)

    def per_region(values, mask):
        count = mask.sum(1)
        values = values.masked_fill(~mask, 0).sum(1) / count.clamp_min(1)
        return values.sum() / (count > 0).sum().clamp_min(1)

    def directional(logits, positive, negatives, dustbin, query):
        high_pos = logits.masked_fill(~positive, -1e4).amax(2)
        high_neg = logits.masked_fill(~negatives, -1e4).amax(2)
        matched = positive.any(2)
        # Margin against the highest-scoring wrong edge in the same query.
        rank = F.softplus(high_neg - high_pos + 0.5)
        pos_loss = per_region(-high_pos + 0.25 * rank, matched)
        rejects = query & ~positive.any((1, 2))[:, None]
        return pos_loss + 0.5 * per_region(-dustbin, rejects)

    loss = 0.5 * (
        directional(point_scores, pos, hard_neg, scores[:, :-1, -1], ref_mask)
        + directional(
            point_scores.transpose(1, 2),
            pos.transpose(1, 2),
            hard_neg.transpose(1, 2),
            scores[:, -1, :-1],
            src_mask,
        )
    )
    return loss, dict(
        pos_regions=npos,
        neg_regions=nneg,
        positive_endpoints=int(pos.any(1).sum().detach()),
    )
