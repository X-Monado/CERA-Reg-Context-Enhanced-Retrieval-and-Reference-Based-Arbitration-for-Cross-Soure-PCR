"""Frozen outdoor selection, hypothesis pools and shared feature inference."""

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from .constants import SCALE
from .arbitration import (
    candidate_recheck_shortlist,
    guarded_fusion_evaluate,
    joint_replay_choose,
    joint_replay_measure,
    margin_calibration_prediction,
    margin_calibration_select,
    metric_pose,
    nominations,
    path,
    probability,
    propose,
    recommend,
    representative,
    select_candidate,
    selector,
    selector_agreement_select,
    summarize_final_polish_select,
)
from .candidates import (
    cell_weights,
    directional_next_score,
    pose_candidates,
    pose_change,
    pose_consensus_gate_choose,
    probe_scores,
    representatives,
)


class FrozenBackend:
    """Load pre-fitted scoring heads without accessing the validation set."""

    def __init__(self, weights):
        self.__dict__.update(weights)

    def select(self, short, mixed, polished):
        trials, signals = short
        a = (
            int(
                nominations(
                    {"scores": signals[1:].tolist()},
                    self.margin["weights"],
                    self.margin["winner"]["settings"],
                )
            )
            + 1
        )
        b = select_candidate({"scores": signals[1:].tolist()}, self.fixed) + 1
        base = selector({"scores": signals[1:].tolist()}, self.margin, self.fusion, self.fixed)
        lead = list(dict.fromkeys(i for i in (a, b) if i))
        lead_scores = np.pad(signals[lead], ((0, 0), (0, 5)))
        scores = np.concatenate((np.zeros((1, 11)), lead_scores, mixed[1][1:]))
        hybrid_poses = np.concatenate((trials[[0, *lead]], mixed[0][1:]))
        old = lead.index(base) + 1 if base else 0
        row = dict(scores=scores, old=old)
        lin = propose(row, self.linear["kind"], self.linear_weights, self.linear["rule"])
        values = margin_calibration_prediction([row], self.tree)[0]
        other = margin_calibration_select(row, values, self.tree_rule)
        idx = selector_agreement_select(row, lin, other, self.scheme)
        prob = probability([row], self.success)[0]
        idx = recommend(row, prob, idx, self.confidence["rule"])

        polish_mask = polished[1][:, -2] > 0
        evidence = polished[1][polish_mask, :8]
        adjustment = summarize_final_polish_select(
            {"evidence": evidence.tolist()}, self.polish, self.polish_weights
        )
        anchor = idx
        if idx == old and adjustment >= 0:
            anchor = len(hybrid_poses) + len(trials) - 1 + adjustment

        updates = np.zeros((len(evidence), 11))
        updates[:, :6] = evidence[:, :6] + scores[old, :6]
        updates[:, 2] = evidence[:, 2]
        updates[:, 6:10] = evidence[:, [6, 7, 4, 5]]
        all_scores = np.concatenate((scores, np.pad(signals[1:], ((0, 0), (0, 5))), updates))
        sources = np.zeros((len(all_scores), 2))
        sources[: len(scores), 0] = 1.0
        sources[len(scores) + len(trials) - 1 :, 1] = 1.0
        poses = np.concatenate((hybrid_poses, trials[1:], polished[0][polish_mask]))
        selector_row = dict(x=np.c_[all_scores, sources])
        rows = representative([selector_row], [anchor])
        selected = guarded_fusion_evaluate(rows, self.last_model, self.last["rule"])[0]
        return poses[selected], poses, selected


def capped_pool(net, pred, steps, incoming, index, heads, rule, probes=None):
    all_poses, close, labels = pose_candidates(net, pred, steps, incoming, index)
    near = all_poses[close]
    keep = representatives(near, [labels[j] for j in close.tolist()], pred, 32)
    poses = near[keep]
    a, b = pose_change(poses)
    observed = directional_next_score(probe_scores(pred, poses.cpu().numpy(), probes), heads, a, b)
    nominated, gain = pose_consensus_gate_choose(
        observed, rule["agreement"], rule["angle"], rule["shift"]
    )
    return (
        metric_pose(poses),
        observed[0],
        nominated if gain > rule["margin"] else 0,
        metric_pose(all_poses),
        labels,
    )


def refine_seed(views, seed, spec, fallback):
    modes = ("rotation", *fallback.get("fallback", ()))
    fitted = {}
    options = joint_replay_measure(views, seed, modes, fitted_cache=fitted)
    choice = joint_replay_choose({"options": options}, spec["rotation"], fallback)
    if choice == "base":
        return seed
    return fitted[choice] if choice in fitted and choice != "stable" else path(views, seed, choice)


def global_options(predictions, pools, anchor, compare_sources=False, *, diagnostics=True):
    """Pre-rank local hypotheses without the 5 degree proximity restriction."""
    poses = np.concatenate([p[3] for p in pools])
    rotations = Rotation.from_matrix(anchor[:3, :3].T @ poses[:, :3, :3]).magnitude()
    displacement = np.linalg.norm(poses[:, :3, 3] - anchor[:3, 3], axis=1)
    distant = (rotations > np.deg2rad(5.0)) | (displacement > 1.0)
    poses = poses[distant]
    if not len(poses):
        return {}

    correspondence = []
    for pred in predictions:
        src, ref, quality = [pred[key] for key in ("src_corr_points", "ref_corr_points", "corr_scores")]
        if not len(src):
            correspondence.append(np.zeros(len(poses)))
            continue
        weights = torch.stack(
            [cell_weights(side)[0] * quality.clamp_min(0).sqrt() for side in (src, ref)]
        )
        weights /= weights.sum(1, keepdim=True).clamp_min(1e-8)
        scores = []
        for chunk in np.array_split(poses, (len(poses) + 95) // 96):
            p = src.new_tensor(chunk)
            moved = src @ p[:, :3, :3].transpose(1, 2) + SCALE * p[:, None, :3, 3]
            error = (moved - ref).norm(dim=-1) / SCALE
            support = (1 - (error / 0.8).square()).clamp_min(0)
            scores.append((support @ weights.T).min(1).values.cpu().numpy())
        correspondence.append(np.concatenate(scores))
    score = np.max(correspondence, axis=0)
    ranked = np.argsort(-score, kind="stable")
    orders = {"global": (ranked, 4)}
    if compare_sources:
        families = np.concatenate([p[4] for p in pools])[distant]
        first = {}
        for j in ranked:
            first.setdefault(families[j], j)
        diverse = list(dict.fromkeys([*first.values(), *ranked]))
        orders = {"score8": (ranked, 8), "source8": (diverse, 8)}
    result = {}
    for name, (order, budget) in orders.items():
        choices = candidate_recheck_shortlist(poses, order, anchor, limit=budget + 1)[1:]
        if len(choices):
            result[name] = (
                choices,
                probe_alternatives(predictions[0], anchor, choices) if diagnostics else None,
            )
    return result


def probe_alternatives(points, anchor, choices):
    scaled = np.concatenate((anchor[None], choices))
    scaled[:, :3, 3] *= SCALE
    probes = probe_scores(points, scaled).reshape(len(scaled), 2, 3, 3, 2, 2)
    # Compare independently sampled spatial blocks with common full-block masks.
    support = probes[:, :, :, 1, :, 0]
    gain = support[1:] - support[:1]
    minimum_gain = gain.mean(2).min(1)
    votes = (gain[:, :, :, 0] > 0).sum(2).min(1)
    coverage = support[1:, :, :, 0].mean(2).min(1)
    return np.c_[minimum_gain, votes, coverage]
