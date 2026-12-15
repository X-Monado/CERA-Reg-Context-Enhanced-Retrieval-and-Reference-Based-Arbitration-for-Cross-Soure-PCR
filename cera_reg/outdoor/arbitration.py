"""Score local updates and select between the two fine heads."""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

RADII = (0.35, 0.60, 1.0)
from .constants import SCALE
from . import search, accelerate

MODES = ("joint", "rotation", "translation", "symmetric")


def cached_fusion_signal(data, model):
    return np.asarray([r["features"] for r in data]) @ model["w"] + model["b"]


def chosen(r, estimate, rule):
    if r["same"] or rule is None:
        return False
    kind, threshold, confirm = rule
    d = r["gain"]
    if kind == "ridge":
        return bool(estimate > threshold and (not confirm or (d[0] >= -0.002 and d[1] >= 0)))
    return bool(d[0] > threshold and (not confirm or (d[1] >= 0 and d[3] >= -0.005)))


def encode(data):
    f = np.asarray(data, dtype=float).reshape(-1, 6)
    if not len(f):
        return np.empty((0, 12))
    gain, plane, votes, evidence, angle, shift = f.T
    return np.c_[
        gain,
        plane,
        votes / 3,
        evidence,
        np.log1p(angle),
        np.log1p(shift),
        np.minimum(gain, plane),
        np.sign(gain) * np.sqrt(np.abs(gain)),
        np.sign(plane) * np.sqrt(np.abs(plane)),
        gain * votes / 3,
        gain * np.log1p(angle),
        evidence * votes / 3,
    ]


def nominations(row, weights, settings):
    if settings is None or not row["scores"]:
        return -1
    floor, votes, protection = settings
    features = np.asarray(row["scores"])
    pred = encode(features) @ weights
    g, p, v, m, angle, shift = features.T
    far = angle >= 10.0
    # Larger moves require agreement on both surface and learned correspondences.
    admissible = np.where(
        far,
        (g > 0.04) & (p > 0.015) & (m > 0.008) & (v == 3),
        (angle <= 5) & (shift <= 0.95) & (v >= votes),
    )
    if protection:
        admissible &= (g > 0) & ((p > 0) | (m > 0.005))
    chosen = int(np.argmax(np.where(admissible, pred, -1e8)))
    return chosen if admissible[chosen] and pred[chosen] > floor else -1


def geometry(points, poses, pitch, *, global_only=False):
    """Measure common support with cell balance and normal agreement."""
    values = []
    for side, (q, target) in enumerate((points, points[::-1])):
        x = q["points"]
        r, t = poses[:, :3, :3], poses[:, :3, 3]
        y = (x - t[:, None]) @ r if side else x @ r.transpose(0, 2, 1) + t[:, None]
        d, k = search.batch_nearest(q, target, poses, y, pitch, inverse=side)
        rotated = q["normal"] @ (r if side else r.transpose(0, 2, 1))
        fused = accelerate.support(q, target, y, rotated, d, k, pitch, global_only, search.workers())
        if fused is not None:
            values.append(fused)
            continue
        n = target["normal"][k]
        z = np.abs(np.sum((y - target["points"][k]) * n, axis=2))
        aligned = np.abs(np.sum(rotated * n, axis=2))
        rel = q["rel"] * target["rel"][k]
        normal = 1 - rel + rel * aligned**2
        dist = np.maximum(1 - (d / pitch) ** 2, 0)
        planar = dist * np.maximum(1 - (z / (pitch * 0.5)) ** 2, 0) * normal
        # Each comparison shares the union of the baseline/candidate overlap.
        mask = (d < 1.6) | (d[0] < 1.6)
        weights = q["weight"][None] * mask
        groups = [np.ones(len(x), dtype=bool)]
        if not global_only:
            groups += [q["split"] == i for i in range(3)]
        values.append(
            np.stack(
                [
                    np.stack(
                        [
                            (weights[:, g] * u[:, g]).sum(1) / np.maximum(weights[:, g].sum(1), 1e-12)
                            for u in (dist, planar)
                        ],
                        axis=1,
                    )
                    for g in groups
                ],
                axis=1,
            )
        )
    return np.asarray(values).transpose(1, 0, 2, 3)


def candidate_recheck_shortlist(poses, score_order, base, limit=7):
    selected = [base]
    # Keep different transformation modes while bounding the dense verification cost.
    for j in score_order:
        p = poses[j]
        if any(
            np.linalg.norm(p[:3, 3] - k[:3, 3]) < 0.09
            and np.trace(p[:3, :3].T @ k[:3, :3]) > 1 + 2 * np.cos(np.deg2rad(0.35))
            for k in selected
        ):
            continue
        selected.append(p)
        if len(selected) == limit:
            break
    return np.asarray(selected)


def candidate_recheck_options(views, predictions, anchor, alternate, poses, rank):
    merged = np.concatenate((alternate[None], poses))
    # Retain the competing output and the highest-ranked distinct original candidates.
    order = np.r_[0, 1 + np.argsort(-rank, kind="stable")]
    set_a = candidate_recheck_shortlist(merged, order, anchor)
    e = geometry(views, set_a, 0.65)
    support = e.mean((1, 2, 3))
    # Refine only one strong alternative with the same surface objective for every input.
    best = np.argmax(support[1:]) + 1 if len(support) > 1 else 0
    add = path(views, set_a[best], "joint")
    trials = np.concatenate((set_a, add[None])) if not np.array_equal(add, set_a[best]) else set_a
    geom = geometry(views, trials, 0.52)
    angle = Rotation.from_matrix(anchor[:3, :3].T @ trials[:, :3, :3]).magnitude() * 180 / np.pi
    shift = np.linalg.norm(trials[:, :3, 3] - anchor[:3, 3], axis=1)
    corr = np.asarray([match_evidence(pred, trials) for pred in predictions])
    change = geom - geom[:1]
    # Use per-probe averages plus a veto for concentrated improvements.
    goodness = change[:, :, 0, 0].min(1)
    plane = change[:, :, 0, 1].min(1)
    votes = (change[:, :, 1:, 0] > 0).sum(2).min(1)
    match = (corr[:, :, [1, 4, 7]] - corr[:, :1, [1, 4, 7]]).mean((0, 2))
    sig = np.stack((goodness, plane, votes, match, angle, shift), axis=1)
    return trials, sig


def select_candidate(row, controls):
    if controls is None or not row["scores"]:
        return -1
    margin, allowed_angle, allowed_shift, min_votes, use_plane, check_match = controls
    choices = []
    for index, (gain, plane, votes, match, angle, shift) in enumerate(row["scores"]):
        # Keep a separate stringent condition for large disagreements.
        local = angle <= allowed_angle and shift <= allowed_shift
        far = (
            angle >= 10
            and gain > max(0.045, 4 * margin)
            and plane > 0.015
            and votes == 3
            and match > 0.008
        )
        if (local or far) and gain > margin and votes >= min_votes:
            if (not use_plane or plane > 0) and (not check_match or match > -0.005):
                choices.append((gain + (0.5 * plane if use_plane else 0.0), index))
    return max(choices)[1] if choices else -1


def synchronized_step(views, pose, radius, hold=None):
    a, b, normals, w, blocks = correspondences(views, pose, radius)
    use = w > 1e-8
    if hold is not None:
        use &= (blocks != hold).all(1)
    if use.sum() < 16:
        return pose
    a, b, normals, w = a[use], b[use], normals[use], w[use]
    pivot = np.average(a, axis=0, weights=w)
    x = a - pivot
    scale = max(1.0, np.sqrt(np.average((x * x).sum(1), weights=w)))
    skew = np.cross(np.eye(3)[None], x[:, None], axis=2).transpose(0, 2, 1) / scale
    field = np.concatenate((skew, np.broadcast_to(np.eye(3), skew.shape)), axis=2)
    # Couple point-to-plane precision with a weak point-to-point term on tangent axes.
    plane = np.einsum("ni,nij->nj", normals, field) * np.sqrt(w)[:, None]
    offset = b - a
    y = np.sum(offset * normals, axis=1) * np.sqrt(w)
    weak = np.sqrt(0.13 * w)
    A = np.concatenate((plane, (field * weak[:, None, None]).reshape(-1, 6)))
    Y = np.r_[y, (offset * weak[:, None]).reshape(-1)]
    H = A.T @ A
    q = np.linalg.solve(H + max(np.trace(H), 1e-8) * 0.012 * np.eye(6), A.T @ Y)
    q[:3] /= scale
    if np.linalg.norm(q[:3]) > np.deg2rad(2.5) or np.linalg.norm(q[3:]) > 0.38:
        return pose
    rot = Rotation.from_rotvec(q[:3]).as_matrix()
    out = pose.copy()
    out[:3, :3] = rot @ pose[:3, :3]
    out[:3, 3] = rot @ (pose[:3, 3] - pivot) + pivot + q[3:]
    return out


def verify(views, poses, radius):
    """Return separate weak-side distance and plane improvements for each holdout."""
    return geometry(views, poses, radius)


def symmetric(views, seed):
    for radius in (0.75, 0.53, 0.36):
        seed = synchronized_step(views, seed, radius)
    return seed


def selector(original, margin, fusion, fixed):
    a = int(nominations(original, margin["weights"], margin["winner"]["settings"]))
    b = int(select_candidate(original, fixed))
    f = np.asarray([[0.0] * 6] + original["scores"])
    x, y = f[a + 1], f[b + 1]
    z = encode(f) @ margin["weights"]
    descriptor = np.r_[y - x, z[b + 1] - z[a + 1], x[:4], y[:4]].tolist()
    sample = dict(same=a == b, gain=(y - x).tolist(), features=descriptor)
    estimate = cached_fusion_signal([sample], fusion["model"])[0]
    return b + 1 if chosen(sample, estimate, fusion["winner"]["rule"]) else a + 1


def build_options(original, margin, fusion, fixed):
    def options(views, predictions, anchor, alternate, poses, rank):
        trials, base_signal = original(views, predictions, anchor, alternate, poses, rank)
        selected = selector(dict(scores=base_signal[1:].tolist()), margin, fusion, fixed)
        start = trials[selected]
        replacements = paths(views, [start] * 3, MODES[:3]) + [symmetric(views, start)]
        ref = np.asarray([start] + replacements)
        e = verify(views, ref, 0.52)
        changes = e - e[:1]
        c = np.asarray([match_evidence(p, ref) for p in predictions])
        match = (c[:, :, [1, 4, 7]] - c[:, :1, [1, 4, 7]]).mean((0, 2))
        move = np.linalg.norm(ref[:, :3, 3] - start[:3, 3], axis=1)
        angle = Rotation.from_matrix(start[:3, :3].T @ ref[:, :3, :3]).magnitude() * 180 / np.pi
        features = np.c_[
            changes[:, :, 0, 0].min(1),
            changes[:, :, 0, 1].min(1),
            (changes[:, :, 1:, 0] > 0).sum(2).min(1),
            match,
            angle,
            move,
            changes[:, :, 1:, 0].min((1, 2)),
            e[:, :, 0, 0].min(1),
        ]
        # The extra options are appended after the exact reproduction of the previous list.
        base_signal = np.c_[base_signal, np.zeros((len(base_signal), 3))]
        flags = np.r_[np.zeros(len(trials)), np.arange(1.0, 5.0)]
        return (
            np.concatenate((trials, ref[1:])),
            np.c_[
                np.concatenate((base_signal, np.c_[features[1:], np.ones(4)])),
                flags,
                np.full(len(flags), selected),
            ],
        )

    return options


def representative(data, base):
    all_rows = []
    for r, i in zip(data, base):
        x = r["x"]
        dx = x - x[i]
        a = x[:, :6]
        # Compare the same minimum bilateral evidence and candidate motion.
        simple = np.c_[
            dx[:, :6],
            a[:, :4],
            np.maximum(a[:, 4], 0),
            a[:, 5],
            dx[:, 0] * dx[:, 1],
            a[:, 2] * dx[:, 1],
            x[:, 11:],
        ]
        all_rows.append(dict(signals=a, design=simple, delta=dx, old=i))
    return all_rows


def guarded_fusion_evaluate(rows, m, rule):
    base = [r["old"] for r in rows]
    if rule is None:
        return base
    scaler, net = m
    x = np.concatenate([r["design"] for r in rows])
    splits = np.cumsum([len(r["design"]) for r in rows])[:-1]
    predictions = np.split(net.predict(scaler.transform(x)), splits)
    return guarded_fusion_apply(rows, base, predictions, rule)


def guarded_fusion_apply(rows, base, predictions, rule):
    picks = []
    u, v, floor, case = rule
    for r, i, z in zip(rows, base, predictions):
        gain = r["delta"]
        angle = r["signals"][:, 4]
        shift = r["signals"][:, 5]
        good = (angle <= 5) & (shift <= 0.95) & (gain[:, 0] >= u) & (gain[:, 1] >= v)
        if case == "rotation":
            utility = 0.5 * z[:, 0] + 0.55 * z[:, 1] + 0.15 * z[:, 2] + 0.35 * z[:, 3]
            good &= z[:, 2] > -0.12
        elif case == "coupled":
            utility = 0.6 * z[:, 0] + 0.45 * z[:, 3] + 0.24 * np.minimum(z[:, 1], z[:, 2])
        else:
            utility = 0.7 * z[:, 0] + 0.35 * z[:, 3] + 0.12 * z[:, 2]
            good &= z[:, 1] > -0.12
        good[i] = False
        choose = np.where(good, utility - utility[i], -np.inf)
        j = int(choose.argmax())
        picks.append(j if choose[j] > floor else i)
    return picks


def hybrid_pool_features(views, predictions, trials):
    g = geometry(views, trials, 0.52)
    d = g - g[:1]
    points = d[:, :, 0, 0].min(1)
    planes = d[:, :, 0, 1].min(1)
    votes = (d[:, :, 1:, 0] > 0).sum(2).min(1)
    corr = np.asarray([match_evidence(p, trials) for p in predictions])
    c = corr[:, :, [1, 4, 7]] - corr[:, :1, [1, 4, 7]]
    anchor = trials[0]
    rot = Rotation.from_matrix(anchor[:3, :3].T @ trials[:, :3, :3]).magnitude() * 180 / np.pi
    shift = np.linalg.norm(trials[:, :3, 3] - anchor[:3, 3], axis=1)
    return np.c_[
        points,
        planes,
        votes,
        c.mean((0, 2)),
        rot,
        shift,
        d[:, :, 0, :].max(1),
        d[:, :, 1:, 0].min((1, 2)),
        c.mean(2).min(0),
        g[:, :, 0, 0].min(1),
    ]


def hybrid_pool_options(views, predictions, anchor, alternate, poses, rank):
    # Reuse the fitting and baseline replay. All 32 poses have a light geometry pass.
    dense = geometry(views, np.concatenate((anchor[None], poses)), 0.55, global_only=True)[1:, :, 0].min(
        1
    )
    geometry_order = np.argsort(-(dense @ [0.72, 0.28]), kind="stable")
    model_order = np.argsort(-rank, kind="stable")
    orders = np.c_[model_order, geometry_order].ravel()
    picks = candidate_recheck_shortlist(
        np.concatenate((alternate[None], poses)), np.r_[0, 1 + orders], anchor, limit=7
    )
    g = geometry(views, picks, 0.65, global_only=True)
    quality = g[:, :, 0, 0].min(1) + 0.35 * g[:, :, 0, 1].min(1)
    order = np.argsort(-quality[1:], kind="stable")[:3] + 1
    # A joint fit, plus targeted rotation/translation options on the best seed.
    seeds = [picks[j] for j in order]
    modes = ["joint"] * len(seeds)
    if seeds:
        seeds.extend([seeds[0], seeds[0]])
        modes.extend(("rotation", "translation"))
    polished = paths(views, seeds, modes)
    trials = np.concatenate((picks, np.asarray(polished))) if polished else picks
    return trials, hybrid_pool_features(views, predictions, trials)


def clipped_translation(pose, base, cap=0.12):
    """Limit the total translation induced by a change around the surface centroid."""
    result = pose.copy()
    movement = pose[:3, 3] - base[:3, 3]
    result[:3, 3] = base[:3, 3] + movement * min(1.0, cap / max(1e-10, np.linalg.norm(movement)))
    return result


def joint_replay_measure(views, base, modes, *, fitted_cache=None):
    if any(side is None for side in views):
        return {}
    held = {}
    # These fits differ only in their holdout mask or active DOFs.
    pairs = correspondences(views, base, 0.75)
    for name in set(modes) - {"stable"}:
        held[name] = [fit_step(views, base, 0.75, name, k, pairs=pairs) for k in range(3)]
    if "stable" in modes:
        held["stable"] = [clipped_translation(p, base) for p in held["rotation"]]
    active = [name for name in modes if name != "stable"]
    fitted = dict(zip(active, paths(views, [base] * len(active), active)))
    if "stable" in modes:
        fitted["stable"] = clipped_translation(fitted["rotation"], base)
    if fitted_cache is not None:
        fitted_cache.update(fitted)
    names = list(fitted)
    poses = np.stack([base] + [fitted[name] for name in names])
    evidence = refinement_check(views, poses)
    initial = evidence[0]
    folds = {}
    for name in names:
        v = refinement_check(views, held[name])
        folds[name] = np.column_stack([v[k, :, 1, k] - initial[:, 1, k] for k in range(3)])
    scores = observations(dict(labels=["local", *names], evidence=evidence, folds=folds))
    return {
        name: dict(
            gain=gain,
            held=hold,
            votes=votes,
            shift=float(np.linalg.norm(poses[k, :3, 3] - base[:3, 3])),
            worst_block=float((evidence[k, :, 1] - evidence[0, :, 1]).min()),
        )
        for name, (k, gain, hold, votes) in scores.items()
    }


def joint_replay_choose(row, rule, variant):
    a = row["options"]
    old = a.get("rotation")
    if old and old["gain"] > rule["margin"] and old["held"] >= rule["fold"] and old["votes"] >= 2:
        baseline = "rotation"
    else:
        baseline = "base"
    veto = variant.get("shift_cap")
    if veto is not None and baseline == "rotation" and old["shift"] > veto:
        p = a.get("stable")
        baseline = (
            "stable"
            if p and p["gain"] > rule["margin"] and p["held"] >= rule["fold"] and p["votes"] >= 2
            else "base"
        )
    if baseline != "base" or "fallback" not in variant:
        return baseline
    choices = []
    for name in variant["fallback"]:
        p = a.get(name)
        if (
            p
            and p["gain"] > variant["margin"]
            and p["held"] >= variant["fold"]
            and p["votes"] >= 2
            and p["worst_block"] >= -0.02
        ):
            choices.append((p["gain"], name))
    return max(choices)[1] if choices else "base"


def designs(r):
    x = np.asarray(r["scores"])
    z = observables(r)
    base = x[r["old"]]
    a = x[:, :6]
    shape = np.r_[np.quantile(a, [0.15, 0.5, 0.85], axis=0).ravel(), np.ptp(a, axis=0)]
    # All shortlisted alternatives are observed before selection, including failures.
    return np.c_[z, a, np.tile(base[:6], (len(x), 1)), np.tile(shape, (len(x), 1))]


def margin_calibration_prediction(data, model):
    valid = [r for r in data if len(r["scores"]) > 1]
    if not valid:
        return [np.zeros(1) for _ in data]
    x = [designs(r) for r in valid]
    flat = model.predict(np.concatenate(x))
    counts = np.cumsum([len(f) for f in x])
    values = iter(np.split(flat, counts[:-1]))
    return [next(values) if len(r["scores"]) > 1 else np.zeros(1) for r in data]


def margin_calibration_select(r, z, p):
    if p is None or len(z) <= 1:
        return r["old"]
    floor, vote, geom, shift = p
    x = np.asarray(r["scores"])
    y = x - x[r["old"]]
    safe = (
        (x[:, 4] <= 5)
        & (x[:, 5] <= shift)
        & (x[:, 2] >= vote)
        & (y[:, 0] >= geom)
        & (y[:, 1] >= geom - 0.005)
    )
    safe[r["old"]] = False
    d = np.where(safe, z, -np.inf)
    i = int(d.argmax())
    return i if d[i] > floor else r["old"]


def observables(row):
    x = np.asarray(row["scores"], dtype=float)
    y = x[:, :6] - x[row["old"], :6]
    g, p, v, m, r, t = y.T
    return np.c_[
        y,
        y[:, :4] * x[:, 2, None] / 3,
        g * p,
        g * m,
        p * m,
        np.minimum(g, p),
        np.sign(g) * np.sqrt(np.abs(g)),
        np.sign(p) * np.sqrt(np.abs(p)),
        (g - p) * np.log1p(x[:, 4]),
        (p - m) * np.log1p(x[:, 5]),
    ]


def propose(row, mode, head, rule):
    if rule is None or len(row["scores"]) <= 1:
        return row["old"]
    threshold, weak, shift, vote = rule
    old = row["old"]
    x = np.asarray(row["scores"])
    d = x - x[old]
    z = observables(row) @ np.asarray(head).T
    spatial = (x[:, 4] <= 5) & (x[:, 5] <= shift) & (x[:, 2] >= vote)
    supports = (d[:, 0] > weak) & (d[:, 1] > weak * 1.5) & (d[:, 3] > -0.02)
    if mode == "axis":
        key = 0.5 * z[:, :2].mean(1) + 0.5 * z[:, :2].min(1) + 0.55 * z[:, 2]
        supports &= z[:, :2].min(1) > -0.18
    else:
        key = z[:, 0] + 0.6 * z[:, 1]
    allowed = spatial & supports
    allowed[old] = False
    values = np.where(allowed, key, -np.inf)
    k = int(values.argmax())
    return k if values[k] > threshold else old


def shared_geometry(views, poses):
    fields = []
    median_distance = []
    for side, (q, target) in enumerate((views, views[::-1])):
        r, t = poses[:, :3, :3], poses[:, :3, 3]
        x = q["points"]
        moved = (x - t[:, None]) @ r if side else x @ r.transpose(0, 2, 1) + t[:, None]
        dist, ind = search.batch_nearest(q, target, poses, moved, inverse=side)
        normal = target["normal"][ind]
        plane = np.abs(((moved - target["points"][ind]) * normal).sum(2))
        w = q["weight"]
        median_distance.append(float(np.median(np.linalg.norm(moved[0] - moved[1], axis=1))))
        shared = dist.min(0) < 1.8
        groups = [np.ones(len(x), bool), shared] + [(q["split"] == k) & shared for k in range(3)]
        values = []
        for mask in groups:
            score = []
            for radius in RADII:
                kernel = np.maximum(1 - (dist / radius) ** 2, 0)
                planar = kernel * np.maximum(1 - (plane / (radius * 0.5)) ** 2, 0)
                score += [
                    (
                        np.average(v[:, mask], axis=1, weights=w[mask]).tolist()
                        if mask.any()
                        else [0.0, 0.0]
                    )
                    for v in (kernel, planar)
                ]
            values.append(np.asarray(score).T)
        fields.append(values)
    return np.asarray(fields), median_distance


def match_evidence(pred, poses):
    if "_metric_points" not in pred:
        a, b = [pred[f"{s}_corr_points"].cpu().numpy().astype(float) / SCALE for s in ("src", "ref")]
        weights = []
        for side in (a, b):
            _, inv, counts = search.cells(np.floor(side / 5), return_inverse=True, return_counts=True)
            weights.append(1 / counts[inv])
        pred["_metric_points"] = (a, b, weights)
    a, b, weights = pred["_metric_points"]
    if len(a) == 0:
        return np.zeros((2, 9))
    diff = a @ poses[:, :3, :3].transpose(0, 2, 1) + poses[:, None, :3, 3] - b
    e = np.linalg.norm(diff, axis=2)
    resp = np.stack([np.maximum(1 - (e / r) ** 2, 0) for r in RADII], axis=1)
    values = [resp.mean(2)]
    for weight in weights:
        values.append(np.average(resp, axis=2, weights=weight))
    return np.concatenate(values, axis=1)


def pose_protection_design(row, group):
    geo = np.asarray(row["geometry"])
    delta = geo[:, :, 1] - geo[:, :, 0]
    a = np.r_[delta.ravel(), delta.min(0).ravel(), np.log1p(row["delta"])]
    if group == "all":
        match = np.asarray(row["match"])
        a = np.r_[a, (match[:, 1] - match[:, 0]).ravel()]
    return a


def pose_protection_select(r, variant):
    if r["fixed"] or variant["kind"] == "legacy":
        return False
    if variant["kind"] == "challenger":
        return True
    if variant["kind"] == "shared":
        delta = np.asarray(r["geometry"])[:, 1:, 1, 2] - np.asarray(r["geometry"])[:, 1:, 0, 2]
        return bool(delta[:, 0].min() > variant["margin"] and (delta[:, 1:] > 0).sum(1).min() >= 2)
    data = pose_protection_design(r, variant["kind"])
    value = data @ variant["model"]["coef"] + variant["model"]["bias"]
    return bool(value > variant["margin"])


def cloud(points):
    """Build a 0.45 m surface with normals and held-out sensor-frame cells."""
    xyz = np.asarray(points, dtype=float)
    _, inv, n = search.cells(np.floor(xyz / 0.45), return_inverse=True, return_counts=True)
    x = np.stack([np.bincount(inv, weights=u) / n for u in xyz.T], axis=1)
    tree = cKDTree(x)
    if len(x) < 8:
        return None
    near = tree.query(x, k=8, workers=search.workers())[1]
    neighbors = x[near] - x[near].mean(1, keepdims=True)
    lam, v = np.linalg.eigh(neighbors.transpose(0, 2, 1) @ neighbors)
    normal = v[:, :, 0]
    reliability = np.clip((lam[:, 1] - lam[:, 0]) / np.maximum(lam[:, 2], 1e-8), 0, 1)
    cells = np.floor(x / 4).astype(np.int64)
    split = (cells @ np.array([17, 31, 43])) % 3
    _, cell, counts = search.cells(cells, return_inverse=True, return_counts=True)
    return dict(
        points=x,
        tree=tree,
        queries={},
        normal=normal,
        rel=reliability,
        split=split,
        weight=1 / counts[cell],
        cell=cell,
    )


def correspondences(views, pose, radius):
    """Mutual queries with normal agreement plus per-cell balancing."""
    x, y = views
    r, t = pose[:3, :3], pose[:3, 3]
    a = x["points"] @ r.T + t
    d, i = search.nearest(x, y, pose, a, radius)
    reverse = (y["points"] - t) @ r
    _, j = search.nearest(y, x, pose, reverse, radius, inverse=True)
    return _mutual(views, pose, radius, a, d, i, reverse, j)


def _mutual(views, pose, radius, a, d, i, reverse, j):
    x, y = views
    r = pose[:3, :3]
    # Rigid motion gives the same distance in either frame. Fall back for
    # nonrigid inputs whose reverse query is unexpectedly out of bounds.
    missing = (d < radius) & (j[i] == -1)
    if missing.any():
        ids = i[missing]
        j = j.copy()
        j[ids] = x["tree"].query(reverse[ids])[1]
    normal = x["normal"] @ r.T
    dot = (normal * y["normal"][i]).sum(1)
    allowed = (d < radius) & (j[i] == np.arange(len(a))) & (abs(dot) > 0.65)
    ids = np.flatnonzero(allowed)
    a, b = a[ids], y["points"][i[ids]]
    n1, n2 = normal[ids], y["normal"][i[ids]]
    direction = n1 + n2 * np.where(dot[ids] >= 0, 1.0, -1.0)[:, None]
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
    wt = np.sqrt(x["weight"][ids] * y["weight"][i[ids]] * x["rel"][ids] * y["rel"][i[ids]])
    wt *= np.square(1 - np.square(d[ids] / radius))
    blocks = np.stack((x["split"][ids], y["split"][i[ids]]), axis=1)
    return a, b, direction, wt, blocks


def fit_step(views, pose, radius, mode, hold=None, *, pairs=None):
    a, b, n, w, blocks = correspondences(views, pose, radius) if pairs is None else pairs
    keep = (w > 1e-8) if hold is None else (w > 1e-8) & (blocks != hold).all(1)
    if keep.sum() < 16:
        return pose
    a, b, n, w = a[keep], b[keep], n[keep], w[keep]
    pivot = np.average(a, weights=w, axis=0)
    relative = a - pivot
    arms = np.cross(relative, n)
    length = max(np.sqrt(np.average(np.sum(relative**2, axis=1), weights=w)), 1.0)
    features = np.c_[arms / length, n]
    active = {"translation": slice(3, 6), "rotation": slice(0, 3), "joint": slice(0, 6)}[mode]
    x = features[:, active] * np.sqrt(w[:, None])
    y = ((b - a) * n).sum(1) * np.sqrt(w)
    # Damped solve suppresses unconstrained motion on planar or line-like support.
    diag = max(float(np.trace(x.T @ x)), 1e-8) * 0.015
    motion = np.zeros(6)
    motion[active] = np.linalg.solve(x.T @ x + diag * np.eye(x.shape[1]), x.T @ y)
    motion[:3] /= length
    if np.linalg.norm(motion[:3]) > np.deg2rad(3) or np.linalg.norm(motion[3:]) > 0.45:
        return pose
    rot = Rotation.from_rotvec(motion[:3]).as_matrix()
    out = pose.copy()
    out[:3, :3] = rot @ pose[:3, :3]
    out[:3, 3] = rot @ (pose[:3, 3] - pivot) + pivot + motion[3:]
    return out


def refinement_check(views, poses):
    """Measure symmetric soft support at each spatial block without true alignment."""
    poses = np.asarray(poses)
    result = np.zeros((len(poses), 2, 3, 3))
    if not len(poses):
        return result
    r, t = poses[:, :3, :3], poses[:, :3, 3]
    for side in (0, 1):
        a, b = views[side], views[1 - side]
        x = a["points"]
        q = (x - t[:, None]) @ r if side else x @ r.transpose(0, 2, 1) + t[:, None]
        d = search.batch_nearest(a, b, poses, q, inverse=side)[0]
        kernels = np.maximum(1 - (d[:, None, :] / np.array(RADII)[None, :, None]) ** 2, 0)
        for k in range(3):
            idx = np.flatnonzero(a["split"] == k)
            if len(idx):
                # Contiguous point order preserves the original NumPy reduction.
                result[:, side, :, k] = np.average(
                    np.take(kernels, idx, axis=2), axis=2, weights=a["weight"][idx]
                )
    return result


def paths(views, seeds, modes):
    """Evaluate independent fits together, retaining their original order and radii."""
    if len(seeds) != len(modes):
        raise ValueError("One mode is required per seed")
    if len(seeds) < 2 or len({p.dtype for p in seeds}) != 1:
        return [path(views, p, m) for p, m in zip(seeds, modes)]
    current = list(seeds)
    x, y = views
    for radius in (0.85, 0.55, 0.35):
        # Coincident seeds share observations, even when their active DOFs differ.
        distinct, unique = {}, []
        rows = []
        for p in current:
            row = distinct.setdefault(p.tobytes(), len(distinct))
            if row == len(unique):
                unique.append(p)
            rows.append(row)
        poses = np.stack(unique)
        fwd = np.stack([x["points"] @ p[:3, :3].T + p[:3, 3] for p in poses])
        rev = np.stack([(y["points"] - p[:3, 3]) @ p[:3, :3] for p in poses])
        d, i = search.batch_nearest(x, y, poses, fwd, radius)
        _, j = search.batch_nearest(y, x, poses, rev, radius, inverse=True)
        pairs = [_mutual(views, p, radius, *obs)
                 for p, obs in zip(poses, zip(fwd, d, i, rev, j))]
        current = [fit_step(views, p, radius, mode, pairs=pairs[row])
                   for p, mode, row in zip(current, modes, rows)]
    return current


def path(views, seed, mode):
    pose = seed
    for r in (0.85, 0.55, 0.35):
        pose = fit_step(views, pose, r, mode)
    return pose


def metric_pose(tensor):
    mat = tensor.detach().cpu().numpy().astype(float)
    mat[..., :3, 3] /= SCALE
    return mat


def selector_agreement_select(r, a, b, scheme):
    old = r["old"]
    if a == b:
        return a if scheme != "no_change" else old
    if scheme == "agree" or scheme == "no_change":
        return old
    if a == old:
        return b
    if b == old:
        return a
    return a if scheme == "linear" else b if scheme == "tree" else old


def probability(data, model):
    valid = [r for r in data if len(r["scores"]) > 1]
    if not valid:
        return [np.zeros(1) for _ in data]
    x = [designs(r) for r in valid]
    p = model.predict_proba(np.concatenate(x))[:, 1]
    values = iter(np.split(p, np.cumsum([len(z) for z in x])[:-1]))
    return [next(values) if len(r["scores"]) > 1 else np.zeros(1) for r in data]


def recommend(row, q, last, rule):
    if rule is None or len(q) <= 1:
        return last
    gap, absolute, geometry, shift = rule
    x = np.asarray(row["scores"])
    d = x - x[last]
    safe = (
        (x[:, 4] <= 5)
        & (x[:, 5] <= shift)
        & (x[:, 2] >= 1)
        & (d[:, 0] >= geometry)
        & (d[:, 1] >= geometry - 0.01)
    )
    safe[last] = False
    usable = np.where(safe, q, -np.inf)
    idx = int(np.argmax(usable))
    return idx if usable[idx] >= max(absolute, q[last] + gap) else last


def observations(row):
    features = np.asarray(row["evidence"])
    gain = features - features[0]
    # Compare bilateral 0.6 m geometry, separately averaging 3 held areas per side.
    avg = gain[:, :, 1, :].mean(2).min(1)
    view = {}
    for i, mode in enumerate(row["labels"]):
        if mode == "local":
            continue
        folds = np.asarray(row["folds"].get(mode, [[0] * 3, [0] * 3]))
        agreement = (folds > 0).sum(1).min()
        view[mode] = (i, float(avg[i]), float(folds.mean(1).min()), int(agreement))
    return view


def summarize_final_polish_matrix(r):
    x = np.asarray(r["evidence"])
    g, plane, votes, match, angle, shift, worst, cover = x.T
    return np.c_[
        g,
        plane,
        votes / 3,
        match,
        np.log1p(angle),
        np.log1p(shift),
        worst,
        cover,
        g * votes / 3,
        plane * votes / 3,
        np.eye(4),
    ]


def summarize_final_polish_select(r, rule, w):
    if rule is None or not r["evidence"]:
        return -1
    mode, margin, vote, threshold, shift, modes = rule
    f = np.asarray(r["evidence"])
    g, p, v, m, a, t, b, c = f.T
    if mode == "learned":
        score = summarize_final_polish_matrix(r) @ w["coef"] + w["bias"]
    elif mode == "point":
        score = g + 0.10 * m
    else:
        score = g + 0.5 * p + 0.10 * m
    live = (v >= vote) & (a <= 3) & (t <= shift) & (g > threshold) & (b >= -0.065) & (m >= -0.035)
    if modes == "coupled":
        live &= np.asarray([True, False, False, True])
    j = int(np.argmax(np.where(live, score, -np.inf)))
    return j if live[j] and score[j] > margin else -1
