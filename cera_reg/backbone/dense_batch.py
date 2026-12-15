"""Evaluate the fixed indoor beam in lockstep, retaining ordered ragged groups."""
import torch
import torch.nn.functional as F
from .early_global_matching import dense_matches
from .seed_fits import solve_many


def many(output, priors, scorer):
    # Avoid materializing concatenated descriptors for all priors at once.
    # The two point sets and their normalized descriptors are immutable here.
    r, s = output['ref_points_f'], output['src_points_f']
    rf, sf = output['ref_feats_f'], output['src_feats_f']
    norm = F.normalize(rf, dim=1), F.normalize(sf, dim=1)
    matches = [dense_matches(r, s, rf, sf, t, normalized=norm) for t in priors]
    active = [i for i, (a, _, _, _) in enumerate(matches) if len(a) >= 6]
    fitted = {}
    for _ in range(3):
        if not active:
            break
        groups = [(matches[i][1], matches[i][0], matches[i][2]) for i in active]
        solutions = solve_many(groups)
        flags, status = [], []
        for i, (b, a, _), (pose, sv) in zip(active, groups, solutions):
            fitted[i] = pose
            keep = (a - (b @ pose[:3, :3].T + pose[:3, 3])).norm(dim=1) < .1
            flags.append(keep)
            status.append(torch.stack((keep.sum(), (sv[1] < 1e-5).long())))
        indices = torch.cat(flags).nonzero(as_tuple=True)[0]
        offset, cursor, new_active = 0, 0, []
        for i, (n, invalid) in zip(active, torch.stack(status).tolist()):
            a, b, w, info = matches[i]
            if n >= 6 and not invalid and n < len(a):
                ids = indices[cursor:cursor+n] - offset
                matches[i] = a[ids], b[ids], w[ids], info
                new_active.append(i)
            cursor += n
            offset += len(a)
        active = new_active
    results = [(None, match[3]) for match in matches]
    if fitted:
        finite = torch.stack([torch.isfinite(t).all() for t in fitted.values()]).tolist()
        valid = [i for i, ok in zip(fitted, finite) if ok]
        components = scorer.many([fitted[i] for i in valid])
        for i, score in zip(valid, components):
            a, b, w, info = matches[i]
            result = dict(output, estimated_transform=fitted[i], ref_corr_points=a,
                          src_corr_points=b, corr_scores=w)
            results[i] = result, dict(info, components=score)
    return results
