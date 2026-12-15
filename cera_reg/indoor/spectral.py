"""Guarded leading eigenspace for the indoor multi-hypothesis estimator."""

import torch


def leading_masks(affinity):
    """Return both possible dominant partitions or None to request a full solve.

    Use the same lower triangle as eigh. Deterministic block Krylov iteration
    uses an independent generator so proposal sampling keeps its RNG state.
    """
    n = len(affinity)
    a = affinity.double().tril()
    a = a + a.T  # zero diagonal
    gen = torch.Generator(device=a.device).manual_seed(13579)
    q = torch.randn((n, 4), dtype=a.dtype, device=a.device, generator=gen)
    q = torch.linalg.qr(q).Q
    # Refine the trial basis with a second orthogonalization pass.
    basis = q
    for _ in range(25):
        q = a @ q
        for _ in range(2):
            q = q - basis @ (basis.T @ q)
        q = torch.linalg.qr(q).Q
        basis = torch.cat((basis, q), dim=1)
    projected = a @ basis
    vals, u = torch.linalg.eigh(basis.T @ projected)
    vals, u = vals[-5:], u[:, -5:]
    vec = basis @ u
    error = (projected @ u - vec * vals).norm(dim=0)
    gap = vals[1:] - vals[:-1]
    scale = vals[-1].clamp_min(1e-9)
    active = vals[1:] > 0.15 * scale
    # A large residual, near-threshold eigenvalue or unresolved cluster
    # can change which weighted subsets are fit. Route these to eigh.
    ok = (
        torch.isfinite(vals).all()
        & (vals[-1] > 1e-9)
        & ((vals[1:] / scale - 0.15).abs() > 1e-6).all()
        & (gap[active] > 1e-8 * scale).all()
        & (
            (error[1:] / scale < 1e-10)
            | (~active & (error[1:] < 0.01 * scale) & (error[1:] * 4 < (0.15 * scale - vals[1:])))
        ).all()
    )
    if not bool(ok):
        return None
    first = vec[:, -1].float()
    positive = first > first.median()
    negative = -first > (-first).median()
    secondary = []
    for k in (2, 3, 4):
        if bool(active[-k]):
            v = vec[:, -k].float()
            secondary.extend([v > 0, v < 0])
    return positive, negative, secondary
