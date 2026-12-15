"""Regression checks for 3DCSR sampling, batched verification and spectral fallback."""

import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cera_reg.backbone.otm_matching import MultiHypothesisRegistration
from cera_reg.backbone.fine_global_prior import share_cover, cover_indices
from cera_reg.indoor import geometry, spectral
from cera_reg.runtime import setup


def check_cover(rng):
    points = torch.from_numpy(rng.normal(size=(1000, 3)).astype("f"))
    for n in (42, 120, 128, 220, 512, 820):
        budgets = (512, 128, 64, 8)
        expected = [cover_indices(points[:n], b) for b in budgets]
        with share_cover():
            for b, truth in zip(budgets, expected):
                assert torch.equal(cover_indices(points[:n].clone(), b), truth)


def check_geometry(rng):
    def cloud():
        xyz = rng.normal(size=(500, 3))
        xyz[20] = xyz[0]
        return xyz, cKDTree(xyz), rng.normal(size=(500, 3)), rng.random(500), np.arange(400)

    a, b = cloud(), cloud()
    poses = np.tile(np.eye(4), (21, 1, 1))
    poses[:, :3, 3] = rng.normal(size=(21, 3))
    for reverse in (False, True):
        scores = geometry._support_batch(poses, a, b, reverse)
        for pose, score in zip(poses, scores):
            r, t = pose[:3, :3], pose[:3, 3]
            if reverse:
                r, t = r.T, -r.T @ t
            assert geometry.verify_sides(r, t, a, b) == score


def check_spectrum():
    torch.manual_seed(4551)
    model = MultiHypothesisRegistration(0.1).eval().cuda()
    x = torch.randn(2310, 3, device="cuda")
    y = x + 0.04 * torch.randn_like(x)
    w = torch.rand(len(x), device=x.device)
    before = (torch.get_rng_state(), torch.cuda.get_rng_state())
    truth = model(x, y, w, x[:128], y[:128])[-1]
    after = (torch.get_rng_state(), torch.cuda.get_rng_state())
    model.guarded_spectrum = True
    for force in (True, False):
        torch.set_rng_state(before[0])
        torch.cuda.set_rng_state(before[1])
        options = {"return_value": None} if force else {"wraps": spectral.leading_masks}
        with patch.object(spectral, "leading_masks", **options) as solve:
            pred = model(x, y, w, x[:128], y[:128])[-1]
            assert solve.call_count == 1
        if force:
            assert model.last_spectral_route == "fallback"
        torch.testing.assert_close(pred, truth, rtol=0, atol=1e-5)
        assert torch.equal(torch.get_rng_state(), after[0])
        assert torch.equal(torch.cuda.get_rng_state(), after[1])
    # Degenerate spectrum cannot be used for early return.
    assert spectral.leading_masks(torch.zeros(256, 256, device="cuda")) is None


if __name__ == "__main__":
    setup()
    rng = np.random.default_rng(633)
    check_cover(rng)
    check_geometry(rng)
    check_spectrum()
    print("PASS: sampling order, oriented support, spectral fallback, RNG stream")
