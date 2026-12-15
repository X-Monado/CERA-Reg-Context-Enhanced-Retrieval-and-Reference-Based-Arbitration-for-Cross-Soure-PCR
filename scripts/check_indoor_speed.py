"""Exercise native indoor kernels against reference operations on synthetic inputs."""

from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cera_reg.runtime import ROOT, setup
from cera_reg.pipeline import load_scorers, configuration, verify_weights
from cera_reg.data import collate
from cera_reg.indoor.pipeline import reverse_graph
from cera_reg.indoor.accelerate import (
    ascii_xyz,
    dense_neighbors,
    FrozenHeads,
    cpu_library,
    library,
    nearest,
    dot_table,
    unique_members,
    cover,
)


def check_indoor_paths(rng, xyz):
    from cera_reg.indoor import evidence

    with TemporaryDirectory() as folder:
        f = Path(folder) / "cloud.ply"
        header = "ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nend_header\n"
        f.write_text(header + "-0.125 +1.0 12e-2 64\n0 3 2.5 128")
        np.testing.assert_array_equal(ascii_xyz(f), [[-0.125, 1, 0.12], [0, 3, 2.5]])
        f.write_text(header + "0 0 0 23\n")
        assert ascii_xyz(f) is None

    for count in [41, 261]:
        pts = xyz[:count]
        tree = cKDTree(pts)
        for k in (1, 8):
            d, j = dense_neighbors(
                torch.from_numpy(xyz[:257]).cuda(), torch.from_numpy(pts).cuda(), k, 0.32
            )
            dd, jj = tree.query(xyz[:257], k=k, distance_upper_bound=0.32)
            np.testing.assert_array_equal(j.cpu().numpy(), jj.reshape(-1, k))
            np.testing.assert_array_equal(d.cpu().numpy(), dd.astype("f").reshape(-1, k))

    data = {}
    for side, count in [("ref", 180), ("src", 202)]:
        for kind, n in (("f", count), ("c", count // 15)):
            data[side + "_points_" + kind] = torch.from_numpy(xyz[:n]).cuda()
            data[side + "_feats_" + kind] = torch.from_numpy(
                rng.normal(size=(n, 256)).astype("f")
            ).cuda()
    poses = np.tile(np.eye(4, dtype="f"), (37, 1, 1))
    poses[1:, :3, 3] = rng.normal(size=(36, 3)) * 0.03
    with patch.object(evidence, "aggregate", wraps=evidence.aggregate) as kernel:
        fast = evidence.features(data, poses)
        assert kernel.call_count == 2
    with patch.object(evidence, "library", return_value=None), patch.object(
        evidence, "nearest", lambda moved, target, tree: tree.query(moved)
    ):
        reference = evidence.features(data, poses)
    for a, b in zip(fast, reference):
        np.testing.assert_allclose(a, b, atol=1e-7, rtol=0)


def main():
    setup()
    assert cpu_library() and library(), "Run bash scripts/build_indoor.sh first"
    rng = np.random.default_rng(1717)
    xyz = rng.normal(size=(597, 3)).astype("f")
    xyz[31] = xyz[0]
    tree = cKDTree(xyz)
    queries = xyz[:255].reshape(5, 51, 3).copy()
    queries[1:] += np.float32(0.03)
    distances, ids = nearest(queries, torch.from_numpy(xyz).cuda(), tree)
    d, j = tree.query(queries)
    np.testing.assert_array_equal(ids, j)
    np.testing.assert_array_equal(distances, d)
    x, y = (rng.normal(size=(n, 512)).astype("f") for n in [17, 123])
    dots = dot_table(torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda())
    np.testing.assert_array_equal(dots, (x[:, None] * y).sum(-1))

    # Repeated points and tied endpoints exercise the deterministic CPU loops.
    seq = cover(xyz, 7, 100)
    dist = np.full(len(xyz), np.inf)
    i = 7
    for k in range(len(seq)):
        assert seq[k] == i
        dist = np.minimum(dist, ((xyz - xyz[i]) ** 2).sum(1))
        dist[seq[: k + 1]] = -1
        i = int(dist.argmax())
    rr = np.array([1, 1, 3, 4, 5, 9])
    ss = np.array([4, 5, 6, 6, 7, 8])
    groups = np.tile(np.arange(6), (2, 1))
    mass = np.array([[5, 5, 4, 3, 2, 0], [0] * 6], dtype="f")
    chosen, mask, scores = unique_members(rr, ss, groups, groups, mass)
    np.testing.assert_array_equal(chosen[mask], [0, 2, 4])
    np.testing.assert_array_equal(scores[mask], [5, 4, 2])

    def graph(ref, src):
        item = {"transform": np.eye(4, dtype="f")}
        for k, a in (("ref", ref), ("src", src)):
            item[k + "_points"] = a
            item[k + "_feats"] = np.ones((len(a), 1), dtype="f")
        return collate(item, configuration())

    x, y = xyz[:401] * 0.1, xyz[401:] * 0.1
    flipped, expected = reverse_graph(graph(x, y)), graph(y, x)
    for key in ("lengths", "neighbors", "points", "subsampling", "upsampling"):
        assert all(torch.equal(a, b) for a, b in zip(flipped[key], expected[key])), key
    verify_weights(ROOT / "weights")
    heads, _ = load_scorers(ROOT / "weights")
    fast = FrozenHeads(heads, torch.device("cuda"))
    assert set(fast.packed) == set(heads)
    for key, (u, h) in heads.items():
        f = rng.normal(size=(2051, u.n_features_in_)).astype("f")
        score, risk = fast.scores(key, f)
        np.testing.assert_array_equal(score, u.predict(f))
        np.testing.assert_allclose(risk, h.predict_proba(f)[:, 1], atol=1e-15, rtol=0)
    check_indoor_paths(rng, xyz)
    print(
        "PASS: ASCII PLY, dense kNN, evidence, nearest, dots, FPS, members, graph reversal and both scoring heads"
    )


if __name__ == "__main__":
    main()
