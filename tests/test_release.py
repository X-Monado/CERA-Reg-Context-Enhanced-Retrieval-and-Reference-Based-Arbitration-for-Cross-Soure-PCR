"""Offline tests for public contracts. No weights, datasets or GPU required."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from cera_reg.assets import INDOOR, verify_weights
from cera_reg.registration import PROFILES, DEFAULT, settings, validate_pose, Registration
from cera_reg.indoor.plane_consensus import refine
from cera_reg.indoor.surface_rank import rank
from scripts.evaluate import aggregate, score, EXCLUDE, pairs

ROOT = Path(__file__).resolve().parents[1]


class TestRelease(unittest.TestCase):
    def test_profiles(self):
        for profile in PROFILES:
            settings(profile)
            settings(profile, ROOT / "configs/indoor_reference.json")
        self.assertTrue(settings("kinect_lidar")["fixed_plane_consensus"])
        self.assertEqual(settings("kinect_sfm")["compact_radius_m"], 0.8)
        self.assertEqual(
            settings("kinect_lidar", ROOT / "configs/lidar_no_local.json")["mode"], "no_local"
        )

    def test_bad_config(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.json"
            for k, v in [
                ("voxel_m", 0),
                ("limit", 1.5),
                ("compact_min_support", 1.1),
                ("compact_radius_m", -1),
                ("fixed_plane_consensus", "false"),
            ]:
                d = json.loads(DEFAULT.read_text())
                d["kinect_lidar"][k] = v
                path.write_text(json.dumps(d))
                with self.assertRaises(ValueError):
                    settings("kinect_lidar", path)

    def test_rigid_pose(self):
        t = np.eye(4)
        t[:3, 3] = [1.0, 2.0, 3.0]
        np.testing.assert_equal(validate_pose(t), t)
        for i, j, v in [(0, 1, 0.25), (0, 0, -1.0), (2, 3, np.nan), (3, 0, 0.3)]:
            q = t.copy()
            q[i, j] = v
            with self.assertRaises(ValueError):
                validate_pose(q)

    def test_incomplete_and_corrupt_models(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / "manifest.json"
            path.write_text("{}")
            with self.assertRaises(ValueError):
                verify_weights(folder)
            for k in INDOOR:
                (folder / k).write_bytes(b"123")
            spec = {k: dict(bytes=3, sha256=hashlib.sha256(b"123").hexdigest()) for k in INDOOR}
            path.write_text(json.dumps(spec))
            verify_weights(folder)
            (folder / "arbiter.joblib").write_bytes(b"124")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_weights(folder)

    def test_no_plane_evidence(self):
        t = np.eye(4)
        actual, info = refine(t, [], None, None)
        np.testing.assert_equal(actual, t)
        self.assertEqual(info["selected"], 0)

    def test_compact_surface_tie_keeps_reference(self):
        p = np.random.default_rng(21).normal(size=(64, 3)) * 0.1
        bank = np.repeat(np.eye(4)[None], 4, axis=0)
        bank[3, 0, 3] = 1.0
        pose, trace = rank(p, p, bank, 0.3)
        self.assertEqual(trace["index"], 0)
        np.testing.assert_equal(pose, bank[0])

    def test_thresholds_and_units(self):
        for profile, limit in [("Cross3DReg", 0.50), ("kinect_sfm", 0.30)]:
            with tempfile.TemporaryDirectory() as temp:
                f = Path(temp) / "gt"
                np.savetxt(f, np.eye(4))
                meta = {"transform": np.eye(4)} if profile == "Cross3DReg" else f
                t = np.eye(4)
                t[0, 3] = limit
                self.assertFalse(score(None, profile, "", meta, t)["success"])
                t[0, 3] = limit - 0.001
                a = score(None, profile, "", meta, t)
                self.assertTrue(a["success"])
                self.assertAlmostEqual(a["rte_cm"], limit * 100 - 0.1)

    def test_aggregation(self):
        rows = [
            dict(scene=s, metrics=dict(success=ok, rre_deg=e, rte_cm=e))
            for s, ok, e in [("a", True, 1.0), ("a", True, 3.0), ("b", False, 20.0)]
        ]
        rows.append(dict(scene="a", metrics=None))
        macro = aggregate(rows, True)
        micro = aggregate(rows, False)
        self.assertEqual(macro["rr_pct"], 50.0)
        self.assertAlmostEqual(micro["rr_pct"], 200 / 3)
        self.assertEqual(micro["rre_deg"], 2.0)
        self.assertEqual(micro["all_pair_rre_deg"], 8.0)
        self.assertIsNone(aggregate([], False)["rr_pct"])
        self.assertIsNone(aggregate([rows[2]], False)["rte_cm"])

    def test_sfm_preserves_raw_indices(self):
        with tempfile.TemporaryDirectory() as temp:
            for case in sorted(EXCLUDE | {"easy/box", "hard/threechair"}):
                f = Path(temp) / "kinect_sfm" / case
                f.mkdir(parents=True)
                for k in ("sfm.ply", "kinect.ply", "T_gt.txt"):
                    (f / k).touch()
            rows = list(pairs("kinect_sfm", Path(temp)))
            self.assertEqual([e[0] for e in rows if e[3] not in EXCLUDE], [0, 6])
            self.assertEqual((rows[0][1].name, rows[0][2].name), ("sfm.ply", "kinect.ply"))

    def test_invalid_input_stops_before_prediction(self):
        fn = Registration.__new__(Registration)
        with self.assertRaises(ValueError):
            fn.register(DEFAULT, DEFAULT, -1)
        with self.assertRaises(ValueError):
            fn.register(ROOT, ROOT)
