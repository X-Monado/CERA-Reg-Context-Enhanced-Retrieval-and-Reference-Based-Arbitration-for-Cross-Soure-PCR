"""Public source-to-reference registration API."""

import json
from pathlib import Path
import numpy as np
from .runtime import ROOT
from . import __version__

PROFILES = ("Cross3DReg", "kinect_lidar", "kinect_sfm", "3DMatch", "3DLoMatch")
DEFAULT = ROOT / "configs/registration.json"


def settings(profile, config=DEFAULT):
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile}")
    profiles = json.loads(Path(config).read_text())
    if profile not in profiles:
        raise ValueError(f"Missing profile {profile} in {config}")
    cfg = profiles[profile]
    if not isinstance(cfg, dict) or "voxel_m" not in cfg:
        raise ValueError("A registration profile must specify voxel_m")
    fragment = profile in ("3DMatch", "3DLoMatch")
    voxel = cfg["voxel_m"]
    if (voxel is None) != fragment:
        raise ValueError("Only 3DMatch and 3DLoMatch accept preprocessed fragments")
    if not fragment:
        if (
            type(voxel) not in (float, int)
            or not np.isfinite(voxel)
            or voxel <= 0
            or type(cfg.get("limit")) is not int
            or cfg["limit"] < 6
        ):
            raise ValueError(
                "Require a positive finite voxel size and an integer point limit of at least six"
            )
    if profile == "Cross3DReg":
        limits = cfg.get("neighbors")
        if (
            not isinstance(limits, list)
            or len(limits) != 4
            or any(type(n) is not int or n <= 0 for n in limits)
        ):
            raise ValueError("Expected four positive integer neighborhood limits")
    elif cfg.get("mode") not in ("full", "no_local"):
        raise ValueError("Expected full or no_local mode")
    for name in ("compact_radius_m", "compact_min_support"):
        value = cfg.get(name, 0)
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {name}")
    if cfg.get("compact_min_support", 0) > 1:
        raise ValueError("compact_min_support must be between zero and one")
    if type(cfg.get("fixed_plane_consensus", False)) is not bool:
        raise ValueError("fixed_plane_consensus must be a boolean")
    return cfg


def validate_pose(pose):
    """Require a finite, proper SE(3) matrix. A unit determinant alone permits shear."""
    pose = np.asarray(pose)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Expected a finite 4 x 4 pose")
    r = pose[:3, :3]
    if (
        not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
        or abs(np.linalg.det(r) - 1) > 1e-3
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-3, rtol=0)
    ):
        raise ValueError("Expected a rigid source-to-reference transformation")
    return pose


class Registration:
    """Construct once per worker. Each instance processes one pair at a time."""

    def __init__(self, profile, config=DEFAULT):
        cfg = settings(profile, config)
        if profile == "Cross3DReg":
            from .outdoor.pipeline import OutdoorRegistration

            self.model = OutdoorRegistration(cfg)
        else:
            from .indoor.pipeline import IndoorRegistration

            self.model = IndoorRegistration(cfg)
        self.profile = profile
        self.protocol = dict(version=__version__, profile=profile, settings=cfg)

    def register(self, source, reference, index=0):
        paths = [Path(p).resolve(strict=True) for p in (source, reference)]
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or index < 0:
            raise ValueError("Index must be a nonnegative integer")
        if not all(p.is_file() for p in paths):
            raise ValueError("Point cloud inputs must be regular files")
        return validate_pose(self.model.register(*paths, int(index)))
