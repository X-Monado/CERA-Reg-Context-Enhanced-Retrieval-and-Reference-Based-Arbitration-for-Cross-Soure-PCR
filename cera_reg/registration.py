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
    cfg = json.loads(Path(config).read_text())[profile]
    if (cfg["voxel_m"] is None) != (profile in ("3DMatch", "3DLoMatch")):
        raise ValueError("Only 3DMatch and 3DLoMatch accept preprocessed fragments")
    if cfg["voxel_m"] is not None and (cfg["voxel_m"] <= 0 or cfg["limit"] < 6):
        raise ValueError("Require a positive voxel size and at least six points")
    if profile == "Cross3DReg" and (len(cfg["neighbors"]) != 4 or min(cfg["neighbors"]) < 1):
        raise ValueError("Expected four positive neighborhood limits")
    return cfg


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
        if index < 0:
            raise ValueError("Index must be nonnegative")
        pose = self.model.register(*paths, index)
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or abs(np.linalg.det(pose[:3, :3]) - 1) > 1e-3
        ):
            raise RuntimeError("Invalid predicted rigid transform")
        return pose
