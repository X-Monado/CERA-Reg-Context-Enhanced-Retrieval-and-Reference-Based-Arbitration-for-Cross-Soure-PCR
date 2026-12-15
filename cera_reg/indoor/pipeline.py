"""Bidirectional indoor registration for raw sensor clouds and 3DMatch fragments."""

import numpy as np
import open3d as o3d
import torch
from ..data import collate, seed_all
from ..input_protocol import bound_coarse
from ..pipeline import CERAReg
from ..backbone.fine_global_prior import share_cover
from ..runtime import setup, check_points
from .geometry import match, alternatives, solve, build_surfaces, prepare_forward
from .accelerate import ascii_xyz
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os


def read_cloud(path):
    if str(path).endswith((".pt", ".pth")):
        points = np.asarray(torch.load(path, map_location="cpu", weights_only=False), dtype=np.float32)
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    else:
        xyz = ascii_xyz(Path(path))
        cloud = (
            o3d.io.read_point_cloud(str(path))
            if xyz is None
            else o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
        )
    check_points(np.asarray(cloud.points), path)
    return cloud


def prepare(clouds, cfg, surface_clouds=None):
    xyz = [np.asarray(c.points) for c in clouds]
    if cfg["voxel_m"] is None:
        return [p.astype(np.float32) for p in xyz], 1.0, [np.zeros(3)] * 2
    centers = [np.median(p, axis=0) for p in xyz]
    radius = max(np.quantile(np.linalg.norm(p - c, axis=1), 0.9) for p, c in zip(xyz, centers))
    scale = float(np.clip(2.0 / max(radius, 1e-6), 0.1, 1.0))
    if scale == 1:
        centers = [np.zeros(3)] * 2
    points = []
    for pc, c in zip(clouds, centers):
        sampled = pc.voxel_down_sample(cfg["voxel_m"])
        if surface_clouds is not None and cfg["voxel_m"] == 0.03:
            surface_clouds.append(sampled)
        p = np.asarray(sampled.points)
        if len(p) > cfg["limit"]:
            p = p[np.random.permutation(len(p))[: cfg["limit"]]]
        check_points(p, "voxelized cloud")
        points.append(((p - c) * scale).astype(np.float32))
    return points, scale, centers


def reverse_graph(raw):
    """Permute the two independent KPConv graphs, preserving padding and tie order."""
    lengths = [tuple(pair.tolist()) for pair in raw["lengths"]]

    def flip(data, level):
        a, b = data.split(lengths[level])
        return torch.cat((b, a))

    def edges(index, query, support):
        left, right = index.split(lengths[query])
        n, m = lengths[support]
        # Sentinel n+m stays fixed even when the two clouds differ in size.
        return torch.cat(
            (torch.where(right < n + m, right - n, right), torch.where(left < n + m, left + m, left))
        )

    return dict(
        raw,
        features=flip(raw["features"], 0),
        points=[flip(p, i) for i, p in enumerate(raw["points"])],
        lengths=[n.flip(0) for n in raw["lengths"]],
        neighbors=[edges(x, i, i) for i, x in enumerate(raw["neighbors"])],
        subsampling=[edges(x, i + 1, i) for i, x in enumerate(raw["subsampling"])],
        upsampling=[edges(x, i, i + 1) for i, x in enumerate(raw["upsampling"])],
    )


class IndoorRegistration:
    def __init__(self, cfg):
        setup()
        self.cfg = cfg
        if cfg["mode"] not in ("full", "no_local"):
            raise ValueError(cfg["mode"])
        self.encoder = CERAReg(device="cuda")
        self.fast = cfg["voxel_m"] is not None and os.environ.get("CERA_CSR_LEGACY") != "1"
        if self.fast and hasattr(self.encoder.model, "mh_registration"):
            self.encoder.model.mh_registration.guarded_spectrum = os.getenv("CERA_FULL_EIGH") != "1"

    def forward(self, raw, scale, centers, index, reverse):
        # Reuse the backbone descriptors and LGR correspondences from this exact pass.
        captured = {}

        def descriptors(module, args, values):
            captured["features"] = values[0]

        def correspondence(module, args, values):
            captured["edges"] = values[:3]

        net = self.encoder.model
        a = net.backbone.register_forward_hook(descriptors)
        b = net.lgr.register_forward_hook(correspondence)
        try:
            pose, _ = self.encoder.predict_collated(raw, 7351 + index)
        finally:
            a.remove()
            b.remove()
        ref, src, w = [x.cpu().numpy() for x in captured["edges"]]
        ids = np.argsort(-w, kind="stable")[:5000]
        t = pose.copy()
        t[:3, 3] = t[:3, 3] / scale + centers[0] - t[:3, :3] @ centers[1]
        edges = (src[ids] / scale + centers[1], ref[ids] / scale + centers[0], w[ids])
        if reverse:
            return np.linalg.inv(t), (edges[1], edges[0], edges[2])
        feat = captured["features"]
        n = int(raw["lengths"][1][0])
        xyz = raw["points"][1].numpy()
        x, y = xyz[n:] / scale + centers[1], xyz[:n] / scale + centers[0]
        t = match(x, y, feat[n:], feat[:n], t)[0]
        local = alternatives(x, y, feat[n:], feat[:n], t) if self.cfg["mode"] == "full" else None
        return t, edges, local

    @torch.no_grad()
    def register(self, src, ref, index=0):
        seed_all(7351 + index)
        clouds = [read_cloud(p) for p in (ref, src)]
        cached = []
        points, scale, centers = prepare(clouds, self.cfg, cached)
        # Normals and surface trees do not depend on either predicted transform.
        if int(os.getenv("CERA_GRAPH_THREADS", "1")) > 1:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(build_surfaces, clouds, index, cached)
                return self.solve_pair(points, scale, centers, index, future.result, pool)
        return self.solve_pair(
            points, scale, centers, index, lambda: build_surfaces(clouds, index, cached)
        )

    def solve_pair(self, points, scale, centers, index, surfaces, pool=None):
        item = dict(transform=np.eye(4, dtype=np.float32))
        for side, p in zip(("ref", "src"), points):
            item[side + "_points"] = p
            item[side + "_feats"] = np.ones((len(p), 1), np.float32)
        raw = bound_coarse(collate(item, self.encoder.cfg))[0]
        with share_cover() if self.fast else nullcontext():
            anchor, edges, local = self.forward(raw, scale, centers, index, False)
            # The single worker finishes surface construction before using the
            # per-pair caches. It never touches Torch or the reverse inference.
            work = None
            if self.fast and pool is not None:
                work = pool.submit(lambda: prepare_forward(surfaces(), anchor, edges, local))
            reverse, rev_edges = self.forward(reverse_graph(raw), scale, centers[::-1], index, True)
        return solve(
            surfaces(), index, anchor, edges, reverse, rev_edges, local, work.result() if work else None
        )
