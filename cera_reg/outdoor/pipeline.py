"""Cross3DReg inference. Both heads process the same pair and share its encoder."""

import json
from copy import deepcopy
from contextlib import nullcontext
from concurrent.futures import Future, ThreadPoolExecutor
import joblib
import torch
import numpy as np
import open3d as o3d
from easydict import EasyDict
from scipy.spatial.transform import Rotation
from geotransformer.utils.data import registration_collate_fn_stack_mode
from geotransformer.utils.torch import to_cuda
from ..data import seed_all
from ..runtime import ROOT, setup, check_points
from ..pipeline import verify_weights
from . import arbitration as arb
from .candidates import make_probes
from .search import workers
from .model import create_model
from .outdoor_fine import LocalSelfAttentionFineMatching
from .constants import SCALE
from .inference import FrozenBackend, capped_pool, refine_seed, global_options
from .surface import prepare_blocks, prepare_polish, block_fits, agrees, polish, view, evidence, support


def arbitrate(predictions, pools, backend, views=None):
    seeds = []
    if views is None:
        views = [
            arb.cloud(predictions[0][f"{side}_points"].cpu().numpy() / SCALE) for side in ("src", "ref")
        ]
    initial = pools[0][0][pools[0][2]]
    if any(v is None for v in views):
        return initial, []
    for pool, fallback in zip(pools, ({}, backend.spec["fallback"])):
        seeds.append(refine_seed(views, pool[0][pool[2]], backend.spec, fallback))
    pair = np.stack(seeds)
    swap = False
    if not np.allclose(pair[0], pair[1], atol=1e-8, rtol=0):
        geometry, displacement = arb.shared_geometry(views, pair)
        angle = Rotation.from_matrix(pair[0, :3, :3].T @ pair[1, :3, :3]).magnitude() * 180 / np.pi
        shift = np.linalg.norm(pair[0, :3, 3] - pair[1, :3, 3])
        row = dict(
            fixed=False,
            geometry=geometry,
            delta=[angle, shift, *displacement],
            match=[arb.match_evidence(pred, pair) for pred in predictions],
        )
        swap = arb.pose_protection_select(row, backend.protection)
    args = (views, predictions, seeds[int(swap)], seeds[int(not swap)], pools[0][0], pools[0][1])
    short = arb.candidate_recheck_options(*args)
    mixed = arb.hybrid_pool_options(*args)
    polished = arb.build_options(lambda *_: short, backend.margin, backend.fusion, backend.fixed)(*args)
    pose, candidates, option = backend.select(short, mixed, polished)
    options = global_options(predictions, pools, pose, diagnostics=False)
    return pose, options.get("global", ([], None))[0]


def distant(anchor, alternatives):
    return [
        p
        for p in alternatives
        if Rotation.from_matrix(anchor[:3, :3].T @ p[:3, :3]).magnitude() > np.deg2rad(30.0)
    ]


def choose(anchor, alternatives, clouds, reciprocal):
    alts = distant(anchor, alternatives)
    if not alts:
        return anchor
    poses = [anchor, *alts]
    z = np.stack([support(*clouds, p)[0] for p in poses]) if reciprocal else evidence(*clouds, poses)
    delta = z - z[:1]
    rank = delta.mean(2).min(1)
    margin, threshold = (0.025, 0.01) if reciprocal else (0.015, 0.005)
    valid = (rank > margin) & ((delta > threshold).sum(2).min(1) >= 3)
    return poses[int(np.argmax(np.where(valid, rank, -np.inf)))] if valid.any() else anchor


def finalize(src, ref, seed, alternatives, surfaces=None, blocks=None):
    # Only the rotation of the bounded GICP update can affect this anchor.
    update = polish(src, ref, seed, surfaces)
    delta = Rotation.from_matrix(update[:3, :3] @ seed[:3, :3].T).as_rotvec()
    fits = block_fits(dict(pcd0=src, pcd1=ref), seed, blocks) if np.linalg.norm(delta) > 1e-7 else []
    step = 1 if len(fits) and agrees(fits[:, :3], delta) else 0.5
    anchor = seed.copy()
    anchor[:3, :3] = Rotation.from_rotvec(step * delta).as_matrix() @ seed[:3, :3]
    if not distant(anchor, alternatives):
        return anchor
    clouds = [view(src), view(ref)]
    for reciprocal in (False, True):
        anchor = choose(anchor, alternatives, clouds, reciprocal)
    return anchor


def prepare(src, ref, cfg, *, context=None):
    sample = dict(transform=np.eye(4, dtype=np.float32))
    for side, path in (("src", src), ("ref", ref)):
        cloud = o3d.io.read_point_cloud(str(path))
        if context is not None:
            context[side] = cloud
        xyz = np.asarray(cloud.points, dtype=np.float32)
        check_points(xyz, path)
        cloud = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(np.ascontiguousarray(xyz, dtype=np.float64))
        )
        pts = np.asarray(cloud.voxel_down_sample(cfg["voxel_m"]).points, dtype=np.float32)
        if len(pts) > cfg["limit"]:
            pts = pts[np.random.permutation(len(pts))[: cfg["limit"]]]
        check_points(pts, path)
        sample[side + "_points"] = pts * SCALE
        sample[side + "_feats"] = np.ones((len(pts), 1), np.float32)
    batch = registration_collate_fn_stack_mode(
        [sample], 4, 0.025, 0.0625, cfg["neighbors"], nearest_upsampling=True
    )
    if context is not None:
        # Match the two slices in model.forward, using the original CPU tensors.
        for level in (0, 1):
            points = batch["points"][level].numpy() / SCALE
            n = int(batch["lengths"][level][0])
            context[("xyz", "fine")[level]] = (points[n:], points[:n])
    return to_cuda(batch)


def prepare_probes(xyz, fine):
    return [make_probes(x, f) for x, f in zip(xyz, fine)]


def prepare_views(xyz):
    return [arb.cloud(x) for x in xyz]


class OutdoorRegistration:
    def __init__(self, cfg):
        setup()
        self.cfg = cfg
        weights = ROOT / "weights/outdoor"
        verify_weights(weights, outdoor=True)
        model_cfg = EasyDict(json.loads((ROOT / "configs/outdoor_model.json").read_text()))
        net = create_model(model_cfg)
        net.outdoor_fine = LocalSelfAttentionFineMatching(coordinate_scale=SCALE, use_metric=True)
        net.load_state_dict(torch.load(weights / "encoder.pt", map_location="cpu", weights_only=True))
        self.net = net.eval().requires_grad_(False).cuda()
        self.states = [
            {k: v.cpu().clone() for k, v in net.outdoor_fine.state_dict().items()},
            torch.load(weights / "alternate_head.pt", map_location="cpu", weights_only=True),
        ]
        # Retain the two frozen fine heads on-device. No data-dependent
        # tensors survive a pair. Unsupported backends keep the original path.
        self.alternate = None
        if self.net.registration_backend == "lgr":
            self.alternate = deepcopy(net.outdoor_fine)
            self.alternate.load_state_dict(self.states[1])
        self.backend = FrozenBackend(joblib.load(weights / "selectors.joblib"))

    @torch.no_grad()
    def register(self, src, ref, index=0):
        seed_all(self.backend.spec["seed"] + index)
        context = {}
        data = prepare(src, ref, self.cfg, context=context)
        source, reference = context["src"], context["ref"]
        xyz, fine = context["xyz"], context["fine"]
        # CPU-only work for this pair can overlap the two GPU passes. Keep
        # one background worker at most, and wait for it even on exceptions.
        executor = ThreadPoolExecutor(max_workers=1) if workers() > 1 else nullcontext()
        with executor as pool:
            if pool:
                probes = pool.submit(prepare_probes, xyz, fine)
                views = pool.submit(prepare_views, xyz)
                surfaces = pool.submit(prepare_polish, source, reference)
                blocks = pool.submit(prepare_blocks, source, reference)
            else:
                probes = prepare_probes(xyz, fine)
            predictions, pools = self.hypotheses(data, index, probes)
            seed, alternatives = arbitrate(
                predictions, pools, self.backend, views.result() if pool else None
            )
            return finalize(
                source,
                reference,
                seed,
                alternatives,
                surfaces.result() if pool else None,
                blocks.result() if pool else None,
            )

    def hypotheses(self, data, index, probes):
        net = self.net
        if self.alternate is None or net.training:
            return self._separate_passes(data, index, probes)
        predictions, pools, patches = [], [], []
        for head in (net.outdoor_fine, self.alternate):
            steps, incoming = [], []
            handles = [
                net.lgr.procrustes.register_forward_hook(lambda _, args, x: steps.append(x)),
                net.lgr.register_forward_pre_hook(lambda _, args: incoming.append(args)),
            ]
            try:
                if not predictions:
                    handles.append(head.register_forward_pre_hook(lambda _, args: patches.append(args)))
                    pred = net(data)
                    node_scores = incoming[0][-1]
                else:
                    # The same coarse patch ordering, masks and scores feed
                    # both heads. Only affinity, transport and LGR differ.
                    _, _, rm, sm, rp, sp = patches[0]
                    scores = net.optimal_transport(head(*patches[0]), rm, sm)
                    ref, src, w, pose = net.lgr(rp, sp, rm, sm, scores[:, :-1, :-1], node_scores)
                    pred = dict(predictions[0], matching_scores=scores, ref_corr_points=ref,
                                src_corr_points=src, corr_scores=w, estimated_transform=pose)
            finally:
                for handle in handles:
                    handle.remove()
            if isinstance(probes, Future):
                probes = probes.result()
            pools.append(capped_pool(net, pred, steps, incoming[0], index,
                                     self.backend.heads, self.backend.direction, probes))
            predictions.append(pred)
        return predictions, pools

    def _separate_passes(self, data, index, probes):
        net = self.net
        steps, incoming = [], []
        a = net.lgr.procrustes.register_forward_hook(lambda _, args, x: steps.append(x))
        b = net.lgr.register_forward_pre_hook(lambda _, args: incoming.append(args))
        shared = {}

        def reuse(key, fn):
            def once(*args, **kwargs):
                if key not in shared:
                    shared[key] = fn(*args, **kwargs)
                return shared[key]

            return once

        original = net.backbone.forward, net.transformer.forward
        net.backbone.forward, net.transformer.forward = (reuse(i, fn) for i, fn in enumerate(original))
        predictions, pools = [], []
        try:
            for state in self.states:
                steps.clear()
                incoming.clear()
                net.outdoor_fine.load_state_dict(state)
                pred = net(data)
                if isinstance(probes, Future):
                    probes = probes.result()
                pools.append(
                    capped_pool(
                        net,
                        pred,
                        steps,
                        incoming[0],
                        index,
                        self.backend.heads,
                        self.backend.direction,
                        probes,
                    )
                )
                predictions.append(pred)
        finally:
            a.remove()
            b.remove()
            net.backbone.forward, net.transformer.forward = original
        return predictions, pools
