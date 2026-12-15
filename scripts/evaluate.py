"""Run a resumable evaluation, preserving the original pair indices and seeds."""

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cera_reg.registration import Registration, PROFILES, DEFAULT, settings, validate_pose
from cera_reg.runtime import ROOT, save_json
from cera_reg import __version__

EXCLUDE = {"easy/duck", "easy/duckpart", "hard/lab4", "hard/lab6", "hard/labcorner"}
MATCH = ("3DMatch", "3DLoMatch")


def default_root(profile):
    name = "3DMatch" if profile in MATCH else "3DCSR" if profile.startswith("kinect") else profile
    return Path(os.getenv("CERA_" + name.upper() + "_ROOT", ROOT / "data" / name))


def pairs(profile, root):
    if profile == "Cross3DReg":
        rows = joblib.load(root / "metadata/test.pkl")
        for i, e in enumerate(rows):
            paths = [root / e[k].replace(chr(92), "/") for k in ("pcd0", "pcd1")]
            yield i, *paths, str(e["seq_id"]), e
    elif profile in MATCH:
        with (root / f"metadata/{profile}.pkl").open("rb") as stream:
            rows = pickle.load(stream)
        for i, e in enumerate(rows):
            yield i, root / "data" / e["pcd1"], root / "data" / e["pcd0"], e["scene_name"], e
    else:
        sfm = profile == "kinect_sfm"
        directory = root / profile
        folders = (
            sorted(directory.glob("scene*/pair*"))
            if not sfm
            else [p for k in ("easy", "hard") for p in sorted((directory / k).glob("*")) if p.is_dir()]
        )
        i = 0
        for d in folders:
            src, ref, gt = d / ("sfm.ply" if sfm else "lidar.ply"), d / "kinect.ply", d / "T_gt.txt"
            if all(p.is_file() for p in (src, ref, gt)):
                yield i, src, ref, d.relative_to(directory).as_posix(), gt
                i += 1


@lru_cache(maxsize=8)
def official(root, profile, scene):
    from geotransformer.datasets.registration.threedmatch.utils import (
        get_gt_logs_and_infos,
        get_num_fragments,
    )

    return get_gt_logs_and_infos(
        str(root / "metadata/benchmarks" / profile / scene), get_num_fragments(scene)
    )


def score(root, profile, scene, meta, pose):
    if profile in MATCH:
        from geotransformer.datasets.registration.threedmatch.utils import compute_transform_error

        ids, logs, infos = official(root, profile, scene)
        j = int(ids[meta["frag_id0"], meta["frag_id1"]])
        if j < 0:
            return None
        gt = logs[j]["transform"]
        valid = compute_transform_error(gt, infos[j]["covariance"], pose) < 0.04
    else:
        gt = np.asarray(meta["transform"]) if profile == "Cross3DReg" else np.loadtxt(meta)
    angle = np.degrees(np.arccos(np.clip((np.trace(pose[:3, :3].T @ gt[:3, :3]) - 1) / 2, -1, 1)))
    cm = 100 * np.linalg.norm(pose[:3, 3] - gt[:3, 3])
    if profile not in MATCH:
        valid = (angle < 2 and cm < 50) if profile == "Cross3DReg" else (angle < 15 and cm < 30)
    return dict(success=bool(valid), rre_deg=float(angle), rte_cm=float(cm))


def aggregate(group, macro):
    eligible = [r for r in group if r["metrics"] is not None]
    scenes = defaultdict(list)
    for r in eligible:
        scenes[r["scene"] if macro else "all"].append(r["metrics"])
    rr = []
    errors = []
    for rows in scenes.values():
        good = [(v["rre_deg"], v["rte_cm"]) for v in rows if v["success"]]
        rr.append(100.0 * len(good) / len(rows))
        if good:
            errors.append(np.mean(good, axis=0))
    a, b = np.mean(errors, axis=0) if errors else (None, None)
    # These additional means are pooled over eligible pairs, including failures.
    # Existing error fields retain the successful-pair (or successful-scene) protocol.
    return dict(
        all_pair_rre_deg=(
            float(np.mean([r["metrics"]["rre_deg"] for r in eligible])) if eligible else None
        ),
        all_pair_rte_cm=float(np.mean([r["metrics"]["rte_cm"] for r in eligible])) if eligible else None,
        inputs=len(group),
        eligible=len(eligible),
        success=sum(int(r["metrics"]["success"]) for r in eligible),
        rr_pct=np.mean(rr) if rr else None,
        rre_deg=a,
        rte_cm=b,
        aggregation="scene_macro" if macro else "pair_mean",
        groups=len(rr),
        groups_with_success=len(errors),
    )


def outdoor_runtime():
    libraries = {}
    for name in ("outdoor_cpu", "outdoor_cuda", "bounded_radius"):
        path = ROOT / "geotransformer" / (name + ".so")
        libraries[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    return dict(
        threads=os.getenv("CERA_GRAPH_THREADS", "1"),
        disable_cuda=os.getenv("CERA_DISABLE_OUTDOOR_CUDA") == "1",
        disable_cpu=os.getenv("CERA_DISABLE_OUTDOOR_CPU") == "1",
        libraries=libraries,
    )


def runtime_signature():
    """Pin implementation, extensions and all CERA computation switches on resume."""
    import torch
    import open3d

    files = sorted(
        f
        for name in ("cera_reg", "geotransformer")
        for f in (ROOT / name).rglob("*")
        if f.suffix in (".py", ".so", ".ply")
    )
    digest = hashlib.sha256()
    for f in files + [Path(__file__).resolve()]:
        digest.update(f.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(f.read_bytes()).digest())
    options = (
        "CERA_GRAPH_THREADS",
        "CERA_CPU_MEMBERS",
        "CERA_CSR_LEGACY",
        "CERA_DENSE_CPU",
        "CERA_DISABLE_CPU_LOOPS",
        "CERA_DISABLE_CUDA_SEARCH",
        "CERA_DISABLE_ORDERED",
        "CERA_DISABLE_OUTDOOR_CPU",
        "CERA_DISABLE_OUTDOOR_CUDA",
        "CERA_DISABLE_TOPK",
        "CERA_FULL_EIGH",
        "CERA_FULL_UPSAMPLING",
        "CERA_GEOMETRY_CACHE_MIB",
        "CERA_REBUILD_GEOMETRY",
        "CERA_SERIAL_DENSE",
        "CERA_SERIAL_HYPOTHESES",
        "CERA_SERIAL_SEEDS",
        "CERA_SERIAL_UPDATES",
        "CERA_STANDARD_KPCONV",
        "CERA_STANDARD_SINCOS",
    )
    switches = {k: os.getenv(k) for k in options}
    return dict(
        sha256=digest.hexdigest(),
        switches=switches,
        torch=str(torch.__version__),
        open3d=open3d.__version__,
        numpy=np.__version__,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=PROFILES, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--indices", nargs="+", type=int)
    g.add_argument("--limit", type=int)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    profile = args.profile
    root = (args.root or default_root(profile)).resolve(strict=True)
    entries = list(pairs(profile, root))
    if not entries:
        p.error("No complete dataset pairs found under " + str(root))
    expected = {
        "Cross3DReg": 4145,
        "kinect_lidar": 165,
        "kinect_sfm": 37,
        "3DMatch": 1623,
        "3DLoMatch": 1781,
    }
    if len(entries) != expected[profile]:
        p.error(
            f"Expected {expected[profile]} pairs, found {len(entries)}. Preserve all IDs or use infer_pair.py."
        )
    if args.limit is not None and args.limit <= 0:
        p.error("Limit must be positive")
    indices = args.indices or list(range(len(entries)))[: args.limit]
    if min(indices) < 0 or max(indices) >= len(entries) or len(set(indices)) != len(indices):
        p.error("Invalid pair indices")
    folder = args.output
    if args.summarize_only and not (folder / "protocol.json").is_file():
        p.error("No evaluation protocol found. Check the output directory.")
    folder.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "weights" / ("outdoor" if profile == "Cross3DReg" else "") / "manifest.json"
    lock = dict(
        version=__version__,
        profile=profile,
        root=str(root),
        settings=settings(profile, args.config),
        weights=json.loads(manifest.read_text()),
        pairs=len(entries),
        order=hashlib.sha256(json.dumps([(str(r[1]), str(r[2])) for r in entries]).encode()).hexdigest(),
    )
    lock["runtime"] = runtime_signature()
    if profile == "Cross3DReg":
        lock["model"] = json.loads((ROOT / "configs/outdoor_model.json").read_text())
    if profile == "kinect_sfm":
        actual = {e[0]: e[3] for e in entries if e[3] in EXCLUDE}
        if set(actual) != {10, 11, 28, 30, 31} or set(actual.values()) != EXCLUDE:
            p.error("Unexpected SfM layout. Keep all 37 original entries in lexicographic order.")
        lock["fixed32_excluded"] = sorted(EXCLUDE)
    path = folder / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != lock:
            p.error("Protocol changed. Choose another output folder.")
    elif any(folder.iterdir()):
        p.error("Nonempty directory without a valid protocol")
    else:
        save_json(path, lock)
    engine = None
    rows = []
    for i in indices:
        _, src, ref, scene, meta = entries[i]
        path = folder / f"{i:04}.json"
        if path.exists():
            r = json.loads(path.read_text())
            if r["index"] != i or r["scene"] != scene:
                raise ValueError(f"Wrong cached pair {i}")
            # Derive the metrics from the stored prediction and current labels.
            r["metrics"] = score(root, profile, scene, meta, validate_pose(r["pose"]))
        elif args.summarize_only:
            continue
        else:
            if engine is None:
                engine = Registration(profile, args.config)
            pose = engine.register(src, ref, i)
            r = dict(
                index=i, scene=scene, pose=pose.tolist(), metrics=score(root, profile, scene, meta, pose)
            )
            save_json(path, r)
            print(i, scene, r["metrics"], flush=True)
        rows.append(r)
    if not rows:
        p.error("No completed selected pairs")
    summary = dict(
        profile=profile,
        requested=len(indices),
        processed=len(rows),
        requested_complete=len(rows) == len(indices),
        available=len(entries),
        complete=len(rows) == len(entries),
        results=aggregate(rows, profile in MATCH),
    )
    if profile == "kinect_sfm":
        subset = [r for r in rows if r["scene"] not in EXCLUDE]
        summary["fixed32_subset"] = dict(aggregate(subset, False), complete=len(subset) == 32)
    save_json(folder / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
