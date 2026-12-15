"""Cross3DReg timing with a balanced diagnostic or proportional 100-pair panel."""

import argparse, hashlib, functools, json, os, time
from collections import Counter
from pathlib import Path
import torch, numpy as np
from evaluate import pairs, default_root, score, outdoor_runtime
from cera_reg.registration import Registration
from cera_reg.outdoor import pipeline as mod
from cera_reg.runtime import ROOT, save_json
from cera_reg import __version__

PANEL = [167, 3216, 3323, 240, 3202, 3302, 1599, 3224, 3690, 2973, 3233, 3950]
WARM = 3


def proportional_panel(rows):
    """Allocate 100 pairs by largest remainders from the original split sizes."""
    rng = np.random.default_rng(20261212)
    ids = []
    for seq, count in [("08", 77), ("09", 1), ("10", 22)]:
        eligible = [i for i, _, _, scene, _ in rows if str(scene) == seq and i != WARM]
        ids.extend(rng.choice(eligible, count, replace=False).tolist())
    rng.shuffle(ids)
    return ids


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def fingerprint(*args):
    h = hashlib.sha256()
    for a in args:
        if isinstance(a, np.ndarray):
            h.update(str((a.shape, str(a.dtype))).encode())
            h.update(a.tobytes())
        elif isinstance(a, (list, tuple)):
            h.update(fingerprint(*a).encode())
        else:
            h.update(str(a).encode())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--stages", action="store_true")
    p.add_argument("--reverse", action="store_true")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--only", nargs="+", type=int, help="Explicit zero-based indices")
    g.add_argument("--panel100", action="store_true", help="Fixed 77/1/22 proportional timing panel")
    args = p.parse_args()
    root = default_root("Cross3DReg")
    rows = list(pairs("Cross3DReg", root))
    if len(rows) != 4145:
        p.error("Expected the complete test metadata with 4145 entries")
    ids = proportional_panel(rows) if args.panel100 else args.only or PANEL
    if WARM in ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(rows):
        p.error("Use unique, valid pair indices and reserve index 3 for warm-up")
    if args.reverse:
        ids = ids[::-1]
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    model = Registration("Cross3DReg")
    net = model.model.net
    setup = stamp() - start
    save_json(
        dest / "benchmark.json",
        dict(
            warm=WARM,
            ids=ids,
            version=__version__,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            root=str(ROOT),
            settings=model.protocol,
            threads=os.environ.get("CERA_GRAPH_THREADS", "1"),
            setup=setup,
            runtime=outdoor_runtime(),
            stages=args.stages,
            weights=json.loads((ROOT / "weights/outdoor/manifest.json").read_text()),
            source_hashes={
                str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in (ROOT / "cera_reg/outdoor").glob("*.py")
            },
        ),
    )

    def wrap(obj, func, key=None):
        f = getattr(obj, func)
        name = key or func

        @functools.wraps(f)
        def timed(*a, **kw):
            start = stamp()
            result = f(*a, **kw)
            times[name] += stamp() - start
            if name in ("capped_pool", "arbitrate", "select"):
                records[name].append(result)
            if name == "prepare":
                sizes.extend(result["lengths"][0].cpu().tolist())
            return result

        setattr(obj, func, timed)

    if args.stages:
        for f in [
            "prepare",
            "capped_pool",
            "arbitrate",
            "finalize",
            "global_options",
            "refine_seed",
            "polish",
            "choose",
        ]:
            wrap(mod, f)
        wrap(mod, "registration_collate_fn_stack_mode", "graph")
        wrap(model.model.backend, "select")
        for f in ["backbone", "transformer", "lgr"]:
            wrap(getattr(net, f), "forward", f)
        wrap(net, "forward", "network")
    measurements = []
    for i in [WARM] + ids:
        _, src, ref, seq, meta = rows[i]
        times, sizes = Counter(), []
        records = {k: [] for k in ("capped_pool", "arbitrate", "select")}
        torch.cuda.reset_peak_memory_stats()
        start = stamp()
        pose = model.register(src, ref, i)
        elapsed = stamp() - start
        peak = torch.cuda.max_memory_allocated() / 2**20
        result = dict(
            index=i,
            seq=seq,
            frame=meta["frame0"],
            warmup=i == WARM,
            elapsed=elapsed,
            peak_mib=peak,
            pose=pose.tolist(),
            metrics=score(root, "Cross3DReg", seq, meta, pose),
            stages=times,
            inputs=sizes,
        )
        if args.stages:
            result["audit"] = {k: fingerprint(v) for k, v in records.items()}
            result["pools"] = [(len(t[3]), len(t[0]), int(t[2])) for t in records["capped_pool"]]
            result["winners"] = [int(v[2]) for v in records["select"]]
            result["alternatives"] = len(records["arbitrate"][0][1])
        save_json(dest / f"{i:04d}.json", result)
        if i != WARM:
            measurements.append(elapsed)
        print(i, seq, round(elapsed, 4), round(peak), result["metrics"]["success"], flush=True)

    print(f"{len(measurements)} pairs, {np.mean(measurements):.4f} s/pair excluding warm-up")


if __name__ == "__main__":
    main()
