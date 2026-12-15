"""Re-fit the matched secondary fine head on the frozen outdoor model."""

import argparse
import json
import os
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cera_reg.runtime import ROOT, setup
from cera_reg.registration import settings
from cera_reg.data import seed_all
from cera_reg.outdoor.constants import SCALE
from cera_reg.outdoor.dataset import Cross3DRegPairDataset
from cera_reg.outdoor.outdoor_fine import mixed_region_loss
from cera_reg.outdoor.pipeline import OutdoorRegistration
from geotransformer.utils.data import registration_collate_fn_stack_mode
from geotransformer.utils.torch import to_cuda


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, default=Path(os.getenv("CERA_CROSS3DREG_ROOT", ROOT / "data/Cross3DReg"))
    )
    p.add_argument("--config", type=Path, default=ROOT / "configs/alternate_head.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, help="Stop after this total number of updates")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    cfg = settings("Cross3DReg")
    plan = json.loads(args.config.read_text())
    order = plan["order"]
    steps = len(order) if args.steps is None else args.steps
    if not 0 < steps <= len(order):
        p.error("Number of steps is outside the training schedule")
    ds = Cross3DRegPairDataset(
        str(args.root),
        "train",
        voxel_size=cfg["voxel_m"],
        point_limit=cfg["limit"],
        scale_factor=SCALE,
        compute_overlap=False,
        use_augmentation=True,
    )
    if len(ds) != 7772 or min(order) < 0 or max(order) >= len(ds):
        p.error("Training metadata and pair order differ")
    if args.dry_run:
        print("Training schedule validated", len(order), len(ds))
        return
    if (ROOT / "weights").resolve() in [args.output.resolve(), *args.output.resolve().parents]:
        p.error("Use an output directory outside the release weights")
    args.output.mkdir(parents=True, exist_ok=True)
    setup()
    net = OutdoorRegistration(cfg).net
    # Keep all normalisation layers in evaluation mode except those in the fine head.
    net.outdoor_fine.requires_grad_(True).train()
    net.training = True
    net.use_predicted_region_loss = True
    net.skip_training_registration = True
    opt = torch.optim.AdamW(
        net.outdoor_fine.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"]
    )
    protocol = dict(
        plan=plan,
        root=str(args.root.resolve()),
        profile=cfg,
        manifest=json.loads((ROOT / "weights/outdoor/manifest.json").read_text()),
    )
    checkpoint = args.output / "checkpoint.pt"
    rows = []
    if checkpoint.exists():
        prior = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if prior["protocol"] != protocol:
            p.error("Resume configuration mismatch")
        net.outdoor_fine.load_state_dict(prior["fine"])
        opt.load_state_dict(prior["optimizer"])
        rows = prior["rows"]
        if len(rows) > steps or [r["index"] for r in rows] != order[: len(rows)]:
            p.error("Checkpoint progress does not match the requested schedule")
    for count, index in enumerate(order[len(rows) : steps], len(rows) + 1):
        seed_all(plan["seed"] + index)
        sample = ds[index]
        inputs = to_cuda(
            registration_collate_fn_stack_mode([sample], 4, 0.025, 0.0625, cfg["neighbors"])
        )
        opt.zero_grad(set_to_none=True)
        pred = net(inputs)
        loss, stats = mixed_region_loss(pred)
        if not torch.isfinite(loss):
            raise FloatingPointError(index)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            net.outdoor_fine.parameters(), plan["grad_clip"], error_if_nonfinite=True
        )
        opt.step()
        rows.append(dict(index=index, loss=float(loss.detach()), **stats))
        if count % 20 == 0 or count == steps:
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(
                dict(
                    protocol=protocol,
                    rows=rows,
                    fine=net.outdoor_fine.state_dict(),
                    optimizer=opt.state_dict(),
                ),
                tmp,
            )
            tmp.replace(checkpoint)
            print(count, rows[-1], flush=True)
    dest = args.output / "alternate_head.pt"
    temp = dest.with_suffix(".tmp")
    torch.save(net.outdoor_fine.state_dict(), temp)
    temp.replace(dest)


if __name__ == "__main__":
    main()
