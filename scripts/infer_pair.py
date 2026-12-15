"""Estimate one rigid transform from source to reference in metres."""

import sys
from pathlib import Path
import argparse
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cera_reg.registration import Registration, PROFILES, DEFAULT
from cera_reg.runtime import save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=PROFILES, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.output and args.output.exists():
        p.error("Choose a new output file")
    engine = Registration(args.profile, args.config)
    pose = engine.register(args.source, args.reference, args.index)
    row = dict(**engine.protocol, index=args.index, pose=pose.tolist(), direction="source_to_reference")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_json(args.output, row)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
