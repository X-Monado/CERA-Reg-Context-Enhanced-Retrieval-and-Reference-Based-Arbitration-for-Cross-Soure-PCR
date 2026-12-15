# CERA-Reg 2.6.0rc1

This candidate combines the indoor protected plane update, small-object
surface ranking, geometry reuse and optional CUDA kernels with the retained
outdoor pipeline. The encoder, fine-head and scoring weights match the
previous 2.5 release. The previous indoor settings remain available in
`configs/indoor_reference.json`. The historical no-local LiDAR ablation
uses `configs/lidar_no_local.json`.

## Reproduce the checks

Run from the repository root after installing dependencies. CPU contract
tests use synthetic inputs and require no model files.

```bash
python -m unittest discover -s tests -v
bash scripts/build_all.sh
python scripts/check_core.py --load-encoder
python scripts/check_indoor_speed.py
python scripts/check_guarded.py
python scripts/check_outdoor_speed.py
```

The last four commands expect the build and trusted weights described in
the [installation guide](README.md). To test the portable path without
optional kernels, build only `scripts/build.sh` in a fresh checkout.
Accelerated checks require the full build. Use a new evaluation directory
when changing native binaries or runtime options.

## Prepare a distribution

```bash
python scripts/package.py
python scripts/package.py --weights --training
cd artifacts/v2.6.0rc1
sha256sum -c SHA256SUMS
```

The first command packages source only. The second is for maintainers with
all verified assets and replaces the checksum list for that invocation.
Use a new destination via `--dest` when changing the set of artifacts.
Check the source manifest in `provenance/source_map.json` and review
the files in the source archive before publishing.

| Archive suffix | Contents | Intended distribution |
|---|---|---|
| source | Code, documentation, tests, result summaries and manifests | Git repository |
| weights | Inference assets | Release attachment after redistribution review |
| scorer-training | Prepared training evidence from 3DMatch | Optional, subject to separate permission |

Do not commit local experiments, binaries, model files or raw datasets.
Retain upstream notices and verify all redistribution rights before sharing
assets. Confirm download links and update the README after publication.
