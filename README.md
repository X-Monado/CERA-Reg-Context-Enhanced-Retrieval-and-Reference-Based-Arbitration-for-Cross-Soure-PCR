# CERA-Reg

**Context-Enhanced Retrieval and Reference-Based Arbitration for Cross-Source Point Cloud Registration**

[Repository](https://github.com/X-Monado/CERA-Reg-Context-Enhanced-Retrieval-and-Reference-Based-Arbitration-for-Cross-Soure-PCR) · [Datasets](data/DATASETS.md) · [Weights](weights/WEIGHTS.md) · [Evaluation](results/README.md) · [Release notes](RELEASE.md)

CERA-Reg estimates a rigid transform between two overlapping XYZ point clouds.
Both scans must use the same physical scale in metres. The returned matrix
maps **source to reference**. For points stored by row, use
`aligned = source @ T[:3, :3].T + T[:3, 3]`.

The model retrieves local matches in geometric context, builds alternative
poses and compares them with a reference estimate. Sensor profiles specify
the sampling scale, feature weights, candidate generation and verification.

- **Kinect–LiDAR** checks a plane and orientation update on fixed correspondences.
  Spatial partitions and bidirectional surface evidence can veto the update.
- **Kinect–SfM** preserves detail on small objects through scale-aware sampling,
  reranks existing poses by surface coverage and falls back to native scale
  when support is weak.
- **Cross3DReg** shares one encoder across two fine matching heads and uses
  directional evidence, protected selection, a bounded GICP rotation update
  and reciprocal surface verification.
- **3DMatch and 3DLoMatch** accept prepared indoor fragments and use full
  bidirectional registration.

## Installation

Run the following commands from the repository root on Linux. The tested
environment uses Python 3.8.20, PyTorch 2.4.0 with CUDA 12.4, a C++17 compiler
and an NVIDIA Tesla V100 with 32 GB. The standard build compiles CPU operators
against PyTorch. Network inference requires an NVIDIA GPU.

```bash
conda env create -f environment.yml
conda activate CERA-Reg
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
bash scripts/build.sh
python -m unittest discover -s tests -v
```

For the accelerated build, use `bash scripts/build_all.sh` in place of
`bash scripts/build.sh`. This also builds the OpenMP and CUDA extensions.
Use a matching CUDA toolkit with nvcc. The default architecture is native.
Set `CERA_CUDA_ARCH=sm_70` for V100 if explicit targeting is needed.
Rebuild when changing the Python or PyTorch ABI or GPU architecture.

## Model files

Use the code on `main` for **CERA-Reg 2.6.0rc1**. Its seven inference files
are identical to those in the [2.5.0 weight release](https://github.com/X-Monado/CERA-Reg-Context-Enhanced-Retrieval-and-Reference-Based-Arbitration-for-Cross-Soure-PCR/releases/tag/weight).
The source archives attached to that release contain the older code.

After building the project, run these commands from the repository root.
They download the [inference archive](https://github.com/X-Monado/CERA-Reg-Context-Enhanced-Retrieval-and-Reference-Based-Arbitration-for-Cross-Soure-PCR/releases/download/weight/CERA-Reg-v2.5.0-assets.tar.gz) (106 MiB), verify its SHA-256
digest, extract the weights and run a CPU loading check.

```bash
archive=CERA-Reg-v2.5.0-assets.tar.gz
base=https://github.com/X-Monado/CERA-Reg-Context-Enhanced-Retrieval-and-Reference-Based-Arbitration-for-Cross-Soure-PCR/releases/download/weight
curl -fL --retry 3 "$base/$archive" -o "$archive" &&
printf '%s  %s\n' 'eaa956e79f8dc79e5e8a1701d7e138b879b82133cb554400dbcfcb4163bf2e04' "$archive" | sha256sum -c - &&
tar -xzf "$archive" &&
python scripts/check_core.py --load-encoder
```

See the [weights guide](weights/WEIGHTS.md) for manual installation.
Select a GPU and set the thread counts before registration.

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CERA_GRAPH_THREADS=4
```

## Register a pair

Place your files as described in the [dataset guide](data/DATASETS.md).
Single-pair inference accepts explicit paths without a benchmark or ground truth.

```bash
python scripts/infer_pair.py --profile kinect_sfm \
  --source data/3DCSR/kinect_sfm/easy/TM/sfm.ply \
  --reference data/3DCSR/kinect_sfm/easy/TM/kinect.ply \
  --index 0 --output output/example.json
```

For repeated calls, load the model once per worker. The nonnegative pair
index controls random sampling. Use the original zero-based benchmark index
when reproducing a particular pair.

```python
from cera_reg.registration import Registration

model = Registration("kinect_lidar")
T = model.register("lidar.ply", "kinect.ply", index=0)
```

## Evaluate

The evaluator expects complete benchmark metadata, even for a subset.
Use `--root` to override a dataset path. Omit `--indices` to run a full split.

```bash
python scripts/evaluate.py --profile Cross3DReg --indices 1830 3223 4057 --output output/outdoor
python scripts/evaluate.py --profile kinect_lidar --indices 0 41 --output output/lidar
python scripts/evaluate.py --profile kinect_sfm --indices 3 10 23 --output output/sfm
python scripts/evaluate.py --profile 3DMatch --indices 120 --output output/match
python scripts/evaluate.py --profile 3DLoMatch --indices 120 --output output/lomatch
```

Repeat the same command to resume. Each worker needs its own output directory.
Use a fresh directory after changing code, settings, extensions, model files
or data. To compare with the earlier indoor pipeline, add
`--config configs/indoor_reference.json` and select a new output directory.

### Local benchmark results

| Dataset | Successful / eligible | RR (%) | RRE (°) | RTE (cm) |
|---|---:|---:|---:|---:|
| Cross3DReg | 3,641 / 4,145 | 87.84 | 0.74 | 16.22 |
| 3DCSR · Kinect–LiDAR | 120 / 165 | 72.73 | 2.41 | 12.61 |
| 3DCSR · Kinect–SfM, fixed subset | 31 / 32 | 96.88 | 1.49 | 5.33 |
| 3DCSR · Kinect–SfM, all pairs | 33 / 37 | 89.19 | 1.61 | 6.11 |
| 3DMatch | 1,231 / 1,279 | 94.72 | 1.83 | 6.64 |
| 3DLoMatch | 1,267 / 1,726 | 69.81 | 2.96 | 9.17 |

Errors in this table use successful registrations. 3DMatch and 3DLoMatch
use scene averages. The indoor cross-source settings were developed with
feedback from benchmark examples. See [protocols and limitations](results/README.md)
for pooled errors, eligible pairs and scope.

## Training

The supported training stages fit indoor scorers and an outdoor secondary
fine head on top of existing encoder weights. Encoder pretraining and the
full model-selection search are outside this release.

**Indoor scorers** require separate prepared 3DMatch training evidence.
The optional training archive contains 80 observations, including 48 for
the regional branch. It is excluded from the public inference release.
Run this step only if you have the prepared archive.

```bash
tar -xzf CERA-Reg-v2.6.0rc1-scorer-training.tar.gz
python scripts/train_scorers.py --manifest data/scorer_training/manifest.json --dry-run
python scripts/train_scorers.py --manifest data/scorer_training/manifest.json --output output/scorers
```

**Outdoor fine head** uses the Cross3DReg training split and the
[203-update schedule](configs/alternate_head.json). The second command
runs one update. The third resumes the same run.

```bash
python scripts/train_outdoor_head.py --output output/fine --dry-run
python scripts/train_outdoor_head.py --output output/fine --steps 1
python scripts/train_outdoor_head.py --output output/fine
```

### Code and attribution

The public API is in [registration.py](cera_reg/registration.py).
The [indoor](cera_reg/indoor/) and [outdoor](cera_reg/outdoor/) modules implement
profile-specific evidence and verification. [Configurations](configs/) contain
the settings used for evaluation.

CERA-Reg builds on [GeoTransformer](https://github.com/qinzheng93/GeoTransformer).
Keep the original [MIT license](LICENSE) and source notices with redistributed
code. Model and dataset providers retain their own distribution terms.
