# CERA-Reg

**Context-Enhanced Retrieval and Reference-Based Arbitration for Cross-Source Point Cloud Registration**

[Repository](https://github.com/X-Monado/CERA-Reg-Context-Enhanced-Retrieval-and-Reference-Based-Arbitration-for-Cross-Soure-PCR) · [Data](data/DATASETS.md) · [Weights](weights/WEIGHTS.md) · [Results](results/README.md)

CERA-Reg estimates a rigid transform between two overlapping XYZ point clouds in metres.
The returned matrix maps **source to reference**. For row-wise points use
`aligned = source @ T[:3, :3].T + T[:3, 3]`. Inputs must share a physical scale.
No ground-truth transform or saved prediction is required for pair inference.

- **Outdoor.** A shared encoder feeds two metric fine-matching heads. Directional evidence ranks local hypotheses. A protected selection step, bounded GICP rotation update and reciprocal surface checks verify the pose.
- **Indoor.** Fine descriptors and superpoint context produce correspondences in both directions. Global and regional scores arbitrate against a reference estimate. Spatially distributed matches and oriented surfaces verify the result without ICP.

## Install

Run these commands from the extracted project root. Linux, a C++17 compiler and an
NVIDIA GPU are required for the tested inference path. The CPU extensions use
PyTorch headers and do not require nvcc.

```bash
conda env create -f environment.yml
conda activate CERA-Reg
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
bash scripts/build.sh
python -m pip check
```

Use an existing compatible CERA-Reg environment by activating it and rebuilding
the extensions. Rebuild after changing the Python or PyTorch ABI. Tests used
Python 3.8.20, torch 2.4.0+cu124 and a Tesla V100 32 GB.

### Faster indoor inference (optional)

After the standard build, select the target GPU and run the commands below.
The optional build requires a matching CUDA toolkit with nvcc (tested with
CUDA 12.4 on V100) and a C++17 compiler with OpenMP. Rebuild for a different GPU architecture. The standard
build works without these two libraries.

```bash
bash scripts/build_indoor.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CERA_GRAPH_THREADS=4
python scripts/check_indoor_speed.py
python scripts/check_guarded.py
```

Version 2.3 reuses sampling prefixes within each 3DCSR pair, prunes graph
queries at the requested radius and batches geometric support checks. The
background task can run forward pose verification alongside reverse inference.
As in 2.2, the optional kernels read supported ASCII PLY files, use CPU or CUDA
search by input size and combine evidence reductions on CUDA.

For the two 3DCSR profiles, multi-hypothesis estimation tries a double-precision
block Krylov projection at 2,304 correspondences or more. It checks residuals,
eigenvalue gaps, both possible signs of the dominant eigenvector and the winning
margin. An uncertain decision restores the sampling state and uses the full
eigensolver. The projection is approximate. Set `CERA_FULL_EIGH=1` before
constructing a model to force full spectral solves. The training recipe, weights
and final pose acceptance thresholds have not changed.

The default `CERA_GRAPH_THREADS=1` keeps the graph and surface stages serial.
The setting above enables four query workers and one background surface task
within a pair. It may use more than four CPU cores. For a fallback check,
set the thread count to 1 and set both `CERA_DISABLE_CUDA_SEARCH=1` and
`CERA_DISABLE_CPU_LOOPS=1` before starting Python. These switches turn off
the optional indoor libraries. Registration still requires a CUDA device.
Start a new evaluation directory when changing builds or runtime settings.
See [3DCSR timings](results/latency_3dcsr_v23.csv) and [protocol notes](results/README.md) for measurement scope.

### Faster outdoor inference

Version 2.5 adds an optional double-precision CUDA grid search for the 2 m
verification radius and a compiled CPU loop for normal and distance evidence.
Tied neighbors use the original SciPy tree. Large grids fall back to the CPU.
The outdoor upsampling graph stores only its consumed first neighbor.
The optional acceleration build requires a compatible nvcc and OpenMP C++17
compiler. The model and selection thresholds are unchanged.

After the standard build and asset installation, set the Cross3DReg root
as described in [the dataset guide](data/DATASETS.md). For the measured
configuration run the following commands with fresh output directories.

```bash
bash scripts/build_outdoor.sh
bash scripts/build_outdoor_cuda.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CERA_GRAPH_THREADS=4
python scripts/check_outdoor_speed.py
python scripts/bench_outdoor_speed.py output/cross3dreg_forward --panel100
python scripts/bench_outdoor_speed.py output/cross3dreg_reverse --panel100 --reverse
python scripts/bench_outdoor_speed.py output/cross3dreg_stages --panel100 --stages
```

The first build enables parallel graph construction. The optional second build
compiles both verification extensions. Set `CERA_DISABLE_OUTDOOR_CUDA=1` and
`CERA_DISABLE_OUTDOOR_CPU=1` before starting Python to use SciPy and NumPy
verification. A GPU is still needed for network inference. Set
`CERA_GRAPH_THREADS=1` to disable the background surface task and serialise
graph queries. Start a new evaluation directory when changing builds or options.

The [100-pair timing panel](results/latency_cross3dreg_v25.csv) averaged
0.838 s per pair on V100, down from 1.125 s with v2.4. Without `--panel100`,
the benchmark uses the original 12 diagnostic pairs. See the
[stage timings](results/stages_cross3dreg_v25.csv) and
[measurement details](results/README.md) for the two panels and time boundaries.

### Install model assets

The separate `CERA-Reg-v2.5.0-assets.tar.gz` contains the model files and optional
indoor training evidence. It is prepared for the project's
[Releases](https://github.com/X-Monado/CERA-Reg-Context-Enhanced-Retrieval-and-Reference-Based-Arbitration-for-Cross-Soure-PCR/releases).
Public download availability has not been confirmed. If you already have the populated
local release directory, skip extraction. Verify the archive checksum before loading
any model, joblib, pickle or dataset metadata.

```bash
tar -xzf CERA-Reg-v2.5.0-assets.tar.gz
python scripts/check_core.py --load-encoder
```

## Register one pair

Place the datasets as described in [data/DATASETS.md](data/DATASETS.md).
Select a visible GPU before starting Python. The following example uses SfM as
source and Kinect as reference.

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/infer_pair.py --profile kinect_sfm \
  --source data/3DCSR/kinect_sfm/easy/TM/sfm.ply \
  --reference data/3DCSR/kinect_sfm/easy/TM/kinect.ply \
  --output output/example.json
```

For an outdoor pair use `--profile Cross3DReg`, passing the hybrid LiDAR scan as
source and the rotating LiDAR scan as reference. Use `--index` to reproduce a
specific zero-based benchmark seed. The default is 0. Use one instance per worker.

```python
from cera_reg.registration import Registration

model = Registration("kinect_lidar")
T = model.register("lidar.ply", "kinect.ply", index=0)
```

## Evaluate

The evaluator saves one pose and its metrics after each pair. Rerun the same command
to resume after interruption. A different dataset, profile or weight manifest needs
a fresh output directory. Use `--root` to override a dataset directory.
Remove `--indices` or `--limit` to evaluate an entire split.

```bash
python scripts/evaluate.py --profile Cross3DReg --indices 167 3216 3323 --output output/outdoor
python scripts/evaluate.py --profile kinect_lidar --limit 1 --output output/lidar
python scripts/evaluate.py --profile kinect_sfm --limit 1 --output output/sfm
python scripts/evaluate.py --profile 3DMatch --indices 120 --output output/match
python scripts/evaluate.py --profile 3DLoMatch --indices 120 --output output/lomatch
```

The default [registration configuration](configs/registration.json) retains the complete
indoor pipeline. The highest observed Kinect–LiDAR recall came from disabling local
descriptor alternatives. Run this preset separately to compare the two settings.

```bash
python scripts/evaluate.py --profile kinect_lidar --config configs/lidar_best_rr.json \
  --output output/lidar_no_local
```

The summary covers the selected indices only. Use `--summarize-only` to summarize
existing receipts. The evaluation script computes pose metrics. It does not rerun
the separate correspondence-budget or IR/FMR experiments.

## Reference results

These are historical local benchmark runs, with the current package checked
on a small set of matching inputs. Errors are means over successful registrations.
3DMatch uses scene-level averaging.

| Benchmark | Configuration | Evaluated | RR (%) | RRE (°) | RTE (cm) |
|---|---|---:|---:|---:|---:|
| Cross3DReg | Full | 4,145 | 87.84 | 0.74 | 16.22 |
| 3DCSR Kinect–LiDAR | Full | 165 | 69.70 | 2.59 | 12.81 |
| 3DCSR Kinect–LiDAR | No local alternatives | 165 | 70.30 | 2.58 | 12.88 |
| 3DCSR Kinect–SfM | Full, fixed subset | 32 | 93.75 | 1.87 | 6.62 |
| 3DCSR Kinect–SfM | Full, all pairs | 37 | 86.49 | 1.97 | 7.34 |
| 3DMatch | Full | 1,279 | 94.72 | 1.83 | 6.64 |

The LiDAR variant gained three cases and lost two. The difference is small and
was identified during test-set analysis. See [protocols and limitations](results/README.md)
before interpreting the numbers. 3DLoMatch currently has a full-pipeline smoke check only.

## Training supported by this release

**Indoor scorers.** The prepared 3DMatch evidence contains 80 observations,
48 of which also train the regional branch. The encoder remains frozen.

```bash
python scripts/train_scorers.py --manifest data/scorer_training/manifest.json --dry-run
python scripts/train_scorers.py --manifest data/scorer_training/manifest.json --output output/scorers
```

**Outdoor secondary fine head.** Use the original Cross3DReg training metadata
and [203-step schedule](configs/alternate_head.json). The first command validates
the schedule, the second performs one update, and the last resumes to completion.
Keep the same output directory to resume.

```bash
python scripts/train_outdoor_head.py --output output/fine --dry-run
python scripts/train_outdoor_head.py --output output/fine --steps 1
python scripts/train_outdoor_head.py --output output/fine
```

Training writes separate experimental files. See [weights/WEIGHTS.md](weights/WEIGHTS.md)
for testing new heads in a separate working copy. The release does not recreate
encoder pretraining or the full outdoor model-selection search.

## Code map

| Path | Purpose |
|---|---|
| `cera_reg/registration.py` | Public two-domain API |
| `cera_reg/indoor/` | Shared evidence lookup, bidirectional matching and geometry |
| `cera_reg/outdoor/` | Metric attention, candidate generation, selection and verification |
| `cera_reg/backbone/` | Indoor encoder and components shared by both domains |
| `geotransformer/` | Vendored operators and CPU extensions |
| `configs/` | Benchmark profiles, architecture and fine-head schedule |

CERA-Reg builds on [GeoTransformer](https://github.com/qinzheng93/GeoTransformer).
Retain the upstream [license](LICENSE) and source notices. Dataset licenses and
access conditions remain with the respective providers.
