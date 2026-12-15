# Evaluation protocol

[benchmarks.csv](benchmarks.csv) contains the aggregate results used in the project overview.
The default profile is in [registration.json](../configs/registration.json). The full
benchmark runs predate this source package. A release regression check compares
predicted transforms with those runs on selected pairs.

## Pose conventions

The 4 by 4 transform maps the source to the reference, in metres. Rotation error
(RRE) is the angle of the relative rotation computed from the clipped trace.
Translation error (RTE) is the Euclidean distance between translation vectors.
Evaluate before rounding. All tabulated translation errors are in centimetres.

- **Cross3DReg** uses RRE below 2° and RTE below 50 cm. The full run obtained
  3,641 successes out of 4,145 inputs. Mean errors across all pairs were
  6.66° and 76.46 cm. For successful pairs the means were 0.74° and 16.22 cm.
  Both heads and the verification stages run from the input scans. There are
  no archived pose substitutions.
- **3DCSR** uses RRE below 15° and RTE below 30 cm. Both indoor sensor profiles
  keep their original zero-based sample IDs. The fixed SfM subset excludes five
  cases only when aggregating results. See the [dataset guide](../data/DATASETS.md).
  The LiDAR plane update and the compact-object route were developed after
  inspecting benchmark cases. Treat these numbers as development results.
- **3DMatch and 3DLoMatch** use the benchmark information matrices and a strict
  error threshold of 0.04. The official logs determine eligibility. RR is the
  mean of the per-scene recalls. RRE and RTE average the per-scene means over
  scenes with a success. Dividing total successes by eligible pairs gives a
  different, pooled recall. The table uses full registration, independent of
  experiments that impose a fixed budget on forward correspondences.

## Reading an evaluation directory

Each numbered JSON file contains the pair index, the scene, the predicted
transform and separate evaluation metrics. Unscored pairs have null metrics.
The evaluator scores after prediction. It recomputes metrics on resume and
rejects invalid stored transforms. Keep raw files unchanged between runs.

In summary.json, `rre_deg` and `rte_cm` refer to successes. The additional
`all_pair_rre_deg` and `all_pair_rte_cm` are pooled over all eligible pairs.
The two fragment benchmarks have no pooled historical errors in the CSV.
The field `requested_complete` covers the requested indices. The field
`complete` covers the entire split. The SfM subset has a separate completeness
flag. Check these flags before reporting a result.

For timing, record the GPU, libraries, visible load and all thread settings.
Use the same pair IDs and an independent warm-up. Earlier timings may use
different verification stages. The outdoor benchmark supports `--panel100`
and `--stages` for a fixed 100-pair panel and instrumented timing.
