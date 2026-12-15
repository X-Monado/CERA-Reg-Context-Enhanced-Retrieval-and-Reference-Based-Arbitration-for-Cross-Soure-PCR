# Dataset layout

Obtain datasets from their providers. The inference archive contains no raw benchmark point clouds.
Only load metadata and serialized fragments from trusted sources. The optional scorer-training archive supplies the 80 prepared observations.

| Benchmark | Provider | Root override |
|---|---|---|
| Cross3DReg | [Authors' data and metadata instructions](https://github.com/bestmyselfllll/Cross3DReg) | `CERA_CROSS3DREG_ROOT` |
| 3DCSR | [Cross-source benchmark](https://multimediauts.org/3D_data_for_registration/) | `CERA_3DCSR_ROOT` |
| 3DMatch and 3DLoMatch | [3DMatch](https://3dmatch.cs.princeton.edu/) and [prepared fragments and metadata](https://github.com/qinzheng93/GeoTransformer#3dmatch) | `CERA_3DMATCH_ROOT` |

```text
data/
  Cross3DReg/
    metadata/{train.pkl,test.pkl}
    sequences/...                         # preserve paths in the metadata
  3DCSR/
    kinect_lidar/scene1/pair1/{kinect.ply,lidar.ply,T_gt.txt}
    kinect_sfm/{easy,hard}/<case>/{kinect.ply,sfm.ply,T_gt.txt}
  3DMatch/
    metadata/{3DMatch.pkl,3DLoMatch.pkl}
    metadata/benchmarks/{3DMatch,3DLoMatch}/<scene>/{gt.log,gt.info}
    data/test/<scene>/cloud_bin_0.pth
  scorer_training/
    manifest.json
    000.npz ... 079.npz
```

Cross3DReg uses the joblib pair list with pcd0 as source, pcd1 as reference
and transform mapping source to reference. Keep the test order (4,145 pairs).
The matched fine-head training schedule assumes the original 7,772-pair train split.
The input voxel is 0.025 m before the 0.05 coordinate scaling used by the model.

3DCSR uses Kinect as reference. Keep all 165 LiDAR and 37 SfM pairs in the original
lexicographic order. The 32-pair SfM metric excludes easy/duck, easy/duckpart,
hard/lab4, hard/lab6 and hard/labcorner **after** assigning full-set indices.
Do not delete these scenes before inference.

3DMatch and 3DLoMatch share fragments. The pickle lists contain 1,623 and 1,781
pairs respectively. Here pcd1 is source and pcd0 is reference. The evaluator
scores non-adjacent pairs present in the official logs. For custom files and partial
datasets use scripts/infer_pair.py with explicit paths and the desired index.
