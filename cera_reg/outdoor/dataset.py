import os

import numpy as np
import joblib
import open3d as o3d
from torch.utils.data import Dataset


from geotransformer.utils.pointcloud import random_sample_rotation


class Cross3DRegPairDataset(Dataset):
    """Cross3DReg pairs: hybrid semi-solid-state vs rotating mechanical LiDAR.

    Pairs come from the official metadata pkl (joblib pickled list of dicts).
    Per pair: pcd0 = array (hybrid semi-solid-state), pcd1 = rotating LiDAR,
    `transform` (4x4) maps array points into the lidar frame (verified by
    GT-alignment NN test). Evaluator convention: transform maps src -> ref,
    so src = array, ref = lidar.

    RR protocol of the benchmark paper: RRE < 2 deg and RTE < 0.5 m;
    IR threshold 1.0 m.

    Training mode (C1 domain-adaptive fine-tune): set compute_overlap=False
    (the model's get_node_correspondences recomputes overlaps from `transform`
    on GPU; data-level gt_overlap is eval-only bookkeeping) and optionally
    use_augmentation=True (random single-side rotation + noise, same recipe as
    ThreeDMatchPairDataset, applied AFTER scale_factor so noise lives in the
    rescaled frame).
    """

    def __init__(
        self,
        root_path,
        split="test",
        voxel_size=0.025,
        point_limit=None,
        scale_factor=1.0,
        compute_overlap=True,
        use_augmentation=False,
        augmentation_noise=0.005,
        augmentation_rotation=1.0,
    ):
        super(Cross3DRegPairDataset, self).__init__()
        self.root_path = root_path
        self.voxel_size = voxel_size
        self.point_limit = point_limit
        self.scale_factor = scale_factor
        self.compute_overlap = compute_overlap
        self.use_augmentation = use_augmentation
        self.augmentation_noise = augmentation_noise
        self.augmentation_rotation = augmentation_rotation
        meta_path = os.path.join(root_path, "metadata", f"{split}.pkl")
        with open(meta_path, "rb") as f:
            self.pairs = joblib.load(f)
        if len(self.pairs) == 0:
            raise ValueError(f"No pairs found in {meta_path}")

    def __len__(self):
        return len(self.pairs)

    def _load_point_cloud(self, rel_path):
        path = os.path.join(self.root_path, rel_path.replace("\\", "/"))
        pcd = o3d.io.read_point_cloud(path)
        points = np.asarray(pcd.points, dtype=np.float32)
        if self.voxel_size > 0:
            pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
            pcd = pcd.voxel_down_sample(self.voxel_size)
            points = np.asarray(pcd.points, dtype=np.float32)
        if self.point_limit is not None and points.shape[0] > self.point_limit:
            indices = np.random.permutation(points.shape[0])[: self.point_limit]
            points = points[indices]
        return points

    def _gt_overlap(self, src_points, ref_points, transform, threshold=0.5, sample_step=10):
        """Fraction of (subsampled) src points with a ref neighbor within
        `threshold` under the GT transform — a cheap overlap proxy."""
        aligned = (transform[:3, :3] @ src_points[::sample_step].T).T + transform[:3, 3]
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ref_points.astype(np.float64)))
        kdt = o3d.geometry.KDTreeFlann(pcd)
        hits = 0
        queries = aligned[::2]
        for p in queries:
            _, _, dd = kdt.search_knn_vector_3d(p, 1)
            if dd[0] < threshold * threshold:
                hits += 1
        return hits / max(len(queries), 1)

    def __getitem__(self, idx):
        pair = self.pairs[idx]
        src_points = self._load_point_cloud(pair["pcd0"])  # hybrid semi-solid-state LiDAR
        ref_points = self._load_point_cloud(pair["pcd1"])  # lidar
        transform = np.asarray(pair["transform"], dtype=np.float32)

        # Coordinate rescaling: map the outdoor scene (~100 m extent) into the
        # indoor-scale statistics the model was trained on (~5-10 m extent).
        # For p' = s*p, the GT becomes T' = [R, s*t] (rotation unchanged).
        # Metrics reported in ORIGINAL units: RRE unchanged, RTE/s, RMSE/s,
        # IR threshold x s.
        if self.scale_factor != 1.0:
            s = self.scale_factor
            src_points = src_points * s
            ref_points = ref_points * s
            transform = transform.copy()
            transform[:3, 3] = transform[:3, 3] * s

        if self.compute_overlap:
            # Overlap on ORIGINAL-metric clouds: undo scale for the threshold
            # semantics (threshold=0.5 m original units). Computed after the
            # rescale block above, so rescale is undone locally.
            if self.scale_factor != 1.0:
                s_inv = 1.0 / self.scale_factor
                src_orig = src_points * s_inv
                ref_orig = ref_points * s_inv
                tf_orig = transform.copy()
                tf_orig[:3, 3] = tf_orig[:3, 3] * s_inv
            else:
                src_orig, ref_orig, tf_orig = src_points, ref_points, transform
            overlap = self._gt_overlap(src_orig, ref_orig, tf_orig)
        else:
            # Train mode: model recomputes overlaps from `transform` on GPU
            # (get_node_correspondences); the data-level field is unused.
            overlap = 0.0

        # Augmentation (train mode): random single-side rotation + noise, same
        # recipe as ThreeDMatchPairDataset. Convention here: ref = T(src), so
        # rotating ref by Ra gives T' = Ra @ T; rotating src by Ra gives
        # T' = T @ Ra^T. Applied after rescale (noise in rescaled units).
        if self.use_augmentation:
            aug_rotation = random_sample_rotation(self.augmentation_rotation).astype(np.float32)
            if np.random.rand() > 0.5:
                # rotate ref: ref' = Ra ref => T' = [Ra R, Ra t]
                ref_points = np.matmul(ref_points, aug_rotation.T)
                rotation = np.matmul(aug_rotation, transform[:3, :3])
                translation = np.matmul(aug_rotation, transform[:3, 3])
            else:
                # rotate src: src' = Ra src => T' = [R Ra^T, t]
                src_points = np.matmul(src_points, aug_rotation.T)
                rotation = np.matmul(transform[:3, :3], aug_rotation.T)
                translation = transform[:3, 3]
            transform = np.concatenate([rotation, translation[:, None]], axis=1)
            transform = np.concatenate([transform, [[0.0, 0.0, 0.0, 1.0]]], axis=0)
            ref_points = (
                ref_points + (np.random.rand(ref_points.shape[0], 3) - 0.5) * self.augmentation_noise
            )
            src_points = (
                src_points + (np.random.rand(src_points.shape[0], 3) - 0.5) * self.augmentation_noise
            )
            # keep dtypes float32 for the C++ grid/radius extensions
            ref_points = np.ascontiguousarray(ref_points, dtype=np.float32)
            src_points = np.ascontiguousarray(src_points, dtype=np.float32)
            transform = np.ascontiguousarray(transform, dtype=np.float32)

        ref_feats = np.ones((ref_points.shape[0], 1), dtype=np.float32)
        src_feats = np.ones((src_points.shape[0], 1), dtype=np.float32)

        return {
            "ref_points": ref_points,
            "src_points": src_points,
            "ref_feats": ref_feats,
            "src_feats": src_feats,
            "transform": transform,
            "scene": f"seq{pair['seq_id']}/array{pair['frame0']}_lidar{pair['frame1']}",
            "gt_overlap": np.float32(overlap),
        }
