"""Benchmark sparse optical flow against TUM RGB-D depth + mocap pose GT."""
from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path

import cv2
import numpy as np

from track_video import track_pair

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
ARCHIVE = RAW / "rgbd_dataset_freiburg1_xyz.tgz"
EXTRACTED = RAW / "tum_rgbd"
URL = "https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz"
OUT = ROOT / "outputs"


def safe_extract(archive: Path, destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            target = (destination / member.name).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"Unsafe archive member path: {member.name}")
            if not (member.isdir() or member.isfile()):
                raise ValueError(f"Unsupported archive entry type: {member.name}")
        for member in tf.getmembers():
            target = (destination / member.name).resolve()
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                source = tf.extractfile(member)
                if source is None:
                    raise ValueError(f"Cannot read archive member: {member.name}")
                with source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)


def read_association(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            t, filename = line.split()[:2]
            rows.append((float(t), filename))
    return rows


def read_poses(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            vals = np.asarray([float(x) for x in line.split()[:8]])
            rows.append(vals)
    return np.asarray(rows)


def quat_matrix(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def interpolate_pose(poses, stamp):
    idx = int(np.searchsorted(poses[:, 0], stamp))
    if idx == 0 or idx == len(poses):
        nearest = min(max(idx, 0), len(poses) - 1)
        if abs(poses[nearest, 0] - stamp) > 0.02:
            return None
        a = b = poses[nearest]; fraction = 0.0
    else:
        a, b = poses[idx - 1], poses[idx]
        if min(stamp - a[0], b[0] - stamp) > 0.02:
            return None
        fraction = (stamp - a[0]) / (b[0] - a[0])
    p = a[1:4] * (1 - fraction) + b[1:4] * fraction
    qa, qb = a[4:8] / np.linalg.norm(a[4:8]), b[4:8] / np.linalg.norm(b[4:8])
    dot = float(np.dot(qa, qb))
    if dot < 0:
        qb, dot = -qb, -dot
    if dot > 0.9995:
        q = qa + fraction * (qb - qa); q /= np.linalg.norm(q)
    else:
        theta = np.arccos(np.clip(dot, -1, 1))
        q = (np.sin((1 - fraction) * theta) * qa + np.sin(fraction * theta) * qb) / np.sin(theta)
    return p, quat_matrix(q)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, help="Extracted rgbd_dataset_freiburg1_xyz directory")
    parser.add_argument("--stride", type=int, default=1, help="Evaluate every Nth RGB frame (default: all)")
    parser.add_argument("--max-pairs", type=int, default=0, help="Optional pair limit; 0 means all")
    args = parser.parse_args()
    dataset = args.dataset_dir or (EXTRACTED / "rgbd_dataset_freiburg1_xyz")
    if not dataset.exists():
        if not ARCHIVE.exists():
            raise FileNotFoundError(f"Download the TUM sequence to {ARCHIVE} or pass --dataset-dir")
        safe_extract(ARCHIVE, EXTRACTED)
    rgb = read_association(dataset / "rgb.txt")
    depth = read_association(dataset / "depth.txt")
    poses = read_poses(dataset / "groundtruth.txt")
    # Pair RGB with nearest registered depth and ground-truth camera poses.
    depth_t = np.asarray([r[0] for r in depth])
    fx, fy, cx, cy = 517.3, 516.5, 318.6, 255.3
    distortion = np.array([.2624, -.9531, -.0054, .0026, 1.1633], dtype=float)
    scale = 5000.0
    errors, affine_errors, expected_motion, tracked, pair_ids = [], [], [], [], []
    limit = len(rgb) - 1 if not args.max_pairs else min(len(rgb) - 1, args.max_pairs)
    chosen = list(range(0, limit, max(1, args.stride)))
    for i in chosen:
        t0, rgb0_path = rgb[i]; t1, rgb1_path = rgb[i + 1]
        d_idx = int(np.argmin(np.abs(depth_t - t0)))
        if abs(depth_t[d_idx] - t0) > 0.03:
            continue
        pose0, pose1 = interpolate_pose(poses, t0), interpolate_pose(poses, t1)
        if pose0 is None or pose1 is None:
            continue
        im0 = cv2.imread(str(dataset / rgb0_path), cv2.IMREAD_GRAYSCALE)
        im1 = cv2.imread(str(dataset / rgb1_path), cv2.IMREAD_GRAYSCALE)
        dep = cv2.imread(str(dataset / depth[d_idx][1]), cv2.IMREAD_UNCHANGED)
        if im0 is None or im1 is None or dep is None:
            continue
        p0, p1, affine, inliers = track_pair(im0, im1)
        if p0 is None or p1 is None or len(p0) < 8:
            continue
        uv = np.round(p0).astype(int)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < dep.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < dep.shape[0])
        z = np.zeros(len(p0), dtype=float)
        z[inside] = dep[uv[inside, 1], uv[inside, 0]].astype(float) / scale
        valid = inside & np.isfinite(z) & (z > .3) & (z < 5.0)
        if valid.sum() < 8:
            continue
        pts = p0[valid]
        normalized = cv2.undistortPoints(pts.astype(np.float32).reshape(-1, 1, 2),
                                         np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]), distortion).reshape(-1, 2)
        xyz0 = np.column_stack([normalized[:, 0] * z[valid],
                                normalized[:, 1] * z[valid], z[valid]])
        trans0, rot0 = pose0; trans1, rot1 = pose1
        xyz1 = (rot1.T @ (rot0 @ xyz0.T + (trans0 - trans1)[:, None])).T
        front = xyz1[:, 2] > .1
        pts, xyz1 = pts[front], xyz1[front]
        if len(pts) < 8:
            continue
        projected, _ = cv2.projectPoints(xyz1, np.zeros(3), np.zeros(3),
                                          np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]), distortion)
        projected = projected.reshape(-1, 2)
        lk = p1[valid][front]
        visible = ((projected[:, 0] >= 0) & (projected[:, 0] < im1.shape[1]) &
                   (projected[:, 1] >= 0) & (projected[:, 1] < im1.shape[0]))
        if visible.sum() < 8:
            continue
        endpoint = np.linalg.norm(lk[visible] - projected[visible], axis=1)
        errors.extend(endpoint.tolist())
        pair_ids.extend([i] * int(visible.sum()))
        expected_delta = projected[visible] - pts[visible]
        expected_motion.append(np.median(expected_delta, axis=0))
        tracked.append(int(visible.sum()))
        if affine is not None:
            mapped = cv2.transform(pts[visible].reshape(-1, 1, 2), affine).reshape(-1, 2)
            affine_errors.extend(np.linalg.norm(mapped - projected[visible], axis=1).tolist())

    if not errors:
        raise RuntimeError("No valid feature/pose/depth correspondences; verify dataset association and calibration.")
    metrics = {
        "dataset": "TUM RGB-D freiburg1_xyz",
        "source": "https://cvg.cit.tum.de/data/datasets/rgbd-dataset",
        "license": "CC BY 4.0",
        "evaluated_frame_pairs": int(len(expected_motion)), "feature_correspondences": int(len(errors)),
        "depth_valid_feature_median": float(np.median(tracked)),
        "sparse_lk_endpoint_error_median_px": float(np.median(errors)),
        "sparse_lk_endpoint_error_p90_px": float(np.quantile(errors, .90)),
        "global_affine_prediction_error_median_px": float(np.median(affine_errors)) if affine_errors else None,
        "global_affine_prediction_error_p90_px": float(np.quantile(affine_errors, .90)) if affine_errors else None,
        "median_gt_feature_flow_px_per_pair": np.median(np.asarray(expected_motion), axis=0).tolist(),
        "intrinsics_px": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
        "distortion_k1_k2_p1_p2_k3": distortion.tolist(),
        "depth_scale": scale,
        "limitations": ["indoor handheld RGB-D camera, not motorsport or vehicle footage", "benchmark evaluates sparse feature tracking and affine global translation", "depth registration, lens distortion, dynamic objects, and mocap alignment affect reference error", "does not validate braking, vehicle speed, or sideslip"],
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "tum_rgbd_validation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    import pandas as pd
    pd.DataFrame({"pair_start_frame": pair_ids, "sparse_lk_endpoint_error_px": errors}).to_csv(
        OUT / "tum_rgbd_feature_errors.csv", index=False)
    report = f"""# Real-image feature-flow validation: TUM RGB-D

On the TUM RGB-D `freiburg1_xyz` sequence, the pipeline evaluated {metrics['evaluated_frame_pairs']:,} consecutive image pairs and {metrics['feature_correspondences']:,} depth-supported sparse feature correspondences. The median LK endpoint error against depth-projected motion from the motion-capture camera poses was **{metrics['sparse_lk_endpoint_error_median_px']:.2f}px** (90th percentile {metrics['sparse_lk_endpoint_error_p90_px']:.2f}px). The robust global affine fit's point prediction error against depth-projected camera motion had median {metrics['global_affine_prediction_error_median_px']:.2f}px and p90 {metrics['global_affine_prediction_error_p90_px']:.2f}px.

This is a real-image, calibrated RGB-D camera-motion benchmark. TUM provides RGB/depth images and motion-capture camera trajectory, and licenses the benchmark data CC BY 4.0. Against the depth-projected pose reference, the fitted affine transformation has a median point prediction error of {metrics['global_affine_prediction_error_median_px']:.2f}px and 90th-percentile error of {metrics['global_affine_prediction_error_p90_px']:.2f}px. The camera is handheld indoors; this evaluates feature tracking and global image-motion estimation, not a racing car, braking, speed, or sideslip. Lens distortion, depth registration, dynamic objects, and trajectory alignment limit the reference precision.

Source: [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset).
"""
    (OUT / "tum_rgbd_validation.md").write_text(report, encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
