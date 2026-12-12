"""Track image features, estimate global camera motion, and report pixel-space flow."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
DATA = ROOT / "data"
OUT.mkdir(parents=True, exist_ok=True)
SAMPLE = DATA / "2011_Australian_GP_-_Video.ogv"


def track_pair(previous_gray, current_gray, previous_points=None):
    if previous_points is None or len(previous_points) < 12:
        previous_points = cv2.goodFeaturesToTrack(previous_gray, maxCorners=500,
                                                  qualityLevel=0.01, minDistance=8, blockSize=7)
    if previous_points is None or len(previous_points) < 4:
        return None, None, None, None
    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray, current_gray, previous_points, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    if next_points is None or status is None:
        return None, None, None, None
    keep = status.ravel() == 1
    p0, p1 = previous_points[keep].reshape(-1, 2), next_points[keep].reshape(-1, 2)
    if len(p0) < 4:
        return p0, p1, None, None
    affine, inlier_mask = cv2.estimateAffinePartial2D(
        p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.5,
        maxIters=2000, confidence=0.99, refineIters=10)
    if affine is None:
        displacement = np.median(p1 - p0, axis=0)
        affine = np.array([[1.0, 0.0, displacement[0]], [0.0, 1.0, displacement[1]]])
        inliers = np.ones(len(p0), dtype=bool)
    else:
        inliers = inlier_mask.ravel().astype(bool) if inlier_mask is not None else np.zeros(len(p0), dtype=bool)
    theta = np.degrees(np.arctan2(affine[1, 0], affine[0, 0]))
    scale = np.hypot(affine[0, 0], affine[1, 0])
    shift = np.hypot(affine[0, 2], affine[1, 2])
    min_inliers = max(8, int(0.20 * len(p0)))
    # Reject degenerate fits before a bad correspondence masquerades as a camera jump.
    if (inliers.sum() < min_inliers or not np.isfinite(affine).all()
            or shift > 0.20 * np.hypot(previous_gray.shape[1], previous_gray.shape[0])
            or not 0.75 <= scale <= 1.33 or abs(theta) > 15):
        return p0, p1, None, inliers
    return p0, p1, affine, inliers


def flow_summary(p0, p1, affine, inliers):
    if p0 is None or p1 is None or len(p0) == 0:
        return {"features": 0, "inliers": 0, "camera_dx_px": np.nan, "camera_dy_px": np.nan,
                "camera_rotation_deg": np.nan, "camera_scale": np.nan,
                "inlier_ratio": 0.0, "camera_flow_valid": False,
                "raw_median_flow_px": np.nan, "residual_p90_px": np.nan}
    raw = p1 - p0
    if affine is None:
        return {"features": int(len(p0)), "inliers": int(inliers.sum()) if inliers is not None else 0,
                "camera_dx_px": np.nan, "camera_dy_px": np.nan,
                "camera_rotation_deg": np.nan, "camera_scale": np.nan,
                "inlier_ratio": float(inliers.sum() / len(p0)) if inliers is not None and len(p0) else 0.0,
                "camera_flow_valid": False,
                "raw_median_flow_px": float(np.median(np.linalg.norm(raw, axis=1))),
                "residual_p90_px": np.nan}
    mapped = cv2.transform(p0.reshape(-1, 1, 2), affine).reshape(-1, 2)
    residual = np.linalg.norm(p1 - mapped, axis=1)
    dx, dy = float(affine[0, 2]), float(affine[1, 2])
    return {"features": int(len(p0)), "inliers": int(inliers.sum()),
            "camera_dx_px": dx, "camera_dy_px": dy,
            "camera_rotation_deg": float(np.degrees(np.arctan2(affine[1, 0], affine[0, 0]))),
            "camera_scale": float(np.hypot(affine[0, 0], affine[1, 0])),
            "inlier_ratio": float(inliers.sum() / len(p0)), "camera_flow_valid": True,
            "raw_median_flow_px": float(np.median(np.linalg.norm(raw, axis=1))),
            "residual_p90_px": float(np.quantile(residual, 0.90))}


def annotate(frame, p0, p1, affine, inliers, summary):
    shown = frame.copy()
    if p0 is not None and p1 is not None and affine is not None:
        stride = max(1, len(p0) // 180)
        for i in range(0, len(p0), stride):
            a = tuple(np.round(p0[i]).astype(int)); b = tuple(np.round(p1[i]).astype(int))
            color = (0, 210, 0) if inliers[i] else (0, 80, 255)
            cv2.arrowedLine(shown, a, b, color, 1, tipLength=0.25)
    dx, dy = summary["camera_dx_px"], summary["camera_dy_px"]
    if np.isfinite(dx) and np.isfinite(dy):
        cv2.arrowedLine(shown, (30, 35), (30 + int(dx * 6), 35 + int(dy * 6)), (0, 255, 255), 3, tipLength=.25)
        text = f"global camera flow: {dx:+.2f}, {dy:+.2f} px/frame | tracks: {summary['features']}"
    else:
        text = "global motion unavailable"
    cv2.rectangle(shown, (8, 8), (min(shown.shape[1] - 1, 470), 52), (0, 0, 0), -1)
    cv2.putText(shown, text, (15, 34), cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1, cv2.LINE_AA)
    return shown


def analyze_video(path: Path, label: str, max_frames: int | None = None, start_sec: float = 0.0,
                  roi: tuple[int, int, int, int] | None = None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if start_sec:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Video has no readable frame at the selected start time.")
    h, w = frame.shape[:2]
    previous_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    previous_points = cv2.goodFeaturesToTrack(previous_gray, 500, .01, 8, blockSize=7)
    out_video = OUT / f"{label}_tracked.mp4"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rows = []
    frame_number = 1
    writer.write(frame)
    while max_frames is None or frame_number < max_frames:
        ok, current = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        p0, p1, affine, inliers = track_pair(previous_gray, gray, previous_points)
        summary = flow_summary(p0, p1, affine, inliers)
        if roi is not None and p0 is not None and p1 is not None and len(p0):
            rx, ry, rw, rh = roi
            in_roi = ((p0[:, 0] >= rx) & (p0[:, 0] < rx + rw) &
                      (p0[:, 1] >= ry) & (p0[:, 1] < ry + rh))
            local0, local1 = p0[in_roi], p1[in_roi]
            local_flow = local1 - local0
            summary["roi_features"] = int(len(local0))
            summary["roi_median_dx_px"] = float(np.median(local_flow[:, 0])) if len(local_flow) else np.nan
            summary["roi_median_dy_px"] = float(np.median(local_flow[:, 1])) if len(local_flow) else np.nan
            if affine is not None and len(local0):
                local_map = cv2.transform(local0.reshape(-1, 1, 2), affine).reshape(-1, 2)
                summary["roi_median_residual_px"] = float(np.median(np.linalg.norm(local1 - local_map, axis=1)))
            else:
                summary["roi_median_residual_px"] = np.nan
        else:
            summary.update({"roi_features": 0, "roi_median_dx_px": np.nan,
                            "roi_median_dy_px": np.nan, "roi_median_residual_px": np.nan})
        summary.update({"frame": frame_number, "time_s": start_sec + frame_number / fps})
        rows.append(summary)
        writer.write(annotate(current, p0, p1, affine, inliers, summary))
        if p1 is None or len(p1) < 12:
            previous_points = cv2.goodFeaturesToTrack(gray, 500, .01, 8, blockSize=7)
        else:
            previous_points = p1.reshape(-1, 1, 2)
        previous_gray = gray
        frame_number += 1
    cap.release(); writer.release()
    if not rows:
        raise SystemExit("No frame pairs were available for optical-flow analysis.")
    import pandas as pd
    result = pd.DataFrame(rows)
    csv_path = OUT / f"{label}_motion.csv"
    result.to_csv(csv_path, index=False)
    valid = result.dropna(subset=["camera_dx_px", "camera_dy_px"])
    valid_fraction = float(result.camera_flow_valid.mean())
    summary = {"source_video": str(path), "frames_analyzed": int(len(result)), "fps": float(fps),
               "width": int(w), "height": int(h), "mean_camera_dx_px_per_frame": float(valid.camera_dx_px.mean()),
               "mean_camera_dy_px_per_frame": float(valid.camera_dy_px.mean()),
               "median_raw_feature_flow_px_per_frame": float(valid.raw_median_flow_px.median()),
               "median_residual_p90_px": float(valid.residual_p90_px.median()),
               "global_motion_valid_fraction": valid_fraction,
               "camera_motion_monitor_status": "TRACKING_OK" if valid_fraction >= .95 else "DEGRADED",
               "physical_vehicle_motion_status": "NO_GO",
               "physical_motion_gate_reason": "No onboard camera calibration, scale/geometry, synchronized vehicle reference, or physical-unit validation is configured.",
               "roi": list(roi) if roi else None,
               "roi_median_dx_px_per_frame": float(result.roi_median_dx_px.median()) if roi and result.roi_median_dx_px.notna().any() else None,
               "roi_median_dy_px_per_frame": float(result.roi_median_dy_px.median()) if roi and result.roi_median_dy_px.notna().any() else None,
               "interpretation": "uncalibrated image-plane motion; not physical speed, distance, braking, or sideslip"}
    (OUT / f"{label}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(4 if roi is not None else 3, 1,
                           figsize=(10, 10 if roi is not None else 8), sharex=True)
    ax[0].plot(result.time_s, result.camera_dx_px, label="global horizontal camera flow")
    ax[0].plot(result.time_s, result.camera_dy_px, label="global vertical camera flow")
    ax[0].set_ylabel("Pixels/frame"); ax[0].legend()
    ax[1].plot(result.time_s, result.residual_p90_px, color="#e10600")
    ax[1].set_ylabel("90th percentile residual flow (px)")
    ax[2].plot(result.time_s, result.features, label="tracked")
    ax[2].plot(result.time_s, result.inliers, label="global-motion inliers")
    ax[2].set_ylabel("Feature count"); ax[2].set_xlabel("Time (s)"); ax[2].legend()
    if roi is not None:
        ax[3].plot(result.time_s, result.roi_median_residual_px, color="#663399")
        ax[3].set_ylabel("ROI residual flow (px)"); ax[3].set_xlabel("Time (s)")
    fig.suptitle(f"Feature flow in {path.name} — pixel-space only")
    fig.tight_layout(); fig.savefig(OUT / f"{label}_motion.png", dpi=170); plt.close(fig)
    validation_path = OUT / "synthetic_validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8")) if validation_path.exists() else None
    report = f"""# Motorsport video motion analysis

## Sample analysis

The included source clip is the 11.08-second **2011 Australian Grand Prix trackside video** by Takashi (Takot), used under CC BY 2.0. It is 640×360 at {fps:.2f} fps. The analysis processed {len(result)} frame pairs. The robust global affine estimate averaged {summary['mean_camera_dx_px_per_frame']:.2f} horizontal and {summary['mean_camera_dy_px_per_frame']:.2f} vertical pixels per frame; median raw feature flow was {summary['median_raw_feature_flow_px_per_frame']:.2f} pixels per frame.

This is a panning trackside camera. The dominant motion therefore describes camera movement in the image. It is not an onboard view and these pixel values cannot be called car speed, braking, cornering acceleration, or sideslip.

The per-frame camera-motion quality gate passed on {valid_fraction:.1%} of pairs ({summary['camera_motion_monitor_status']}). Physical vehicle-motion status remains **NO-GO** because this clip has no synchronized telemetry or scene scale.

## Method and synthetic validation

Shi-Tomasi corners are tracked with pyramidal Lucas-Kanade optical flow. RANSAC fits a partial affine transform to estimate dominant frame-to-frame camera motion. Implausible or weak fits are discarded. Residual flow measures deviations from that dominant transform; it can include moving cars, spectators, blur, parallax, and tracking errors.
""" + (f"\nThe controlled synthetic sequence uses a known 2.40×0.45 px/frame camera pan and a moving foreground vehicle ROI. Camera-translation MAE was {validation['estimated_camera_dx_mae_px_per_frame']:.3f} px/frame horizontally and {validation['estimated_camera_dy_mae_px_per_frame']:.3f} px/frame vertically; local vehicle-ROI flow MAE was {validation['vehicle_roi_flow_mae_px_per_frame']:.3f} px/frame. Additional synthetic stress cases add camera rotation and zoom, with affine-fit errors recorded in `synthetic_validation.json`. These checks validate generated imagery only, not the real clip.\n" if validation else "\nRun with `--validate` to create the controlled known-motion validation and affine stress cases.\n") + f"""
## Use with onboard footage

Run `python track_video.py --video path\\to\\your_clip.mp4 --start-sec 10 --roi 100,120,300,180`. The optional fixed ROI reports local pixel flow within a chosen image region. Use an actual onboard clip and select a region of interest covering the part of the scene you want to inspect. The included demonstration source is trackside footage.

## Limits and next calibration step

The source video has camera panning, perspective, parallax, compression and no synchronized vehicle telemetry or known scale. Affine compensation approximates dominant image motion only; it does not identify which residuals belong to the car. To infer physical motion, provide camera intrinsics and distortion calibration, a road-plane homography or known scene geometry and scale, synchronized speed/IMU reference data, and independent validation. Without those, outputs must remain in pixels/frame.

## Attribution

Source video: [2011 Australian GP - Video.ogv](https://commons.wikimedia.org/wiki/File:2011_Australian_GP_-_Video.ogv), Takashi (Takot), 9 June 2011, licensed [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The bundled source file is unchanged. This project creates derived annotations and pixel-flow measurements. See `data/ATTRIBUTION.md`.
"""
    benchmark_path = OUT / "tum_rgbd_validation.json"
    if benchmark_path.exists():
        benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
        report += f"""

## Independent real-image benchmark

On TUM RGB-D `freiburg1_xyz`, the sparse LK endpoint error against depth-projected camera-pose motion was {benchmark['sparse_lk_endpoint_error_median_px']:.2f}px median and {benchmark['sparse_lk_endpoint_error_p90_px']:.2f}px p90 over {benchmark['feature_correspondences']:,} correspondences. This is a calibrated indoor handheld-camera benchmark, not motorsport footage or vehicle-motion validation. See `tum_rgbd_validation.md` for protocol and limitations.
"""
    (OUT / "analysis_report.md").write_text(report, encoding="utf-8")
    print(f"Processed {len(result)} frame pairs from {path.name}.")
    print(f"Median raw feature flow: {summary['median_raw_feature_flow_px_per_frame']:.2f} px/frame; global flow is camera motion estimate.")
    print(f"CSV, plot, summary, and annotated video saved under {OUT}")
    return summary


def affine_camera_stress(seed: int = 21, frames: int = 60):
    """Check camera-motion tracking with translation, rotation, and zoom."""
    rng = np.random.default_rng(seed)
    w, h = 640, 360
    background = rng.integers(0, 256, (h, w), dtype=np.uint8)
    background = cv2.GaussianBlur(background, (3, 3), .6)
    for _ in range(220):
        x, y = rng.integers(0, w), rng.integers(0, h)
        cv2.circle(background, (int(x), int(y)), int(rng.integers(1, 4)), int(rng.integers(25, 256)), -1)
    cases = {"translation": (0.0, 0.0), "translation_plus_rotation": (0.06, 0.0),
             "translation_rotation_zoom": (0.06, 0.00035)}
    results = {}
    for name, (rotation_deg_per_frame, zoom_per_frame) in cases.items():
        previous = None
        points = None
        translation_errors, linear_errors = [], []
        failures = 0
        matrices = []
        for k in range(frames):
            angle = np.deg2rad(rotation_deg_per_frame * k)
            scale = 1.0 + zoom_per_frame * k
            a = scale * np.array([[np.cos(angle), -np.sin(angle)],
                                  [np.sin(angle), np.cos(angle)]])
            b = np.array([1.7 * k, 0.35 * k])
            full = np.eye(3)
            full[:2, :2] = a
            full[:2, 2] = b
            matrices.append(full)
            gray = cv2.warpAffine(background, full[:2].astype(np.float32), (w, h),
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            gray = np.clip(gray.astype(float) + rng.normal(0, 1.5, gray.shape), 0, 255).astype(np.uint8)
            if previous is None:
                previous = gray
                points = cv2.goodFeaturesToTrack(previous, 500, .01, 8, blockSize=7)
                continue
            p0, p1, estimate, inliers = track_pair(previous, gray, points)
            if estimate is None:
                failures += 1
            else:
                expected = matrices[k] @ np.linalg.inv(matrices[k - 1])
                translation_errors.append(np.abs(estimate[:, 2] - expected[:2, 2]))
                linear_errors.append(np.abs(estimate[:, :2] - expected[:2, :2]))
            points = p1.reshape(-1, 1, 2) if p1 is not None and len(p1) >= 12 else cv2.goodFeaturesToTrack(gray, 500, .01, 8, blockSize=7)
            previous = gray
        results[name] = {
            "frames": frames - 1, "rotation_deg_per_frame": rotation_deg_per_frame,
            "zoom_fraction_per_frame": zoom_per_frame, "fit_failures": failures,
            "translation_mae_px_per_frame": float(np.mean(translation_errors)) if translation_errors else None,
            "linear_component_mae": float(np.mean(linear_errors)) if linear_errors else None,
        }
    return results


def synthetic_validation(seed: int = 8, frames: int = 80):
    """Check global camera-pan and ROI motion recovery against a known synthetic scene."""
    rng = np.random.default_rng(seed)
    w, h = 640, 360
    background = rng.integers(0, 256, (h, w), dtype=np.uint8)
    background = cv2.GaussianBlur(background, (3, 3), .5)
    for _ in range(180):
        x, y = rng.integers(0, w), rng.integers(0, h)
        cv2.circle(background, (int(x), int(y)), int(rng.integers(1, 4)), int(rng.integers(30, 255)), -1)
    cam_dx, cam_dy, car_dx = 2.4, 0.45, 1.6
    prev_gray = None; points = None; car_points = None; records = []; car_errors = []
    demo_path = OUT / "synthetic_camera_pan.mp4"
    writer = cv2.VideoWriter(str(demo_path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
    for k in range(frames):
        affine = np.array([[1, 0, cam_dx * k], [0, 1, cam_dy * k]], dtype=np.float32)
        frame_gray = cv2.warpAffine(background, affine, (w, h), borderMode=cv2.BORDER_REFLECT)
        x = int(220 + (cam_dx + car_dx) * k)
        y = int(250 + cam_dy * k)
        color = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(color, (x, y), (x + 88, y + 30), (230, 230, 230), -1)
        cv2.rectangle(color, (x + 13, y + 5), (x + 48, y + 17), (35, 55, 90), -1)
        cv2.circle(color, (x + 18, y + 31), 7, (5, 5, 5), -1); cv2.circle(color, (x + 68, y + 31), 7, (5, 5, 5), -1)
        if k == 0:
            writer.write(color); prev_gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            points = cv2.goodFeaturesToTrack(prev_gray, 500, .01, 8)
            car_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.rectangle(car_mask, (x, y - 3), (x + 88, y + 40), 255, -1)
            car_points = cv2.goodFeaturesToTrack(prev_gray, 100, .005, 2, mask=car_mask)
            continue
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        p0, p1, mat, inliers = track_pair(prev_gray, gray, points)
        if mat is not None:
            rec = flow_summary(p0, p1, mat, inliers)
            records.append(rec)
            writer.write(annotate(color, p0, p1, mat, inliers, rec))
        if car_points is not None and len(car_points) >= 4:
            car_next, car_status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, gray, car_points, None, winSize=(15, 15), maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
            if car_next is not None and car_status is not None:
                car_good = car_status.ravel() == 1
                if car_good.any():
                    delta = car_next[car_good].reshape(-1, 2) - car_points[car_good].reshape(-1, 2)
                    car_errors.append(np.median(delta, axis=0) - np.array([cam_dx + car_dx, cam_dy]))
                    car_points = car_next[car_good].reshape(-1, 1, 2)
        prev_gray = gray
        points = p1.reshape(-1, 1, 2) if p1 is not None and len(p1) >= 12 else cv2.goodFeaturesToTrack(gray, 500, .01, 8)
    writer.release()
    dx = np.array([r["camera_dx_px"] for r in records]); dy = np.array([r["camera_dy_px"] for r in records])
    metrics = {"frames": len(records), "known_camera_dx_px_per_frame": cam_dx,
               "known_camera_dy_px_per_frame": cam_dy,
               "estimated_camera_dx_mae_px_per_frame": float(np.mean(np.abs(dx - cam_dx))),
               "estimated_camera_dy_mae_px_per_frame": float(np.mean(np.abs(dy - cam_dy))),
               "known_relative_vehicle_motion_px_per_frame": car_dx,
               "known_vehicle_image_dx_px_per_frame": cam_dx + car_dx,
               "vehicle_roi_flow_mae_px_per_frame": float(np.mean(np.abs(np.asarray(car_errors)), axis=0).mean()) if car_errors else None,
               "interpretation": "validates global camera-motion estimator on synthetic imagery only",
               "affine_camera_stress": affine_camera_stress()}
    (OUT / "synthetic_validation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Synthetic camera-pan validation: dx MAE {metrics['estimated_camera_dx_mae_px_per_frame']:.3f} px/frame; dy MAE {metrics['estimated_camera_dy_mae_px_per_frame']:.3f} px/frame.")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, help="Input video path")
    source.add_argument("--sample", action="store_true", help="Use the included CC BY 2.0 2011 Australian GP clip (default)")
    source.add_argument("--demo", action="store_true", help="Generate and analyze a synthetic camera-pan demo")
    parser.add_argument("--validate", action="store_true", help="Run synthetic known-motion validation")
    parser.add_argument("--max-frames", type=int, help="Optional frame-pair limit")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start input video at this time")
    parser.add_argument("--roi", help="Optional fixed image ROI x,y,width,height for local apparent flow")
    args = parser.parse_args()
    if args.validate:
        synthetic_validation()
    if args.demo:
        synthetic_validation()
        path = OUT / "synthetic_camera_pan.mp4"
        analyze_video(path, "synthetic_demo", args.max_frames, 0)
        return
    if args.video:
        path = args.video
        label = path.stem[:36].replace(" ", "_")
    else:
        path = SAMPLE
        label = "2011_australian_gp"
    if not path.exists():
        raise SystemExit(f"Video not found: {path}")
    roi = tuple(map(int, args.roi.split(","))) if args.roi else None
    if roi is not None and len(roi) != 4:
        raise SystemExit("--roi must be x,y,width,height")
    analyze_video(path, label, args.max_frames, args.start_sec, roi)


if __name__ == "__main__":
    main()
