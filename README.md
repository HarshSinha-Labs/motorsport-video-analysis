# Motorsport computer-vision motion analysis

[Open the interactive dashboard](https://harshsinha-labs.github.io/motorsport-video-analysis/dashboard/) · [View operational readiness](OPERATIONAL_READINESS.md)

**Portfolio scope:** This is a reproducible offline research/demo project. Its operational deployment gate remains **NO-GO**; the project-specific reasons and evidence limits are documented below and in `OPERATIONAL_READINESS.md`.

This project uses OpenCV to track frame features, estimate dominant camera motion, and measure local residual flow in pixel units. It includes a real, openly licensed 2011 Australian GP clip and a synthetic known-motion validation. The included clip is **trackside**, not onboard; provide onboard footage with `--video` for an onboard scene study.

## Run

From this folder:

```powershell
python -m pip install -r requirements.txt
python track_video.py --sample --validate
```

For your own video and a fixed image region of interest (ROI):

```powershell
python track_video.py --video path\to\clip.mp4 --start-sec 10 --roi 100,120,300,180
```

The ROI is `x,y,width,height` in pixels and stays at the same image coordinates. Use `--max-frames 500` to limit a run. `python track_video.py --demo` analyzes a generated camera-pan clip.

## Method

Shi-Tomasi corners are tracked with pyramidal Lucas-Kanade optical flow. RANSAC fits a partial affine transform to estimate the dominant frame-to-frame camera movement. Weak or implausible transforms are discarded. The report distinguishes global flow, residual flow, and optional ROI flow. A synthetic sequence with known camera pan and foreground motion checks pixel-flow recovery.

## Included sample and outputs

The source video is [2011 Australian GP - Video.ogv](https://commons.wikimedia.org/wiki/File:2011_Australian_GP_-_Video.ogv), by Takashi (Takot), licensed under CC BY 2.0. Attribution and license details are in [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md).

The default run processes 329 frame pairs. Its average estimated global camera flow is −7.28 horizontal and −0.73 vertical pixels/frame; these values describe a panning trackside camera, not the car. In the synthetic known-motion check, horizontal and vertical camera-translation MAE are 0.067 and 0.044 px/frame, and the moving-ROI flow MAE is 0.604 px/frame.

The run's camera-motion quality monitor accepted 97.6% of the 329 frame pairs. Its physical-vehicle-motion gate remains **NO-GO** until the supplied footage has calibrated geometry and synchronized vehicle reference data.

The run writes motion CSV, summary JSON, plots, annotated MP4, a synthetic validation JSON, and `outputs/analysis_report.md`. The validation includes camera-only synthetic sequences with translation, rotation, and zoom; it does not claim calibrated vehicle-motion accuracy.

Per-frame results include tracked feature count, RANSAC inlier ratio, and `camera_flow_valid`. Invalid or weak affine fits are reported as unavailable rather than emitted as a camera-motion estimate. These quality flags describe algorithmic tracking health only; they do not validate object identity or physical units.

## Real-image benchmark

`tum_rgbd_validation.py` evaluates feature flow against registered RGB-D depth and motion-capture camera poses from TUM's `freiburg1_xyz` sequence. Download the approximately 448 MB archive from the [official TUM benchmark page](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) into `data/raw/rgbd_dataset_freiburg1_xyz.tgz`, then run `python tum_rgbd_validation.py`. It unpacks the archive safely and writes pose-referenced trajectory/depth comparisons to `outputs/tum_rgbd_validation.md` and `.json`. On the full run, median sparse LK endpoint error was 1.13 px and p90 was 2.68 px. TUM lists the data under CC BY 4.0. A tracked [result snapshot](reports/computer_vision_tum_rgbd.md) is included. This checks camera/feature flow on a handheld indoor sequence, not vehicle motion or motorsport dynamics.

## Interpretation limits

Pixels per frame are not physical speed or distance. The sample camera pans, and its perspective, parallax, motion blur, and lack of calibration prevent reliable vehicle measurements. Residual flow can come from a car, spectators, blur, or tracking errors; this pipeline does not classify the source. Physical motion estimates need calibrated camera intrinsics, known track geometry and scale, synchronized telemetry or another ground-truth reference, and independent validation. The analysis does not by itself identify braking or cornering events.
