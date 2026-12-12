# Real-image feature-flow validation: TUM RGB-D

On the TUM RGB-D `freiburg1_xyz` sequence, the pipeline evaluated 794 consecutive image pairs and 317,474 depth-supported sparse feature correspondences. The median LK endpoint error against depth-projected motion from the motion-capture camera poses was **1.13px** (90th percentile 2.68px). The robust global affine fit's point prediction error against depth-projected camera motion had median 1.24px and p90 2.84px.

This is a real-image, calibrated RGB-D camera-motion benchmark. TUM provides RGB/depth images and motion-capture camera trajectory, and licenses the benchmark data CC BY 4.0. Against the depth-projected pose reference, the fitted affine transformation has a median point prediction error of 1.24px and 90th-percentile error of 2.84px. The camera is handheld indoors; this evaluates feature tracking and global image-motion estimation, not a racing car, braking, speed, or sideslip. Lens distortion, depth registration, dynamic objects, and trajectory alignment limit the reference precision.

Source: [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset).
