# Depth Estimation Research Notes

**Author:** Ebenezer Tarubinga, M.Sc. Artificial Intelligence, Korea University
**Lab:** Pattern Recognition & Machine Learning Lab (PRML), supervised by Prof. Seong-Whan Lee
**Date:** 2025

---

## Overview

These notes document findings from a series of experiments on monocular depth estimation using Depth Anything V2 (Yang et al., NeurIPS 2024). The investigation focused on understanding how well modern foundation models for depth estimation generalise across diverse scene types, and whether the resulting depth maps are accurate enough to support downstream autonomous-driving applications such as obstacle detection, bird's-eye-view projection, and 3D scene reconstruction.

## Background on Depth Anything V2

Depth Anything V2 is a family of vision-transformer-based monocular depth estimation models trained with a large-scale self-supervised pre-training strategy followed by supervised fine-tuning on labelled depth datasets. The key innovations over the first version include a more efficient DINOv2-based encoder, improved synthetic data generation for training, and the availability of metric-depth variants that output absolute-scale predictions (as opposed to relative/affine-invariant outputs). The model family spans four scales — Small (24.8M params), Base (97.5M), Large (335.3M), and Giant (1.01B) — allowing users to trade off between accuracy and inference speed depending on the deployment scenario.

## Key Experimental Findings

### 1. Cross-Scene Generalisation

One of the most significant observations was that Depth Anything V2 generalises remarkably well to scenes far outside its training distribution, but with predictable failure patterns:

- **Indoor scenes** exhibit higher error rates than outdoor scenes. This is attributable to the prevalence of reflective surfaces (glass, mirrors, polished floors), thin structures (chair legs, lamp poles), and the wider variety of depth ranges in a single frame. Close-range objects (under 1m) are particularly challenging, with AbsRel increasing by roughly 30-40% compared to mid-range objects.

- **Outdoor urban scenes** are handled well, especially when strong geometric cues (buildings, roads, vehicles) are present. The model struggles with sky regions, where depth is undefined. In practice, sky pixels often receive very large but finite depth predictions, which must be filtered before any downstream application.

- **Driving scenes** yield the best quantitative results among the four categories tested. This is likely because the KITTI and similar driving datasets are well-represented in the training data. Road surfaces are predicted with high accuracy, and dynamic objects (other vehicles, pedestrians) are handled reasonably well even though the model processes single frames independently.

- **Outdoor nature scenes** (forests, fields, water bodies) are more challenging than urban environments. Vegetation introduces ambiguity due to complex geometry at multiple scales, and water surfaces confuse the model with reflections and transparency.

### 2. Metric vs. Relative Depth

Depth Anything V2 offers both relative-depth and metric-depth model variants. Our experiments compared three alignment strategies for the relative-depth models (median scaling, least-squares scale-shift, and RANSAC-based alignment) against the direct metric-depth output:

- The metric-depth model consistently outperforms all alignment strategies for the relative model, confirming that learning absolute scale during training is superior to post-hoc alignment. The gap is especially large for driving scenes where accurate absolute distances matter.

- Among the alignment methods, least-squares scale-and-shift provides the best results on average, reducing AbsRel by approximately 8-12% compared to simple median scaling. RANSAC alignment offers marginal improvement on scenes with many outliers (e.g., sky pixels) but is otherwise comparable.

- An important practical takeaway is that relative-depth models remain useful when only ordinal depth relationships matter (e.g., layer ordering, focus effects), while metric-depth models are essential for any application requiring physical measurements.

### 3. Model Scale and Efficiency

The four model sizes follow a clear log-linear relationship between parameter count and accuracy. Doubling the parameter count roughly halves the remaining error gap to an asymptotic limit:

- **Small (24.8M):** Best choice for real-time applications on edge devices. At 42 FPS on an RTX 3090, it provides acceptable accuracy (AbsRel 0.082) for many use cases.
- **Base (97.5M):** A good balance between accuracy and speed. Runs at 28 FPS and covers the "knee" of the accuracy-speed Pareto front.
- **Large (335.3M):** Suitable for offline processing where accuracy is more important than speed. The jump from Base to Large provides a noticeable improvement in fine-grained details.
- **Giant (1.01B):** Achieves the best accuracy (AbsRel 0.047) but at only 6 FPS. Primarily useful for generating high-quality pseudo ground truth or for research benchmarking.

GPU memory consumption scales roughly linearly with parameter count: Small uses approximately 1.2 GB, Base 2.4 GB, Large 5.1 GB, and Giant 11.6 GB (at 518x518 input resolution).

### 4. Point Cloud Reconstruction Quality

We developed an improved depth-to-point-cloud pipeline that includes median-filter-based outlier rejection on the raw depth map, statistical outlier removal (SOR) on the resulting 3D points, and optional voxel downsampling. Key findings:

- SOR with 20 neighbours and a 2.0 standard-deviation threshold removes approximately 3-8% of points, depending on scene complexity. The visual quality improvement is substantial — floating artefacts from sky/reflection errors are largely eliminated.

- Voxel downsampling at 5 cm resolution reduces point counts by 60-80% with negligible loss in visual fidelity, making the clouds practical for downstream applications.

- For driving scenes, the resulting point clouds capture road geometry, nearby vehicles, and building facades with surprising accuracy. The main limitation is the lack of temporal consistency — since each frame is processed independently, sequential point clouds do not align perfectly without external pose information.

### 5. Autonomous Driving Applications

We prototyped a simple forward-collision-warning system based on strip-based minimum-depth estimation. The system divides the lower portion of the image into vertical strips and reports the nearest obstacle distance per strip. Combined with known camera intrinsics, this provides a basic but functional proximity alert. The system runs in real-time when paired with the Small model.

The bird's-eye-view projection provides an intuitive top-down representation of the scene, useful for planning and visualisation. However, it inherits all the inaccuracies of the underlying depth estimation, so it should be treated as approximate rather than precise.

## Limitations and Future Work

- **Temporal consistency:** Single-frame depth estimation lacks temporal smoothness. Future work should explore video-based depth models or post-hoc temporal filtering.
- **Scale ambiguity in relative depth:** While metric-depth models help, they are only available for specific training distributions. Generalisation to novel camera rigs remains an open challenge.
- **Dynamic objects:** The model handles static scenes well, but depth accuracy degrades for fast-moving objects due to motion blur and the absence of temporal reasoning.
- **Integration with LiDAR:** A natural extension is depth completion — using sparse LiDAR measurements to anchor the monocular depth predictions, potentially combining the spatial density of monocular depth with the metric accuracy of LiDAR.

## References

1. Yang, L., Kang, B., Huang, Z., Zhao, Z., Xu, X., Feng, J., & Zhao, H. (2024). Depth Anything V2. NeurIPS 2024.
2. Ranftl, R., Bochkovskiy, A., & Koltun, V. (2021). Vision Transformers for Dense Prediction. ICCV 2021.
3. Geiger, A., Lenz, P., & Urtasun, R. (2012). Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite. CVPR 2012.
4. Silberman, N., Hoiem, D., Kohli, P., & Fergus, R. (2012). Indoor Segmentation and Support Inference from RGBD Images. ECCV 2012.
