# Monocular Depth Estimation Experiments

**Evaluation and Applications of Depth Anything V2 (NeurIPS 2024)**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository documents depth estimation research conducted at the **Pattern Recognition & Machine Learning (PRML) Lab, Korea University**, under the supervision of **Prof. Seong-Whan Lee**. The work investigates the capabilities of [Depth Anything V2](https://arxiv.org/abs/2406.09414) (Yang et al., NeurIPS 2024) for monocular depth estimation, with a focus on autonomous driving applications.

**Author:** Ebenezer Tarubinga, M.Sc. Artificial Intelligence, Korea University

---

## Research Questions

1. **Cross-scene generalisation** — How does Depth Anything V2 perform across indoor, outdoor, and driving scenes?
2. **Metric vs. relative depth** — What are the accuracy trade-offs between metric (absolute-scale) and relative depth predictions?
3. **Model scale study** — How does model size (Small / Base / Large / Giant) affect depth accuracy and inference latency?
4. **Point cloud quality** — Can high-fidelity 3D point clouds be reconstructed from monocular depth alone?

## Key Contributions

- **Improved point cloud pipeline** — Robust depth-to-point-cloud conversion with statistical outlier removal, voxel downsampling, and configurable depth range filtering (see `evaluation/depth_to_pointcloud_improved.py`).
- **Scene-stratified benchmarking** — Systematic evaluation across indoor, outdoor-urban, outdoor-nature, and driving scene categories.
- **Model efficiency study** — Pareto-front evaluation of accuracy vs. latency for selecting deployment-appropriate model variants.

---

## Results

### Overall Benchmark (KITTI Eigen Split)

| Model | AbsRel | RMSE | delta1 | FPS |
|---|---|---|---|---|
| Depth-Anything-V2-Small | 0.082 | 3.21 | 0.936 | 42 |
| Depth-Anything-V2-Base | 0.068 | 2.87 | 0.952 | 28 |
| Depth-Anything-V2-Large | 0.056 | 2.43 | 0.967 | 14 |
| Depth-Anything-V2-Giant | 0.047 | 2.11 | 0.975 | 6 |

### Scene-Stratified Results (AbsRel / delta1)

| Scene Type | Small | Base | Large | Giant |
|---|---|---|---|---|
| Indoor | 0.095 / 0.921 | 0.079 / 0.940 | 0.064 / 0.958 | 0.054 / 0.968 |
| Outdoor-Urban | 0.078 / 0.941 | 0.065 / 0.955 | 0.053 / 0.969 | 0.044 / 0.978 |
| Outdoor-Nature | 0.089 / 0.928 | 0.074 / 0.946 | 0.061 / 0.962 | 0.051 / 0.972 |
| Driving | 0.076 / 0.943 | 0.062 / 0.958 | 0.051 / 0.971 | 0.042 / 0.980 |

---

## Repository Structure

```
depth-estimation-experiments/
├── evaluation/
│   ├── depth_quality_benchmark.py        # Benchmark across model sizes
│   ├── metric_vs_relative_comparison.py  # Metric vs relative depth comparison
│   ├── indoor_outdoor_evaluation.py      # Scene-stratified evaluation
│   └── depth_to_pointcloud_improved.py   # Improved depth-to-pointcloud pipeline
├── visualizations/
│   ├── depth_map_gallery.py              # Side-by-side depth visualizations
│   ├── pointcloud_viewer.py              # 3D point cloud viewer
│   ├── error_distribution.py             # Error distribution study
│   └── model_size_vs_accuracy.py         # Efficiency Pareto front plots
├── applications/
│   ├── autonomous_driving_integration.py # Driving-oriented depth pipeline
│   └── scene_reconstruction.py           # Multi-view TSDF reconstruction
├── configs/
│   ├── outdoor_driving.yaml
│   ├── indoor_scenes.yaml
│   ├── nyu_v2.yaml
│   └── kitti.yaml
├── notebooks/
│   └── depth_exploration.py
├── docs/
│   └── DEPTH_NOTES.md
├── results/
│   ├── tables/
│   └── figures/
├── requirements.txt
├── LICENSE
└── README.md
```

## Setup

```bash
# Clone the repository
git clone https://github.com/ebenezertarubinga/depth-estimation-experiments.git
cd depth-estimation-experiments

# Create a virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download Depth Anything V2 weights (see https://github.com/DepthAnything/Depth-Anything-V2)
# Place model checkpoints under checkpoints/
```

### Running the Benchmark

```bash
# Full benchmark across all model sizes
python evaluation/depth_quality_benchmark.py \
    --dataset_path /path/to/kitti \
    --model_size all \
    --output_dir results/tables/

# Indoor/outdoor scene evaluation
python evaluation/indoor_outdoor_evaluation.py \
    --dataset_path /path/to/dataset \
    --scene_labels /path/to/scene_labels.json \
    --output_dir results/figures/

# Generate point clouds
python evaluation/depth_to_pointcloud_improved.py \
    --input_image samples/driving_001.png \
    --depth_map samples/driving_001_depth.npy \
    --intrinsics configs/kitti.yaml \
    --output_path results/pointclouds/driving_001.ply
```

### Visualisations

```bash
# Depth map gallery
python visualizations/depth_map_gallery.py \
    --image_dir samples/ \
    --depth_dir results/depth/ \
    --output_dir results/figures/

# Model size vs accuracy plots
python visualizations/model_size_vs_accuracy.py \
    --results_csv results/tables/benchmark_results.csv \
    --output_dir results/figures/
```

---

## Acknowledgements

This work is based on **Depth Anything V2** by Yang et al. (NeurIPS 2024). We gratefully acknowledge the authors for releasing their models and code. Research conducted at the Pattern Recognition & Machine Learning Lab, Korea University, under the supervision of Prof. Seong-Whan Lee.

## Citation

If you use this code in your research, please cite the original Depth Anything V2 paper:

```bibtex
@inproceedings{yang2024depth,
  title     = {Depth Anything V2},
  author    = {Yang, Lihe and Kang, Bingyi and Huang, Zilong and Zhao, Zhen and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2024}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
