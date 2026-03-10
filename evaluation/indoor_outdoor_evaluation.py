"""
Indoor / Outdoor Scene-Stratified Depth Evaluation.

Splits depth estimation evaluation by scene category and analyses
failure modes specific to each environment type:
  - Indoor: close-range accuracy, reflective surfaces, thin structures.
  - Outdoor-Urban: distant objects, sky handling, scale ambiguity.
  - Outdoor-Nature: vegetation, water, unstructured geometry.
  - Driving: dynamic objects, road surface quality, depth range.

Author: Ebenezer Tarubinga, PRML Lab, Korea University
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Metrics (shared with depth_quality_benchmark.py)
# ---------------------------------------------------------------------------

METRIC_NAMES = ["abs_rel", "sq_rel", "rmse", "rmse_log", "d1", "d2", "d3"]


def compute_depth_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    min_depth: float = 1e-3,
    max_depth: float = 80.0,
) -> Dict[str, float]:
    """Compute standard monocular depth metrics on valid pixels."""
    valid = (gt > min_depth) & (gt < max_depth)
    p, g = pred[valid], gt[valid]
    if p.size == 0:
        return {k: float("nan") for k in METRIC_NAMES}

    scale = np.median(g) / (np.median(p) + 1e-8)
    p = np.clip(p * scale, min_depth, max_depth)

    abs_rel = np.mean(np.abs(p - g) / g)
    sq_rel = np.mean(((p - g) ** 2) / g)
    rmse = np.sqrt(np.mean((p - g) ** 2))
    rmse_log = np.sqrt(np.mean((np.log(p) - np.log(g)) ** 2))
    ratio = np.maximum(p / g, g / p)
    d1 = np.mean(ratio < 1.25)
    d2 = np.mean(ratio < 1.25 ** 2)
    d3 = np.mean(ratio < 1.25 ** 3)
    return dict(abs_rel=float(abs_rel), sq_rel=float(sq_rel), rmse=float(rmse),
                rmse_log=float(rmse_log), d1=float(d1), d2=float(d2), d3=float(d3))


# ---------------------------------------------------------------------------
# Depth-range breakdown
# ---------------------------------------------------------------------------


def compute_depth_range_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    depth_bins: List[Tuple[float, float]],
) -> Dict[str, Dict[str, float]]:
    """Compute metrics within specified depth ranges.

    Parameters
    ----------
    pred, gt : np.ndarray
        Predicted and ground-truth depth maps (H, W).
    depth_bins : List[Tuple[float, float]]
        List of (min_depth, max_depth) tuples.

    Returns
    -------
    Dict[str, Dict[str, float]]
        Metrics for each depth range keyed by ``"<min>-<max>m"``.
    """
    results = {}
    for lo, hi in depth_bins:
        label = f"{lo:.0f}-{hi:.0f}m"
        mask = (gt >= lo) & (gt < hi)
        if mask.sum() < 10:
            results[label] = {k: float("nan") for k in METRIC_NAMES}
            continue
        sub_pred = pred.copy()
        sub_gt = gt.copy()
        sub_gt[~mask] = 0.0
        results[label] = compute_depth_metrics(sub_pred, sub_gt, min_depth=lo, max_depth=hi)
    return results


# ---------------------------------------------------------------------------
# Spatial error examination
# ---------------------------------------------------------------------------


def compute_spatial_error(
    pred: np.ndarray,
    gt: np.ndarray,
    grid_rows: int = 4,
    grid_cols: int = 4,
    min_depth: float = 1e-3,
    max_depth: float = 80.0,
) -> np.ndarray:
    """Compute mean AbsRel in a spatial grid.

    Parameters
    ----------
    pred, gt : np.ndarray
        Depth maps of shape (H, W).
    grid_rows, grid_cols : int
        Grid resolution.

    Returns
    -------
    np.ndarray
        AbsRel values of shape (grid_rows, grid_cols).
    """
    H, W = gt.shape
    errors = np.full((grid_rows, grid_cols), np.nan)
    for r in range(grid_rows):
        for c in range(grid_cols):
            r0, r1 = r * H // grid_rows, (r + 1) * H // grid_rows
            c0, c1 = c * W // grid_cols, (c + 1) * W // grid_cols
            patch_gt = gt[r0:r1, c0:c1]
            patch_pred = pred[r0:r1, c0:c1]
            valid = (patch_gt > min_depth) & (patch_gt < max_depth)
            if valid.sum() < 5:
                continue
            scale = np.median(patch_gt[valid]) / (np.median(patch_pred[valid]) + 1e-8)
            aligned = patch_pred * scale
            errors[r, c] = float(np.mean(np.abs(aligned[valid] - patch_gt[valid]) / patch_gt[valid]))
    return errors


# ---------------------------------------------------------------------------
# Failure mode detectors
# ---------------------------------------------------------------------------


def detect_sky_pixels(image: np.ndarray, depth: np.ndarray, sky_depth_threshold: float = 70.0) -> np.ndarray:
    """Heuristic sky detection: top-half pixels with depth above threshold.

    Parameters
    ----------
    image : np.ndarray
        RGB image (H, W, 3).
    depth : np.ndarray
        Ground-truth depth (H, W).
    sky_depth_threshold : float
        Depth value above which pixels are considered sky.

    Returns
    -------
    np.ndarray
        Boolean mask of sky pixels (H, W).
    """
    H = image.shape[0]
    top_half = np.zeros(depth.shape, dtype=bool)
    top_half[:H // 2, :] = True
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    high_value = hsv[:, :, 2] > 150
    return top_half & (depth > sky_depth_threshold) & high_value


def detect_reflective_surfaces(image: np.ndarray) -> np.ndarray:
    """Detect potentially reflective surfaces via specular highlights.

    Parameters
    ----------
    image : np.ndarray
        RGB image (H, W, 3).

    Returns
    -------
    np.ndarray
        Boolean mask of specular-highlight pixels.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, bright_mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bright_mask = cv2.dilate(bright_mask, kernel, iterations=2)
    return bright_mask.astype(bool)


def detect_dynamic_objects(flow_magnitude: Optional[np.ndarray], threshold: float = 2.0) -> Optional[np.ndarray]:
    """Flag dynamic pixels from precomputed optical flow magnitude.

    Parameters
    ----------
    flow_magnitude : np.ndarray or None
        Optical-flow magnitude map (H, W). If None, returns None.
    threshold : float
        Pixel displacement threshold for dynamic classification.

    Returns
    -------
    np.ndarray or None
        Boolean mask of dynamic pixels.
    """
    if flow_magnitude is None:
        return None
    return flow_magnitude > threshold


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_scene_comparison(
    scene_metrics: Dict[str, Dict[str, float]],
    output_path: str,
) -> None:
    """Bar chart comparing AbsRel and delta1 across scene types."""
    scenes = list(scene_metrics.keys())
    abs_rel = [scene_metrics[s]["abs_rel"] for s in scenes]
    d1 = [scene_metrics[s]["d1"] for s in scenes]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colours = sns.color_palette("Set2", len(scenes))

    axes[0].bar(scenes, abs_rel, color=colours)
    axes[0].set_ylabel("AbsRel (lower is better)")
    axes[0].set_title("Absolute Relative Error by Scene Type")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(scenes, d1, color=colours)
    axes[1].set_ylabel("delta1 (higher is better)")
    axes[1].set_title("Threshold Accuracy (delta < 1.25) by Scene Type")
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved scene comparison to {output_path}")


def plot_depth_range_evaluation(
    range_metrics: Dict[str, Dict[str, float]],
    output_path: str,
) -> None:
    """Line plot of AbsRel vs depth range."""
    labels = list(range_metrics.keys())
    abs_rels = [range_metrics[l]["abs_rel"] for l in labels]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(labels, abs_rels, marker="o", linewidth=2, color="coral")
    ax.set_xlabel("Depth Range")
    ax.set_ylabel("AbsRel")
    ax.set_title("Depth Estimation Error vs Depth Range")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved depth-range evaluation to {output_path}")


def plot_spatial_error_heatmap(
    spatial_error: np.ndarray,
    output_path: str,
) -> None:
    """Heatmap of spatial error distribution."""
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(spatial_error, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "AbsRel"})
    ax.set_title("Spatial Error Distribution (AbsRel)")
    ax.set_xlabel("Horizontal region")
    ax.set_ylabel("Vertical region")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved spatial error heatmap to {output_path}")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_dataset(
    dataset_path: str,
    scene_labels_path: str,
) -> Dict[str, List[Dict[str, str]]]:
    """Load dataset grouped by scene type.

    Parameters
    ----------
    dataset_path : str
        Root directory with ``images/`` and ``depth/`` subdirectories.
    scene_labels_path : str
        JSON file mapping image filenames to scene type strings.

    Returns
    -------
    Dict[str, List[Dict[str, str]]]
        Mapping from scene type to list of sample dicts.
    """
    with open(scene_labels_path) as f:
        labels: Dict[str, str] = json.load(f)

    grouped: Dict[str, List[Dict[str, str]]] = {}
    image_dir = Path(dataset_path) / "images"
    depth_dir = Path(dataset_path) / "depth"

    for img_name, scene in labels.items():
        img_path = image_dir / img_name
        stem = Path(img_name).stem
        depth_path_npy = depth_dir / f"{stem}.npy"
        depth_path_png = depth_dir / f"{stem}.png"
        dp = str(depth_path_npy) if depth_path_npy.exists() else str(depth_path_png)
        if not img_path.exists():
            continue
        grouped.setdefault(scene, []).append({"image": str(img_path), "depth": dp})

    return grouped


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Indoor / outdoor scene-stratified depth evaluation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset_path", type=str, required=True, help="Root directory of the dataset.")
    parser.add_argument("--prediction_dir", type=str, required=True, help="Directory of depth predictions (.npy).")
    parser.add_argument("--scene_labels", type=str, required=True, help="JSON mapping filenames to scene types.")
    parser.add_argument("--output_dir", type=str, default="results/figures", help="Output directory.")
    parser.add_argument("--min_depth", type=float, default=1e-3)
    parser.add_argument("--max_depth", type=float, default=80.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    grouped = load_dataset(args.dataset_path, args.scene_labels)
    print(f"Scene types: {list(grouped.keys())}")

    depth_bins = [(0, 5), (5, 15), (15, 30), (30, 50), (50, 80)]
    scene_metrics: Dict[str, Dict[str, float]] = {}
    all_spatial_errors: List[np.ndarray] = []

    for scene_type, samples in grouped.items():
        print(f"\n--- {scene_type} ({len(samples)} samples) ---")
        metrics_list: List[Dict[str, float]] = []
        range_metrics_list: List[Dict[str, Dict[str, float]]] = []

        for sample in tqdm(samples, desc=scene_type):
            gt_path = sample["depth"]
            gt = np.load(gt_path).astype(np.float32) if gt_path.endswith(".npy") else (
                cv2.imread(gt_path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
            )
            stem = Path(sample["image"]).stem
            pred_path = os.path.join(args.prediction_dir, f"{stem}.npy")
            if not os.path.exists(pred_path):
                continue
            pred = np.load(pred_path).astype(np.float32)
            if pred.shape != gt.shape:
                pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

            m = compute_depth_metrics(pred, gt, args.min_depth, args.max_depth)
            metrics_list.append(m)
            range_metrics_list.append(compute_depth_range_metrics(pred, gt, depth_bins))

            # Spatial error on first sample
            if len(all_spatial_errors) < 20:
                se = compute_spatial_error(pred, gt)
                all_spatial_errors.append(se)

        if not metrics_list:
            continue

        avg = {k: float(np.nanmean([m[k] for m in metrics_list])) for k in METRIC_NAMES}
        scene_metrics[scene_type] = avg
        print(f"  AbsRel: {avg['abs_rel']:.4f}  |  d1: {avg['d1']:.4f}  |  RMSE: {avg['rmse']:.4f}")

        # Average depth-range metrics
        avg_range: Dict[str, Dict[str, float]] = {}
        for label in range_metrics_list[0]:
            avg_range[label] = {
                k: float(np.nanmean([rm[label][k] for rm in range_metrics_list]))
                for k in METRIC_NAMES
            }
        plot_depth_range_evaluation(avg_range, os.path.join(args.output_dir, f"depth_range_{scene_type}.png"))

    # Cross-scene comparison
    if scene_metrics:
        plot_scene_comparison(scene_metrics, os.path.join(args.output_dir, "scene_comparison.png"))

    # Average spatial error heatmap
    if all_spatial_errors:
        mean_spatial = np.nanmean(np.stack(all_spatial_errors), axis=0)
        plot_spatial_error_heatmap(mean_spatial, os.path.join(args.output_dir, "spatial_error_heatmap.png"))

    print("\nDone.")


if __name__ == "__main__":
    main()
