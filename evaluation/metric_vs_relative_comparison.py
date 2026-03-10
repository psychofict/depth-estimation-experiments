"""
Metric vs. Relative Depth Comparison.

Compares metric (absolute-scale) depth predictions with relative depth
outputs from Depth Anything V2. Analyses scale ambiguity in relative
depth and evaluates alignment methods (least-squares, median scaling).

Author: Ebenezer Tarubinga, PRML Lab, Korea University
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Scale alignment methods
# ---------------------------------------------------------------------------


def median_scaling(pred: np.ndarray, gt: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Align predicted depth to ground truth via median ratio.

    Parameters
    ----------
    pred : np.ndarray
        Predicted relative depth (H, W).
    gt : np.ndarray
        Ground-truth metric depth (H, W).
    valid_mask : np.ndarray
        Boolean mask of valid pixels.

    Returns
    -------
    np.ndarray
        Scaled prediction.
    """
    scale = np.median(gt[valid_mask]) / (np.median(pred[valid_mask]) + 1e-8)
    return pred * scale


def least_squares_alignment(pred: np.ndarray, gt: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Align predicted depth via least-squares fit (scale + shift).

    Solves for ``s`` and ``t`` in ``gt = s * pred + t`` using ordinary
    least-squares on valid pixels.

    Parameters
    ----------
    pred : np.ndarray
        Predicted relative depth (H, W).
    gt : np.ndarray
        Ground-truth metric depth (H, W).
    valid_mask : np.ndarray
        Boolean mask of valid pixels.

    Returns
    -------
    np.ndarray
        Aligned prediction.
    """
    p = pred[valid_mask].flatten()
    g = gt[valid_mask].flatten()
    A = np.stack([p, np.ones_like(p)], axis=1)
    result, _, _, _ = np.linalg.lstsq(A, g, rcond=None)
    scale, shift = result[0], result[1]
    return pred * scale + shift


def ransac_alignment(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: np.ndarray,
    n_iterations: int = 1000,
    inlier_threshold: float = 0.1,
) -> np.ndarray:
    """RANSAC-based scale-shift alignment for robustness to outliers.

    Parameters
    ----------
    pred, gt, valid_mask :
        Same as other alignment functions.
    n_iterations : int
        Number of RANSAC iterations.
    inlier_threshold : float
        Relative error threshold for inliers.

    Returns
    -------
    np.ndarray
        Aligned prediction.
    """
    p = pred[valid_mask].flatten()
    g = gt[valid_mask].flatten()
    n = len(p)
    best_inliers = 0
    best_scale, best_shift = 1.0, 0.0

    rng = np.random.default_rng(42)
    for _ in range(n_iterations):
        idx = rng.choice(n, size=2, replace=False)
        A = np.stack([p[idx], np.ones(2)], axis=1)
        try:
            params = np.linalg.solve(A, g[idx])
        except np.linalg.LinAlgError:
            continue
        s, t = params[0], params[1]
        aligned = p * s + t
        rel_err = np.abs(aligned - g) / (g + 1e-8)
        n_inliers = int(np.sum(rel_err < inlier_threshold))
        if n_inliers > best_inliers:
            best_inliers = n_inliers
            best_scale, best_shift = s, t

    return pred * best_scale + best_shift


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def compute_correlation(pred: np.ndarray, gt: np.ndarray, valid_mask: np.ndarray) -> Dict[str, float]:
    """Compute Pearson and Spearman correlation between pred and gt.

    Parameters
    ----------
    pred, gt : np.ndarray
        Depth maps of shape (H, W).
    valid_mask : np.ndarray
        Boolean mask.

    Returns
    -------
    Dict[str, float]
        ``pearson_r``, ``spearman_r``, ``abs_rel`` after median scaling.
    """
    p = pred[valid_mask].flatten()
    g = gt[valid_mask].flatten()
    pearson_r, _ = stats.pearsonr(p, g)
    spearman_r, _ = stats.spearmanr(p, g)

    # AbsRel after median scaling
    scale = np.median(g) / (np.median(p) + 1e-8)
    abs_rel = float(np.mean(np.abs(p * scale - g) / g))

    return {"pearson_r": float(pearson_r), "spearman_r": float(spearman_r), "abs_rel": abs_rel}


def evaluate_alignments(
    pred_relative: np.ndarray,
    pred_metric: np.ndarray,
    gt: np.ndarray,
    min_depth: float = 1e-3,
    max_depth: float = 80.0,
) -> Dict[str, Dict[str, float]]:
    """Evaluate different alignment strategies.

    Returns
    -------
    Dict[str, Dict[str, float]]
        Keys are alignment method names; values are metric dicts.
    """
    valid = (gt > min_depth) & (gt < max_depth) & (pred_relative > 1e-6)
    results: Dict[str, Dict[str, float]] = {}

    # Metric depth (direct comparison)
    if pred_metric is not None:
        pm = np.clip(pred_metric, min_depth, max_depth)
        abs_rel_metric = float(np.mean(np.abs(pm[valid] - gt[valid]) / gt[valid]))
        results["metric_direct"] = {"abs_rel": abs_rel_metric}

    # Relative depth + median scaling
    aligned_median = median_scaling(pred_relative, gt, valid)
    aligned_median = np.clip(aligned_median, min_depth, max_depth)
    abs_rel_median = float(np.mean(np.abs(aligned_median[valid] - gt[valid]) / gt[valid]))
    results["relative_median"] = {"abs_rel": abs_rel_median}

    # Relative depth + least-squares
    aligned_ls = least_squares_alignment(pred_relative, gt, valid)
    aligned_ls = np.clip(aligned_ls, min_depth, max_depth)
    abs_rel_ls = float(np.mean(np.abs(aligned_ls[valid] - gt[valid]) / gt[valid]))
    results["relative_least_squares"] = {"abs_rel": abs_rel_ls}

    # Relative depth + RANSAC
    aligned_ransac = ransac_alignment(pred_relative, gt, valid)
    aligned_ransac = np.clip(aligned_ransac, min_depth, max_depth)
    abs_rel_ransac = float(np.mean(np.abs(aligned_ransac[valid] - gt[valid]) / gt[valid]))
    results["relative_ransac"] = {"abs_rel": abs_rel_ransac}

    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_metric_vs_relative(
    gt_values: np.ndarray,
    metric_values: np.ndarray,
    relative_aligned: np.ndarray,
    output_path: str,
) -> None:
    """Generate scatter plots of metric vs relative depth correlation.

    Parameters
    ----------
    gt_values : np.ndarray
        Ground-truth depth values (1-D).
    metric_values : np.ndarray
        Metric-depth predictions (1-D).
    relative_aligned : np.ndarray
        Aligned relative-depth predictions (1-D).
    output_path : str
        Path to save the figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Metric depth vs GT
    ax = axes[0]
    subsample = np.random.default_rng(0).choice(len(gt_values), size=min(5000, len(gt_values)), replace=False)
    ax.scatter(gt_values[subsample], metric_values[subsample], s=1, alpha=0.3, c="steelblue")
    lims = [0, min(gt_values.max(), 80)]
    ax.plot(lims, lims, "r--", linewidth=1, label="Perfect prediction")
    ax.set_xlabel("Ground-truth depth (m)")
    ax.set_ylabel("Metric depth prediction (m)")
    ax.set_title("Metric Depth vs Ground Truth")
    ax.legend()
    ax.set_aspect("equal")

    # Aligned relative depth vs GT
    ax = axes[1]
    ax.scatter(gt_values[subsample], relative_aligned[subsample], s=1, alpha=0.3, c="darkorange")
    ax.plot(lims, lims, "r--", linewidth=1, label="Perfect prediction")
    ax.set_xlabel("Ground-truth depth (m)")
    ax.set_ylabel("Aligned relative depth (m)")
    ax.set_title("Relative Depth (LS-aligned) vs Ground Truth")
    ax.legend()
    ax.set_aspect("equal")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved correlation plot to {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare metric vs relative depth outputs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--metric_dir", type=str, required=True, help="Directory of metric depth predictions (.npy).")
    parser.add_argument("--relative_dir", type=str, required=True, help="Directory of relative depth predictions (.npy).")
    parser.add_argument("--gt_dir", type=str, required=True, help="Directory of ground-truth depth maps (.npy or .png).")
    parser.add_argument("--output_dir", type=str, default="results/figures", help="Output directory for figures.")
    parser.add_argument("--min_depth", type=float, default=1e-3, help="Minimum valid depth.")
    parser.add_argument("--max_depth", type=float, default=80.0, help="Maximum valid depth.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    metric_files = sorted(Path(args.metric_dir).glob("*.npy"))
    relative_files = sorted(Path(args.relative_dir).glob("*.npy"))
    gt_files = sorted(Path(args.gt_dir).glob("*.npy")) or sorted(Path(args.gt_dir).glob("*.png"))

    assert len(metric_files) == len(relative_files) == len(gt_files), (
        f"Mismatch: {len(metric_files)} metric, {len(relative_files)} relative, {len(gt_files)} GT files."
    )

    print(f"Found {len(gt_files)} evaluation pairs.")

    all_gt, all_metric, all_relative_aligned = [], [], []
    alignment_results: Dict[str, List[float]] = {
        "metric_direct": [],
        "relative_median": [],
        "relative_least_squares": [],
        "relative_ransac": [],
    }

    for mf, rf, gf in tqdm(zip(metric_files, relative_files, gt_files), total=len(gt_files)):
        pred_metric = np.load(str(mf)).astype(np.float32)
        pred_relative = np.load(str(rf)).astype(np.float32)
        if str(gf).endswith(".png"):
            gt = cv2.imread(str(gf), cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
        else:
            gt = np.load(str(gf)).astype(np.float32)

        res = evaluate_alignments(pred_relative, pred_metric, gt, args.min_depth, args.max_depth)
        for method, metrics in res.items():
            alignment_results[method].append(metrics["abs_rel"])

        valid = (gt > args.min_depth) & (gt < args.max_depth) & (pred_relative > 1e-6)
        aligned = least_squares_alignment(pred_relative, gt, valid)
        all_gt.append(gt[valid])
        all_metric.append(np.clip(pred_metric[valid], args.min_depth, args.max_depth))
        all_relative_aligned.append(np.clip(aligned[valid], args.min_depth, args.max_depth))

    # Print summary
    print("\n=== Alignment Comparison (mean AbsRel) ===")
    for method, values in alignment_results.items():
        print(f"  {method:30s}: {np.mean(values):.4f}")

    # Concatenate for plotting
    gt_cat = np.concatenate(all_gt)
    metric_cat = np.concatenate(all_metric)
    relative_cat = np.concatenate(all_relative_aligned)

    output_path = os.path.join(args.output_dir, "metric_vs_relative_correlation.png")
    plot_metric_vs_relative(gt_cat, metric_cat, relative_cat, output_path)


if __name__ == "__main__":
    main()
