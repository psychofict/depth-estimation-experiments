"""
Error Distribution Analysis for Depth Estimation.

Generates:
  - Spatial error distribution heatmaps
  - Error vs depth-range histograms
  - Per-region error analysis (centre vs periphery)
  - Depth-dependent error curves

Author: Ebenezer Tarubinga, PRML Lab, Korea University
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import Normalize


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def abs_rel_map(
    pred: np.ndarray,
    gt: np.ndarray,
    min_depth: float = 1e-3,
    max_depth: float = 80.0,
) -> np.ndarray:
    """Compute per-pixel AbsRel error map with median-scale alignment.

    Returns
    -------
    np.ndarray
        Error map (H, W) with invalid pixels set to NaN.
    """
    valid = (gt > min_depth) & (gt < max_depth) & np.isfinite(pred) & (pred > 0)
    if valid.sum() == 0:
        return np.full(gt.shape, np.nan)

    scale = np.median(gt[valid]) / (np.median(pred[valid]) + 1e-8)
    pred_aligned = pred * scale
    error = np.full(gt.shape, np.nan)
    error[valid] = np.abs(pred_aligned[valid] - gt[valid]) / gt[valid]
    return error


# ---------------------------------------------------------------------------
# Spatial error distribution
# ---------------------------------------------------------------------------


def spatial_error_grid(
    error_map: np.ndarray,
    grid_rows: int = 6,
    grid_cols: int = 8,
) -> np.ndarray:
    """Aggregate error map into a spatial grid.

    Parameters
    ----------
    error_map : np.ndarray
        Per-pixel error (H, W) with NaN for invalid.
    grid_rows, grid_cols : int
        Grid resolution.

    Returns
    -------
    np.ndarray
        Mean error per cell (grid_rows, grid_cols).
    """
    H, W = error_map.shape
    grid = np.full((grid_rows, grid_cols), np.nan)
    for r in range(grid_rows):
        for c in range(grid_cols):
            r0, r1 = r * H // grid_rows, (r + 1) * H // grid_rows
            c0, c1 = c * W // grid_cols, (c + 1) * W // grid_cols
            patch = error_map[r0:r1, c0:c1]
            vals = patch[np.isfinite(patch)]
            if vals.size > 0:
                grid[r, c] = np.mean(vals)
    return grid


def plot_spatial_error(
    grid: np.ndarray,
    output_path: str,
    title: str = "Spatial Error Distribution (AbsRel)",
) -> None:
    """Heatmap of spatial error distribution."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        grid,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        ax=ax,
        cbar_kws={"label": "Mean AbsRel"},
        vmin=0,
        vmax=np.nanmax(grid) * 1.1,
    )
    ax.set_title(title)
    ax.set_xlabel("Horizontal Region")
    ax.set_ylabel("Vertical Region")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved spatial error heatmap -> {output_path}")


# ---------------------------------------------------------------------------
# Error vs depth range
# ---------------------------------------------------------------------------


def error_vs_depth_histogram(
    pred: np.ndarray,
    gt: np.ndarray,
    n_bins: int = 20,
    min_depth: float = 1e-3,
    max_depth: float = 80.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute mean AbsRel in evenly spaced depth bins.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        (bin_centres, mean_error, pixel_counts)
    """
    valid = (gt > min_depth) & (gt < max_depth) & np.isfinite(pred) & (pred > 0)
    scale = np.median(gt[valid]) / (np.median(pred[valid]) + 1e-8)
    pred_aligned = pred * scale

    bin_edges = np.linspace(min_depth, max_depth, n_bins + 1)
    bin_centres = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    mean_errors = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=np.int64)

    for i in range(n_bins):
        mask = valid & (gt >= bin_edges[i]) & (gt < bin_edges[i + 1])
        n = mask.sum()
        counts[i] = n
        if n > 0:
            mean_errors[i] = np.mean(np.abs(pred_aligned[mask] - gt[mask]) / gt[mask])

    return bin_centres, mean_errors, counts


def plot_error_vs_depth(
    bin_centres: np.ndarray,
    mean_errors: np.ndarray,
    counts: np.ndarray,
    output_path: str,
    title: str = "Error vs Depth Range",
) -> None:
    """Dual-axis plot: mean AbsRel and pixel count vs depth."""
    fig, ax1 = plt.subplots(figsize=(10, 5))
    colour_err = "steelblue"
    colour_cnt = "lightcoral"

    ax1.bar(bin_centres, mean_errors, width=(bin_centres[1] - bin_centres[0]) * 0.8,
            color=colour_err, alpha=0.7, label="Mean AbsRel")
    ax1.set_xlabel("Depth (m)")
    ax1.set_ylabel("Mean AbsRel", color=colour_err)
    ax1.tick_params(axis="y", labelcolor=colour_err)
    ax1.set_ylim(bottom=0)

    ax2 = ax1.twinx()
    ax2.plot(bin_centres, counts, color=colour_cnt, marker="o", linewidth=1.5, label="Pixel Count")
    ax2.set_ylabel("Pixel Count", color=colour_cnt)
    ax2.tick_params(axis="y", labelcolor=colour_cnt)

    ax1.set_title(title)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved error vs depth -> {output_path}")


# ---------------------------------------------------------------------------
# Centre vs periphery analysis
# ---------------------------------------------------------------------------


def centre_vs_periphery(
    error_map: np.ndarray,
    centre_fraction: float = 0.4,
) -> Dict[str, float]:
    """Compare error in the image centre vs periphery.

    Parameters
    ----------
    error_map : np.ndarray
        Per-pixel error (H, W) with NaN for invalid.
    centre_fraction : float
        Fraction of each dimension that defines the centre region.

    Returns
    -------
    Dict[str, float]
        ``centre_error`` and ``periphery_error``.
    """
    H, W = error_map.shape
    margin_h = int(H * (1 - centre_fraction) / 2)
    margin_w = int(W * (1 - centre_fraction) / 2)

    centre_mask = np.zeros((H, W), dtype=bool)
    centre_mask[margin_h:H - margin_h, margin_w:W - margin_w] = True

    centre_vals = error_map[centre_mask & np.isfinite(error_map)]
    periph_vals = error_map[~centre_mask & np.isfinite(error_map)]

    return {
        "centre_error": float(np.mean(centre_vals)) if centre_vals.size > 0 else float("nan"),
        "periphery_error": float(np.mean(periph_vals)) if periph_vals.size > 0 else float("nan"),
    }


def plot_centre_vs_periphery(
    results: List[Dict[str, float]],
    output_path: str,
) -> None:
    """Box plot of centre vs periphery errors across samples."""
    centres = [r["centre_error"] for r in results if np.isfinite(r["centre_error"])]
    peripheries = [r["periphery_error"] for r in results if np.isfinite(r["periphery_error"])]

    fig, ax = plt.subplots(figsize=(6, 5))
    bp = ax.boxplot(
        [centres, peripheries],
        labels=["Centre", "Periphery"],
        patch_artist=True,
        boxprops=dict(facecolor="lightblue"),
    )
    bp["boxes"][1].set_facecolor("lightsalmon")
    ax.set_ylabel("AbsRel")
    ax.set_title("Centre vs Periphery Error Distribution")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved centre vs periphery -> {output_path}")


# ---------------------------------------------------------------------------
# Depth-dependent error curves
# ---------------------------------------------------------------------------


def plot_depth_dependent_curves(
    all_bin_centres: List[np.ndarray],
    all_mean_errors: List[np.ndarray],
    labels: List[str],
    output_path: str,
) -> None:
    """Overlay depth-dependent error curves for multiple models/scenes.

    Parameters
    ----------
    all_bin_centres : List[np.ndarray]
        Bin centres for each curve.
    all_mean_errors : List[np.ndarray]
        Mean errors for each curve.
    labels : List[str]
        Legend labels.
    output_path : str
        Output path.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    palette = sns.color_palette("tab10", len(labels))

    for bc, me, label, colour in zip(all_bin_centres, all_mean_errors, labels, palette):
        valid_idx = np.isfinite(me)
        ax.plot(bc[valid_idx], me[valid_idx], marker="o", markersize=3, linewidth=1.5,
                label=label, color=colour)

    ax.set_xlabel("Depth (m)")
    ax.set_ylabel("Mean AbsRel")
    ax.set_title("Depth-Dependent Error Curves")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved depth-dependent curves -> {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Error distribution analysis for depth estimation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory of predicted depths (.npy).")
    parser.add_argument("--gt_dir", type=str, required=True, help="Directory of ground-truth depths (.npy or .png).")
    parser.add_argument("--output_dir", type=str, default="results/figures", help="Output directory.")
    parser.add_argument("--min_depth", type=float, default=1e-3)
    parser.add_argument("--max_depth", type=float, default=80.0)
    parser.add_argument("--n_bins", type=int, default=20, help="Number of depth bins.")
    parser.add_argument("--centre_fraction", type=float, default=0.4, help="Fraction defining centre region.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    pred_files = sorted(Path(args.pred_dir).glob("*.npy"))
    print(f"Found {len(pred_files)} prediction files.")

    all_grids: List[np.ndarray] = []
    all_cvp: List[Dict[str, float]] = []
    agg_bin_centres: Optional[np.ndarray] = None
    agg_errors: List[np.ndarray] = []

    for pf in pred_files:
        stem = pf.stem
        gt_npy = Path(args.gt_dir) / f"{stem}.npy"
        gt_png = Path(args.gt_dir) / f"{stem}.png"
        if gt_npy.exists():
            gt = np.load(str(gt_npy)).astype(np.float32)
        elif gt_png.exists():
            gt = cv2.imread(str(gt_png), cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
        else:
            continue

        pred = np.load(str(pf)).astype(np.float32)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

        # Error map
        emap = abs_rel_map(pred, gt, args.min_depth, args.max_depth)

        # Spatial grid
        grid = spatial_error_grid(emap)
        all_grids.append(grid)

        # Centre vs periphery
        cvp = centre_vs_periphery(emap, args.centre_fraction)
        all_cvp.append(cvp)

        # Error vs depth
        bc, me, _ = error_vs_depth_histogram(pred, gt, args.n_bins, args.min_depth, args.max_depth)
        agg_bin_centres = bc
        agg_errors.append(me)

    if not all_grids:
        print("No matching prediction/GT pairs found.")
        return

    # Aggregate spatial error
    mean_grid = np.nanmean(np.stack(all_grids), axis=0)
    plot_spatial_error(mean_grid, os.path.join(args.output_dir, "spatial_error_distribution.png"))

    # Centre vs periphery
    plot_centre_vs_periphery(all_cvp, os.path.join(args.output_dir, "centre_vs_periphery.png"))
    avg_c = np.nanmean([r["centre_error"] for r in all_cvp])
    avg_p = np.nanmean([r["periphery_error"] for r in all_cvp])
    print(f"  Average centre error: {avg_c:.4f}")
    print(f"  Average periphery error: {avg_p:.4f}")

    # Aggregated error vs depth
    if agg_bin_centres is not None and agg_errors:
        agg_mean = np.nanmean(np.stack(agg_errors), axis=0)
        agg_counts = np.ones_like(agg_mean)  # placeholder
        plot_error_vs_depth(
            agg_bin_centres, agg_mean, agg_counts,
            os.path.join(args.output_dir, "error_vs_depth.png"),
        )

    print("\nError distribution analysis complete.")


if __name__ == "__main__":
    main()
