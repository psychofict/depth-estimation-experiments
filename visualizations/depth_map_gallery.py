"""
Depth Map Gallery Visualisation.

Generates side-by-side multi-panel figures showing:
  RGB image | Depth (colormap) | Error map

Supports multiple colormaps (plasma, inferno, viridis) and
comparison across model sizes (Small / Base / Large / Giant).

Author: Ebenezer Tarubinga, PRML Lab, Korea University
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable


# ---------------------------------------------------------------------------
# Colour-mapped depth rendering
# ---------------------------------------------------------------------------


def render_depth_colourmap(
    depth: np.ndarray,
    cmap: str = "plasma",
    min_depth: Optional[float] = None,
    max_depth: Optional[float] = None,
) -> np.ndarray:
    """Convert a depth map to a colour-mapped RGB image.

    Parameters
    ----------
    depth : np.ndarray
        Depth map of shape (H, W).
    cmap : str
        Matplotlib colormap name.
    min_depth, max_depth : float or None
        Clipping bounds. If None, derived from data.

    Returns
    -------
    np.ndarray
        Colour-mapped image (H, W, 3) in [0, 255] uint8.
    """
    valid = np.isfinite(depth) & (depth > 0)
    if min_depth is None:
        min_depth = float(depth[valid].min()) if valid.any() else 0.0
    if max_depth is None:
        max_depth = float(depth[valid].max()) if valid.any() else 1.0

    norm = Normalize(vmin=min_depth, vmax=max_depth, clip=True)
    cm = plt.get_cmap(cmap)
    depth_normalised = norm(depth)
    depth_rgba = cm(depth_normalised)
    depth_rgb = (depth_rgba[:, :, :3] * 255).astype(np.uint8)

    # Mark invalid pixels as black
    depth_rgb[~valid] = 0
    return depth_rgb


def compute_error_map(
    pred: np.ndarray,
    gt: np.ndarray,
    metric: str = "abs_rel",
    min_depth: float = 1e-3,
    max_depth: float = 80.0,
) -> np.ndarray:
    """Compute a per-pixel error map.

    Parameters
    ----------
    pred, gt : np.ndarray
        Predicted and ground-truth depth maps (H, W).
    metric : str
        Error metric: ``abs_rel``, ``abs``, or ``sq``.
    min_depth, max_depth : float
        Valid depth range.

    Returns
    -------
    np.ndarray
        Error map (H, W) with invalid pixels set to NaN.
    """
    valid = (gt > min_depth) & (gt < max_depth) & np.isfinite(pred) & (pred > 0)

    # Median-scale alignment
    if valid.any():
        scale = np.median(gt[valid]) / (np.median(pred[valid]) + 1e-8)
        pred = pred * scale

    error = np.full_like(gt, np.nan)
    if metric == "abs_rel":
        error[valid] = np.abs(pred[valid] - gt[valid]) / gt[valid]
    elif metric == "abs":
        error[valid] = np.abs(pred[valid] - gt[valid])
    elif metric == "sq":
        error[valid] = (pred[valid] - gt[valid]) ** 2
    return error


# ---------------------------------------------------------------------------
# Single-sample panel
# ---------------------------------------------------------------------------


def plot_single_sample(
    rgb: np.ndarray,
    depth_pred: np.ndarray,
    depth_gt: Optional[np.ndarray],
    title: str = "",
    cmap: str = "plasma",
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (18, 5),
) -> None:
    """Plot a single RGB | Depth | Error triplet.

    Parameters
    ----------
    rgb : np.ndarray
        Input RGB image (H, W, 3).
    depth_pred : np.ndarray
        Predicted depth map (H, W).
    depth_gt : np.ndarray or None
        Ground-truth depth map (H, W). If None, error panel is skipped.
    title : str
        Figure super-title.
    cmap : str
        Colormap for depth rendering.
    output_path : str or None
        If provided, save figure to this path.
    figsize : Tuple[int, int]
        Figure size.
    """
    n_cols = 3 if depth_gt is not None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=figsize)

    # RGB
    axes[0].imshow(rgb)
    axes[0].set_title("Input RGB")
    axes[0].axis("off")

    # Depth prediction
    depth_vis = render_depth_colourmap(depth_pred, cmap=cmap)
    im_depth = axes[1].imshow(depth_vis)
    axes[1].set_title(f"Predicted Depth ({cmap})")
    axes[1].axis("off")

    # Error map
    if depth_gt is not None:
        error = compute_error_map(depth_pred, depth_gt, metric="abs_rel")
        im_err = axes[2].imshow(error, cmap="hot", vmin=0, vmax=0.3)
        axes[2].set_title("AbsRel Error")
        axes[2].axis("off")
        divider = make_axes_locatable(axes[2])
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im_err, cax=cax, label="AbsRel")

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Multi-scene gallery
# ---------------------------------------------------------------------------


def plot_gallery(
    samples: List[Dict[str, str]],
    cmap: str = "plasma",
    max_samples: int = 8,
    output_path: Optional[str] = None,
) -> None:
    """Generate a gallery figure with multiple samples.

    Parameters
    ----------
    samples : List[Dict[str, str]]
        Each dict has keys ``image``, ``depth_pred``, and optionally ``depth_gt``.
    cmap : str
        Matplotlib colormap.
    max_samples : int
        Maximum number of rows.
    output_path : str or None
        Output file path.
    """
    n = min(len(samples), max_samples)
    has_gt = "depth_gt" in samples[0] and samples[0]["depth_gt"] is not None
    n_cols = 3 if has_gt else 2

    fig, axes = plt.subplots(n, n_cols, figsize=(6 * n_cols, 4 * n))

    if n == 1:
        axes = axes[np.newaxis, :]

    for i in range(n):
        s = samples[i]
        rgb = cv2.cvtColor(cv2.imread(s["image"]), cv2.COLOR_BGR2RGB)
        pred = np.load(s["depth_pred"]) if s["depth_pred"].endswith(".npy") else (
            cv2.imread(s["depth_pred"], cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
        )

        if pred.shape[:2] != rgb.shape[:2]:
            pred = cv2.resize(pred, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

        axes[i, 0].imshow(rgb)
        axes[i, 0].set_title(Path(s["image"]).stem, fontsize=9)
        axes[i, 0].axis("off")

        depth_vis = render_depth_colourmap(pred, cmap=cmap)
        axes[i, 1].imshow(depth_vis)
        axes[i, 1].set_title("Depth", fontsize=9)
        axes[i, 1].axis("off")

        if has_gt and s.get("depth_gt"):
            gt_path = s["depth_gt"]
            gt = np.load(gt_path) if gt_path.endswith(".npy") else (
                cv2.imread(gt_path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
            )
            if gt.shape[:2] != pred.shape[:2]:
                gt = cv2.resize(gt, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_NEAREST)
            error = compute_error_map(pred, gt)
            im = axes[i, 2].imshow(error, cmap="hot", vmin=0, vmax=0.3)
            axes[i, 2].set_title("Error", fontsize=9)
            axes[i, 2].axis("off")

    plt.tight_layout()
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved gallery to {output_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Model-size comparison panel
# ---------------------------------------------------------------------------


def plot_model_comparison(
    image_path: str,
    depth_paths: Dict[str, str],
    gt_path: Optional[str] = None,
    cmap: str = "plasma",
    output_path: Optional[str] = None,
) -> None:
    """Compare depth outputs across model sizes for one image.

    Parameters
    ----------
    image_path : str
        Path to the input RGB image.
    depth_paths : Dict[str, str]
        Mapping from model name (e.g. ``"Small"``) to depth map path.
    gt_path : str or None
        Ground-truth depth map path.
    cmap : str
        Colormap.
    output_path : str or None
        Output figure path.
    """
    rgb = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    model_names = list(depth_paths.keys())
    n_models = len(model_names)
    n_rows = n_models
    n_cols = 3 if gt_path else 2

    fig = plt.figure(figsize=(6 * n_cols, 4 * n_rows))
    gs = gridspec.GridSpec(n_rows, n_cols, figure=fig, hspace=0.3, wspace=0.15)

    gt = None
    if gt_path:
        gt = np.load(gt_path) if gt_path.endswith(".npy") else (
            cv2.imread(gt_path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
        )

    for row, name in enumerate(model_names):
        dp = depth_paths[name]
        pred = np.load(dp) if dp.endswith(".npy") else (
            cv2.imread(dp, cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
        )
        if pred.shape[:2] != rgb.shape[:2]:
            pred = cv2.resize(pred, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

        ax0 = fig.add_subplot(gs[row, 0])
        ax0.imshow(rgb)
        ax0.set_title(f"{name} - RGB", fontsize=10)
        ax0.axis("off")

        ax1 = fig.add_subplot(gs[row, 1])
        depth_vis = render_depth_colourmap(pred, cmap=cmap)
        ax1.imshow(depth_vis)
        ax1.set_title(f"{name} - Depth", fontsize=10)
        ax1.axis("off")

        if gt is not None:
            ax2 = fig.add_subplot(gs[row, 2])
            error = compute_error_map(pred, gt)
            im = ax2.imshow(error, cmap="hot", vmin=0, vmax=0.3)
            ax2.set_title(f"{name} - Error", fontsize=10)
            ax2.axis("off")

    fig.suptitle("Model Size Comparison", fontsize=14, fontweight="bold", y=1.01)

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved model comparison to {output_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Depth map gallery visualisation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image_dir", type=str, required=True, help="Directory of RGB images.")
    parser.add_argument("--depth_dir", type=str, required=True, help="Directory of predicted depth maps (.npy).")
    parser.add_argument("--gt_dir", type=str, default=None, help="Directory of ground-truth depths (.npy or .png).")
    parser.add_argument("--output_dir", type=str, default="results/figures", help="Output directory.")
    parser.add_argument("--cmap", type=str, default="plasma", choices=["plasma", "inferno", "viridis", "magma"])
    parser.add_argument("--max_samples", type=int, default=8, help="Maximum gallery rows.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    image_files = sorted(Path(args.image_dir).glob("*"))
    image_files = [f for f in image_files if f.suffix.lower() in {".png", ".jpg", ".jpeg"}]

    samples: List[Dict[str, str]] = []
    for img_path in image_files:
        stem = img_path.stem
        depth_pred = Path(args.depth_dir) / f"{stem}.npy"
        if not depth_pred.exists():
            continue
        entry: Dict[str, str] = {"image": str(img_path), "depth_pred": str(depth_pred)}
        if args.gt_dir:
            gt_npy = Path(args.gt_dir) / f"{stem}.npy"
            gt_png = Path(args.gt_dir) / f"{stem}.png"
            if gt_npy.exists():
                entry["depth_gt"] = str(gt_npy)
            elif gt_png.exists():
                entry["depth_gt"] = str(gt_png)
        samples.append(entry)

    print(f"Found {len(samples)} image-depth pairs.")

    if not samples:
        print("No samples found. Check your directories.")
        return

    # Gallery
    gallery_path = os.path.join(args.output_dir, f"depth_gallery_{args.cmap}.png")
    plot_gallery(samples, cmap=args.cmap, max_samples=args.max_samples, output_path=gallery_path)

    # Individual panels for first few samples
    for sample in samples[:4]:
        stem = Path(sample["image"]).stem
        out = os.path.join(args.output_dir, f"panel_{stem}_{args.cmap}.png")
        rgb = cv2.cvtColor(cv2.imread(sample["image"]), cv2.COLOR_BGR2RGB)
        pred = np.load(sample["depth_pred"])
        gt = None
        if "depth_gt" in sample:
            gp = sample["depth_gt"]
            gt = np.load(gp) if gp.endswith(".npy") else (
                cv2.imread(gp, cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
            )
        plot_single_sample(rgb, pred, gt, title=stem, cmap=args.cmap, output_path=out)

    print("Gallery generation complete.")


if __name__ == "__main__":
    main()
