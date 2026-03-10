"""
Autonomous Driving Integration for Monocular Depth Estimation.

Demonstrates a depth-estimation pipeline for driving scenarios:
  - Obstacle distance estimation from a monocular camera
  - Bird's-eye view (BEV) projection
  - Simple forward-collision warning based on depth thresholds

Author: Ebenezer Tarubinga, PRML Lab, Korea University
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Camera utilities
# ---------------------------------------------------------------------------


def load_intrinsics(config_path: str) -> Dict[str, float]:
    """Load camera intrinsics from a YAML config.

    Parameters
    ----------
    config_path : str
        Path to YAML config containing ``intrinsics`` with fx, fy, cx, cy.

    Returns
    -------
    Dict[str, float]
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    intr = cfg.get("intrinsics", cfg)
    return {k: float(intr[k]) for k in ("fx", "fy", "cx", "cy")}


# ---------------------------------------------------------------------------
# Obstacle detection
# ---------------------------------------------------------------------------


def estimate_obstacle_distances(
    depth_map: np.ndarray,
    n_strips: int = 5,
    road_fraction: float = 0.6,
    min_depth: float = 1.0,
    max_depth: float = 60.0,
) -> List[Dict[str, float]]:
    """Estimate distances to nearest obstacles in vertical strips.

    The image is divided into ``n_strips`` vertical strips.  For each
    strip, the closest valid depth in the lower ``road_fraction`` of
    the image is reported.

    Parameters
    ----------
    depth_map : np.ndarray
        Depth map (H, W) in metres.
    n_strips : int
        Number of vertical strips.
    road_fraction : float
        Fraction of image height (from the bottom) considered as road.
    min_depth, max_depth : float
        Valid depth range.

    Returns
    -------
    List[Dict[str, float]]
        Each dict contains ``strip_idx``, ``centre_x``, ``min_distance``.
    """
    H, W = depth_map.shape
    y_start = int(H * (1.0 - road_fraction))
    road_region = depth_map[y_start:, :]

    results: List[Dict[str, float]] = []
    strip_width = W // n_strips

    for i in range(n_strips):
        x0 = i * strip_width
        x1 = min((i + 1) * strip_width, W)
        strip = road_region[:, x0:x1]
        valid = (strip > min_depth) & (strip < max_depth) & np.isfinite(strip)
        if valid.any():
            min_dist = float(strip[valid].min())
        else:
            min_dist = float("inf")
        results.append({
            "strip_idx": i,
            "centre_x": (x0 + x1) / 2.0,
            "min_distance": min_dist,
        })

    return results


def forward_collision_warning(
    obstacles: List[Dict[str, float]],
    warning_threshold: float = 10.0,
    danger_threshold: float = 5.0,
) -> Dict[str, str]:
    """Simple collision warning based on minimum obstacle distance.

    Parameters
    ----------
    obstacles : List[Dict[str, float]]
        Output of ``estimate_obstacle_distances``.
    warning_threshold : float
        Distance (m) below which a warning is issued.
    danger_threshold : float
        Distance (m) below which a danger alert is issued.

    Returns
    -------
    Dict[str, str]
        ``level`` is one of ``"safe"``, ``"warning"``, ``"danger"``.
        ``message`` is a human-readable string.
    """
    min_dist = min(o["min_distance"] for o in obstacles)
    if min_dist < danger_threshold:
        return {"level": "danger", "message": f"DANGER: obstacle at {min_dist:.1f}m — brake immediately!"}
    elif min_dist < warning_threshold:
        return {"level": "warning", "message": f"WARNING: obstacle at {min_dist:.1f}m — reduce speed."}
    else:
        return {"level": "safe", "message": f"Clear: nearest obstacle at {min_dist:.1f}m."}


# ---------------------------------------------------------------------------
# Bird's-eye view projection
# ---------------------------------------------------------------------------


def depth_to_bev(
    depth_map: np.ndarray,
    intrinsics: Dict[str, float],
    bev_range_x: Tuple[float, float] = (-15.0, 15.0),
    bev_range_z: Tuple[float, float] = (1.0, 50.0),
    bev_resolution: float = 0.1,
    road_fraction: float = 0.7,
) -> np.ndarray:
    """Project a depth map to a top-down bird's-eye view occupancy grid.

    Parameters
    ----------
    depth_map : np.ndarray
        Depth map (H, W) in metres.
    intrinsics : Dict[str, float]
        Camera intrinsics (fx, fy, cx, cy).
    bev_range_x : Tuple[float, float]
        Left/right range in metres.
    bev_range_z : Tuple[float, float]
        Near/far depth range in metres.
    bev_resolution : float
        Grid cell size in metres.
    road_fraction : float
        Fraction of image height (from bottom) to use.

    Returns
    -------
    np.ndarray
        Occupancy grid of shape (H_bev, W_bev) with counts per cell.
    """
    H, W = depth_map.shape
    fx, fy, cx, cy = intrinsics["fx"], intrinsics["fy"], intrinsics["cx"], intrinsics["cy"]

    y_start = int(H * (1.0 - road_fraction))

    # Pixel coordinates
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(y_start, H, dtype=np.float64))
    z = depth_map[y_start:, :]

    valid = np.isfinite(z) & (z > bev_range_z[0]) & (z < bev_range_z[1])
    z_valid = z[valid]
    u_valid = u[valid]

    # Back-project to 3D (camera frame: x-right, y-down, z-forward)
    x_3d = (u_valid - cx) * z_valid / fx

    # BEV grid
    bev_w = int((bev_range_x[1] - bev_range_x[0]) / bev_resolution)
    bev_h = int((bev_range_z[1] - bev_range_z[0]) / bev_resolution)
    bev = np.zeros((bev_h, bev_w), dtype=np.float64)

    # Map to grid indices
    gx = ((x_3d - bev_range_x[0]) / bev_resolution).astype(np.int32)
    gz = ((z_valid - bev_range_z[0]) / bev_resolution).astype(np.int32)

    in_bounds = (gx >= 0) & (gx < bev_w) & (gz >= 0) & (gz < bev_h)
    gx = gx[in_bounds]
    gz = gz[in_bounds]

    np.add.at(bev, (gz, gx), 1.0)

    # Normalise
    if bev.max() > 0:
        bev = bev / bev.max()

    return bev


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------


def visualise_driving_depth(
    image: np.ndarray,
    depth_map: np.ndarray,
    obstacles: List[Dict[str, float]],
    bev: np.ndarray,
    warning: Dict[str, str],
    output_path: str,
) -> None:
    """Generate a multi-panel driving depth visualisation.

    Parameters
    ----------
    image : np.ndarray
        RGB input image (H, W, 3).
    depth_map : np.ndarray
        Depth map (H, W).
    obstacles : List[Dict[str, float]]
        Strip-based obstacle distances.
    bev : np.ndarray
        Bird's-eye view occupancy grid.
    warning : Dict[str, str]
        Collision warning result.
    output_path : str
        Path to save the figure.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # (0,0) Input image with obstacle overlays
    ax = axes[0, 0]
    ax.imshow(image)
    H, W = depth_map.shape
    for obs in obstacles:
        cx_pixel = obs["centre_x"]
        dist = obs["min_distance"]
        colour = "red" if dist < 5 else ("orange" if dist < 10 else "green")
        ax.axvline(cx_pixel, color=colour, alpha=0.3, linewidth=2)
        if np.isfinite(dist):
            ax.text(cx_pixel, H * 0.65, f"{dist:.1f}m", color=colour, fontsize=8,
                    ha="center", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7))
    ax.set_title(f"Input — {warning['message']}")
    ax.axis("off")

    # (0,1) Depth map
    ax = axes[0, 1]
    im = ax.imshow(depth_map, cmap="plasma")
    ax.set_title("Depth Map")
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Depth (m)")

    # (1,0) BEV
    ax = axes[1, 0]
    ax.imshow(bev, cmap="hot", origin="lower", aspect="auto")
    ax.set_title("Bird's-Eye View (top-down)")
    ax.set_xlabel("Lateral (cells)")
    ax.set_ylabel("Forward (cells)")

    # (1,1) Distance histogram
    ax = axes[1, 1]
    dists = [obs["min_distance"] for obs in obstacles if np.isfinite(obs["min_distance"])]
    strips = [obs["strip_idx"] for obs in obstacles if np.isfinite(obs["min_distance"])]
    colours = ["red" if d < 5 else ("orange" if d < 10 else "green") for d in dists]
    ax.bar(strips, dists, color=colours, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Strip Index")
    ax.set_ylabel("Min Distance (m)")
    ax.set_title("Obstacle Distances by Strip")
    ax.axhline(y=5.0, color="red", linestyle="--", linewidth=1, label="Danger (5m)")
    ax.axhline(y=10.0, color="orange", linestyle="--", linewidth=1, label="Warning (10m)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    plt.suptitle("Autonomous Driving — Monocular Depth Integration", fontsize=14, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved driving visualisation -> {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous driving depth estimation integration.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image", type=str, required=True, help="Input RGB image path.")
    parser.add_argument("--depth", type=str, required=True, help="Depth map path (.npy or .png).")
    parser.add_argument("--config", type=str, default="configs/outdoor_driving.yaml",
                        help="Camera config YAML.")
    parser.add_argument("--output", type=str, default="results/figures/driving_integration.png",
                        help="Output figure path.")
    parser.add_argument("--n_strips", type=int, default=7, help="Number of vertical strips.")
    parser.add_argument("--warning_threshold", type=float, default=10.0, help="Warning distance (m).")
    parser.add_argument("--danger_threshold", type=float, default=5.0, help="Danger distance (m).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load image
    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Load depth
    if args.depth.endswith(".npy"):
        depth_map = np.load(args.depth).astype(np.float64)
    else:
        depth_map = cv2.imread(args.depth, cv2.IMREAD_UNCHANGED).astype(np.float64) / 256.0

    # Load intrinsics
    intrinsics = load_intrinsics(args.config)
    print(f"Intrinsics: {intrinsics}")

    # Obstacle detection
    obstacles = estimate_obstacle_distances(depth_map, n_strips=args.n_strips)
    for obs in obstacles:
        print(f"  Strip {obs['strip_idx']}: min distance = {obs['min_distance']:.2f}m")

    # Collision warning
    warning = forward_collision_warning(obstacles, args.warning_threshold, args.danger_threshold)
    print(f"\n  [{warning['level'].upper()}] {warning['message']}")

    # BEV projection
    bev = depth_to_bev(depth_map, intrinsics)
    print(f"\n  BEV grid shape: {bev.shape}")

    # Visualise
    visualise_driving_depth(image, depth_map, obstacles, bev, warning, args.output)


if __name__ == "__main__":
    main()
