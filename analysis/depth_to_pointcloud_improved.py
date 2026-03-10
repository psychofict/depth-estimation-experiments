"""
Improved Depth-to-Point-Cloud Conversion Pipeline.

Converts monocular depth maps to 3D point clouds with:
  - Robust handling of invalid / infinite depth values
  - Configurable depth range filtering
  - Colour mapping from aligned RGB images
  - Statistical outlier removal (SOR)
  - Voxel downsampling for efficient downstream use

Uses Open3D for point cloud operations and saves output as .ply files.

Author: Ebenezer Tarubinga, PRML Lab, Korea University
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
import yaml


# ---------------------------------------------------------------------------
# Camera intrinsics
# ---------------------------------------------------------------------------


def load_intrinsics(intrinsics_path: str) -> Dict[str, float]:
    """Load camera intrinsics from a YAML config file.

    Expected keys: ``fx``, ``fy``, ``cx``, ``cy``.

    Parameters
    ----------
    intrinsics_path : str
        Path to the YAML file.

    Returns
    -------
    Dict[str, float]
        Camera intrinsic parameters.
    """
    with open(intrinsics_path) as f:
        cfg = yaml.safe_load(f)
    intrinsics = cfg.get("intrinsics", cfg)
    required = {"fx", "fy", "cx", "cy"}
    if not required.issubset(intrinsics.keys()):
        raise ValueError(f"Intrinsics file must contain keys: {required}. Got: {set(intrinsics.keys())}")
    return {k: float(intrinsics[k]) for k in required}


def make_intrinsic_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Build a 3x3 camera intrinsic matrix.

    Returns
    -------
    np.ndarray
        Intrinsic matrix of shape (3, 3).
    """
    K = np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return K


# ---------------------------------------------------------------------------
# Depth map preprocessing
# ---------------------------------------------------------------------------


def preprocess_depth(
    depth: np.ndarray,
    min_depth: float = 0.1,
    max_depth: float = 80.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clean a raw depth map and return valid-pixel mask.

    Parameters
    ----------
    depth : np.ndarray
        Raw depth map (H, W) in metres.
    min_depth : float
        Minimum valid depth.
    max_depth : float
        Maximum valid depth.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (cleaned_depth, valid_mask) where invalid pixels are set to 0.
    """
    depth = depth.astype(np.float64).copy()
    valid = np.isfinite(depth) & (depth > min_depth) & (depth < max_depth)

    # Remove isolated noisy pixels via median filter
    depth_median = cv2.medianBlur(depth.astype(np.float32), ksize=5).astype(np.float64)
    deviation = np.abs(depth - depth_median)
    median_dev = np.median(deviation[valid]) if valid.any() else 1.0
    outlier = deviation > 5.0 * (median_dev + 1e-6)
    valid = valid & ~outlier

    depth[~valid] = 0.0
    return depth, valid


# ---------------------------------------------------------------------------
# Back-projection
# ---------------------------------------------------------------------------


def depth_to_points(
    depth: np.ndarray,
    valid_mask: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """Back-project depth pixels to 3D points.

    Parameters
    ----------
    depth : np.ndarray
        Cleaned depth map (H, W) in metres.
    valid_mask : np.ndarray
        Boolean mask of valid pixels (H, W).
    K : np.ndarray
        3x3 intrinsic matrix.

    Returns
    -------
    np.ndarray
        Point array of shape (N, 3).
    """
    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    z = depth[valid_mask]
    x = (u[valid_mask] - cx) * z / fx
    y = (v[valid_mask] - cy) * z / fy

    points = np.stack([x, y, z], axis=1)
    return points


def extract_colours(
    image: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Extract normalised RGB colours for valid pixels.

    Parameters
    ----------
    image : np.ndarray
        RGB image (H, W, 3) with values in [0, 255].
    valid_mask : np.ndarray
        Boolean mask (H, W).

    Returns
    -------
    np.ndarray
        Colour array of shape (N, 3) with values in [0, 1].
    """
    colours = image[valid_mask].astype(np.float64) / 255.0
    return colours


# ---------------------------------------------------------------------------
# Point cloud post-processing
# ---------------------------------------------------------------------------


def statistical_outlier_removal(
    pcd: o3d.geometry.PointCloud,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> o3d.geometry.PointCloud:
    """Remove statistical outliers from a point cloud.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Input point cloud.
    nb_neighbors : int
        Number of neighbours for mean distance estimation.
    std_ratio : float
        Standard-deviation multiplier for inlier threshold.

    Returns
    -------
    o3d.geometry.PointCloud
        Filtered point cloud.
    """
    n_before = len(pcd.points)
    pcd_clean, inlier_idx = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio,
    )
    n_after = len(pcd_clean.points)
    print(f"  Statistical outlier removal: {n_before} -> {n_after} points ({n_before - n_after} removed)")
    return pcd_clean


def voxel_downsample(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float = 0.05,
) -> o3d.geometry.PointCloud:
    """Downsample a point cloud using voxel grid filtering.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Input point cloud.
    voxel_size : float
        Voxel edge length in metres.

    Returns
    -------
    o3d.geometry.PointCloud
        Downsampled point cloud.
    """
    n_before = len(pcd.points)
    pcd_down = pcd.voxel_down_sample(voxel_size=voxel_size)
    n_after = len(pcd_down.points)
    print(f"  Voxel downsampling (size={voxel_size}): {n_before} -> {n_after} points")
    return pcd_down


def estimate_normals(
    pcd: o3d.geometry.PointCloud,
    radius: float = 0.1,
    max_nn: int = 30,
) -> o3d.geometry.PointCloud:
    """Estimate point normals for better visualisation and meshing.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Input point cloud (modified in-place).
    radius : float
        Search radius.
    max_nn : int
        Maximum number of neighbours.

    Returns
    -------
    o3d.geometry.PointCloud
        Point cloud with normals.
    """
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))
    return pcd


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def depth_image_to_pointcloud(
    image_path: str,
    depth_path: str,
    intrinsics: Dict[str, float],
    min_depth: float = 0.1,
    max_depth: float = 80.0,
    voxel_size: float = 0.05,
    sor_neighbors: int = 20,
    sor_std_ratio: float = 2.0,
    compute_normals: bool = True,
) -> o3d.geometry.PointCloud:
    """End-to-end pipeline: image + depth map -> cleaned coloured point cloud.

    Parameters
    ----------
    image_path : str
        Path to the RGB image.
    depth_path : str
        Path to the depth map (.npy or 16-bit .png).
    intrinsics : Dict[str, float]
        Camera intrinsic parameters (fx, fy, cx, cy).
    min_depth, max_depth : float
        Valid depth range in metres.
    voxel_size : float
        Voxel size for downsampling. Set to 0 to skip.
    sor_neighbors : int
        Neighbours for statistical outlier removal.
    sor_std_ratio : float
        Std ratio for SOR.
    compute_normals : bool
        Whether to estimate surface normals.

    Returns
    -------
    o3d.geometry.PointCloud
        Final processed point cloud.
    """
    # Load inputs
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if depth_path.endswith(".npy"):
        depth_raw = np.load(depth_path).astype(np.float64)
    else:
        depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED).astype(np.float64) / 256.0

    # Resize image to match depth if necessary
    if image.shape[:2] != depth_raw.shape[:2]:
        image = cv2.resize(image, (depth_raw.shape[1], depth_raw.shape[0]), interpolation=cv2.INTER_LINEAR)

    print(f"  Depth map shape: {depth_raw.shape}")
    print(f"  Depth range (raw): [{depth_raw[depth_raw > 0].min():.2f}, {depth_raw.max():.2f}]")

    # Preprocess depth
    depth_clean, valid_mask = preprocess_depth(depth_raw, min_depth, max_depth)
    print(f"  Valid pixels: {valid_mask.sum()} / {valid_mask.size} ({100 * valid_mask.mean():.1f}%)")

    # Back-project to 3D
    K = make_intrinsic_matrix(**intrinsics)
    points = depth_to_points(depth_clean, valid_mask, K)
    colours = extract_colours(image, valid_mask)

    # Build Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colours)
    print(f"  Initial point cloud: {len(pcd.points)} points")

    # Post-processing
    pcd = statistical_outlier_removal(pcd, sor_neighbors, sor_std_ratio)

    if voxel_size > 0:
        pcd = voxel_downsample(pcd, voxel_size)

    if compute_normals:
        pcd = estimate_normals(pcd)

    return pcd


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert depth maps to 3D point clouds with improved post-processing.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input_image", type=str, required=True, help="Path to the input RGB image.")
    parser.add_argument("--depth_map", type=str, required=True, help="Path to the depth map (.npy or .png).")
    parser.add_argument("--intrinsics", type=str, required=True, help="Path to camera intrinsics YAML file.")
    parser.add_argument("--output_path", type=str, required=True, help="Output .ply file path.")
    parser.add_argument("--min_depth", type=float, default=0.1, help="Minimum valid depth (metres).")
    parser.add_argument("--max_depth", type=float, default=80.0, help="Maximum valid depth (metres).")
    parser.add_argument("--voxel_size", type=float, default=0.05, help="Voxel size for downsampling (0 to disable).")
    parser.add_argument("--sor_neighbors", type=int, default=20, help="Neighbours for SOR.")
    parser.add_argument("--sor_std", type=float, default=2.0, help="Std ratio for SOR.")
    parser.add_argument("--no_normals", action="store_true", help="Skip normal estimation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    intrinsics = load_intrinsics(args.intrinsics)
    print(f"Camera intrinsics: {intrinsics}")

    pcd = depth_image_to_pointcloud(
        image_path=args.input_image,
        depth_path=args.depth_map,
        intrinsics=intrinsics,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        voxel_size=args.voxel_size,
        sor_neighbors=args.sor_neighbors,
        sor_std_ratio=args.sor_std,
        compute_normals=not args.no_normals,
    )

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    o3d.io.write_point_cloud(args.output_path, pcd)
    print(f"\nSaved point cloud ({len(pcd.points)} points) to {args.output_path}")


if __name__ == "__main__":
    main()
