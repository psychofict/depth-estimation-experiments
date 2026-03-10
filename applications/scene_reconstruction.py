"""
Multi-View Scene Reconstruction via TSDF Volume Integration.

Builds a 3D scene mesh from multiple depth maps using Open3D's
TSDF volume integration pipeline. Supports:
  - Sequential frame integration with camera poses
  - Marching-cubes mesh extraction
  - Optional colour integration from RGB frames

Author: Ebenezer Tarubinga, PRML Lab, Korea University
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
import yaml


# ---------------------------------------------------------------------------
# Camera utilities
# ---------------------------------------------------------------------------


def load_intrinsic_matrix(config_path: str) -> o3d.camera.PinholeCameraIntrinsic:
    """Load camera intrinsics from YAML and return an Open3D intrinsic object.

    Parameters
    ----------
    config_path : str
        YAML config with ``intrinsics`` (fx, fy, cx, cy) and
        ``image_size`` (width, height).

    Returns
    -------
    o3d.camera.PinholeCameraIntrinsic
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    intr = cfg.get("intrinsics", cfg)
    size = cfg.get("image_size", {"width": 640, "height": 480})
    return o3d.camera.PinholeCameraIntrinsic(
        width=int(size["width"]),
        height=int(size["height"]),
        fx=float(intr["fx"]),
        fy=float(intr["fy"]),
        cx=float(intr["cx"]),
        cy=float(intr["cy"]),
    )


def load_poses(poses_path: str) -> List[np.ndarray]:
    """Load camera-to-world 4x4 poses from a JSON file.

    Expected format: a JSON list of 4x4 matrices (list of lists).

    Parameters
    ----------
    poses_path : str
        Path to the poses JSON file.

    Returns
    -------
    List[np.ndarray]
        List of 4x4 camera-to-world transformation matrices.
    """
    with open(poses_path) as f:
        raw = json.load(f)
    poses = [np.array(p, dtype=np.float64).reshape(4, 4) for p in raw]
    return poses


# ---------------------------------------------------------------------------
# Frame loading
# ---------------------------------------------------------------------------


def load_rgbd_frame(
    colour_path: str,
    depth_path: str,
    depth_scale: float = 1000.0,
    depth_trunc: float = 5.0,
) -> o3d.geometry.RGBDImage:
    """Load an RGBD frame from disk.

    Parameters
    ----------
    colour_path : str
        Path to the RGB image.
    depth_path : str
        Path to the depth image (16-bit PNG, in millimetres by default)
        or a .npy file (in metres).
    depth_scale : float
        Divisor to convert raw depth to metres (e.g. 1000 for mm -> m).
        Ignored when loading .npy files (assumed already in metres).
    depth_trunc : float
        Maximum depth in metres; farther points are discarded.

    Returns
    -------
    o3d.geometry.RGBDImage
    """
    colour = o3d.io.read_image(colour_path)

    if depth_path.endswith(".npy"):
        depth_np = np.load(depth_path).astype(np.float32)
        # Convert metres to the raw integer scale expected by create_from_color_and_depth
        depth_np_int = (depth_np * depth_scale).astype(np.uint16)
        depth = o3d.geometry.Image(depth_np_int)
    else:
        depth = o3d.io.read_image(depth_path)

    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        colour,
        depth,
        depth_scale=depth_scale,
        depth_trunc=depth_trunc,
        convert_rgb_to_intensity=False,
    )
    return rgbd


# ---------------------------------------------------------------------------
# TSDF volume integration
# ---------------------------------------------------------------------------


def create_tsdf_volume(
    voxel_length: float = 0.02,
    sdf_trunc: float = 0.06,
    colour_type: o3d.pipelines.integration.TSDFVolumeColorType = o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
) -> o3d.pipelines.integration.ScalableTSDFVolume:
    """Create an Open3D scalable TSDF volume.

    Parameters
    ----------
    voxel_length : float
        Voxel side length in metres.
    sdf_trunc : float
        Truncation distance for the SDF.
    colour_type : TSDFVolumeColorType
        Type of colour integration.

    Returns
    -------
    o3d.pipelines.integration.ScalableTSDFVolume
    """
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=colour_type,
    )
    return volume


def integrate_frames(
    volume: o3d.pipelines.integration.ScalableTSDFVolume,
    colour_paths: List[str],
    depth_paths: List[str],
    poses: List[np.ndarray],
    intrinsic: o3d.camera.PinholeCameraIntrinsic,
    depth_scale: float = 1000.0,
    depth_trunc: float = 5.0,
) -> o3d.pipelines.integration.ScalableTSDFVolume:
    """Integrate a sequence of RGBD frames into the TSDF volume.

    Parameters
    ----------
    volume : ScalableTSDFVolume
        TSDF volume to integrate into.
    colour_paths, depth_paths : List[str]
        Paths to colour and depth frames (same length).
    poses : List[np.ndarray]
        Camera-to-world poses (4x4) for each frame.
    intrinsic : PinholeCameraIntrinsic
        Camera intrinsics.
    depth_scale, depth_trunc : float
        Depth loading parameters.

    Returns
    -------
    ScalableTSDFVolume
        Updated volume.
    """
    n_frames = len(colour_paths)
    assert len(depth_paths) == n_frames and len(poses) == n_frames, (
        f"Frame count mismatch: {n_frames} colours, {len(depth_paths)} depths, {len(poses)} poses."
    )

    for i in range(n_frames):
        print(f"  Integrating frame {i + 1}/{n_frames}...", end="\r")
        rgbd = load_rgbd_frame(colour_paths[i], depth_paths[i], depth_scale, depth_trunc)
        # Open3D expects world-to-camera (extrinsic), so we invert the cam-to-world pose
        extrinsic = np.linalg.inv(poses[i])
        volume.integrate(rgbd, intrinsic, extrinsic)

    print(f"  Integrated {n_frames} frames.           ")
    return volume


# ---------------------------------------------------------------------------
# Mesh extraction
# ---------------------------------------------------------------------------


def extract_mesh(
    volume: o3d.pipelines.integration.ScalableTSDFVolume,
) -> o3d.geometry.TriangleMesh:
    """Extract a triangle mesh from the TSDF volume via marching cubes.

    Returns
    -------
    o3d.geometry.TriangleMesh
    """
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    return mesh


def extract_pointcloud(
    volume: o3d.pipelines.integration.ScalableTSDFVolume,
) -> o3d.geometry.PointCloud:
    """Extract a point cloud from the TSDF volume.

    Returns
    -------
    o3d.geometry.PointCloud
    """
    return volume.extract_point_cloud()


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------


def clean_mesh(
    mesh: o3d.geometry.TriangleMesh,
    min_cluster_triangles: int = 100,
) -> o3d.geometry.TriangleMesh:
    """Remove small disconnected components from the mesh.

    Parameters
    ----------
    mesh : o3d.geometry.TriangleMesh
    min_cluster_triangles : int
        Minimum number of triangles for a cluster to be retained.

    Returns
    -------
    o3d.geometry.TriangleMesh
        Cleaned mesh.
    """
    triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)

    # Keep only clusters larger than threshold
    triangles_to_remove = cluster_n_triangles[triangle_clusters] < min_cluster_triangles
    mesh.remove_triangles_by_mask(triangles_to_remove)
    mesh.remove_unreferenced_vertices()

    print(f"  Mesh cleaning: removed {triangles_to_remove.sum()} small-cluster triangles.")
    return mesh


def simplify_mesh(
    mesh: o3d.geometry.TriangleMesh,
    target_triangles: int = 100000,
) -> o3d.geometry.TriangleMesh:
    """Simplify mesh via quadric decimation.

    Parameters
    ----------
    mesh : o3d.geometry.TriangleMesh
    target_triangles : int
        Target number of triangles.

    Returns
    -------
    o3d.geometry.TriangleMesh
    """
    n_before = len(mesh.triangles)
    if n_before <= target_triangles:
        return mesh
    mesh_simplified = mesh.simplify_quadric_decimation(target_number_of_triangles=target_triangles)
    mesh_simplified.compute_vertex_normals()
    print(f"  Simplified mesh: {n_before} -> {len(mesh_simplified.triangles)} triangles.")
    return mesh_simplified


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def discover_frames(
    data_dir: str,
) -> Tuple[List[str], List[str]]:
    """Discover colour and depth frame pairs in a directory.

    Expects ``colour/`` and ``depth/`` subdirectories with matching filenames.

    Returns
    -------
    Tuple[List[str], List[str]]
        (colour_paths, depth_paths) sorted by filename.
    """
    colour_dir = Path(data_dir) / "colour"
    if not colour_dir.exists():
        colour_dir = Path(data_dir) / "color"
    depth_dir = Path(data_dir) / "depth"

    colour_files = sorted(colour_dir.glob("*"))
    colour_files = [f for f in colour_files if f.suffix.lower() in {".png", ".jpg", ".jpeg"}]

    colour_paths, depth_paths = [], []
    for cf in colour_files:
        stem = cf.stem
        dp_npy = depth_dir / f"{stem}.npy"
        dp_png = depth_dir / f"{stem}.png"
        if dp_npy.exists():
            depth_paths.append(str(dp_npy))
            colour_paths.append(str(cf))
        elif dp_png.exists():
            depth_paths.append(str(dp_png))
            colour_paths.append(str(cf))

    return colour_paths, depth_paths


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-view scene reconstruction via TSDF volume integration.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory with colour/ and depth/ subdirectories.")
    parser.add_argument("--poses", type=str, required=True,
                        help="JSON file with camera-to-world 4x4 poses.")
    parser.add_argument("--config", type=str, required=True,
                        help="Camera intrinsics YAML config.")
    parser.add_argument("--output_mesh", type=str, default="results/reconstruction.ply",
                        help="Output mesh path (.ply).")
    parser.add_argument("--output_pcd", type=str, default=None,
                        help="Optional output point cloud path (.ply).")
    parser.add_argument("--voxel_length", type=float, default=0.02, help="TSDF voxel size (m).")
    parser.add_argument("--sdf_trunc", type=float, default=0.06, help="TSDF truncation distance (m).")
    parser.add_argument("--depth_scale", type=float, default=1000.0, help="Depth scale factor (raw -> m).")
    parser.add_argument("--depth_trunc", type=float, default=5.0, help="Max depth (m).")
    parser.add_argument("--simplify", type=int, default=0,
                        help="Target triangle count for simplification (0 = no simplification).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load data
    intrinsic = load_intrinsic_matrix(args.config)
    poses = load_poses(args.poses)
    colour_paths, depth_paths = discover_frames(args.data_dir)

    n_frames = min(len(colour_paths), len(poses))
    colour_paths = colour_paths[:n_frames]
    depth_paths = depth_paths[:n_frames]
    poses = poses[:n_frames]
    print(f"Found {n_frames} frames for reconstruction.")

    # TSDF integration
    volume = create_tsdf_volume(args.voxel_length, args.sdf_trunc)
    volume = integrate_frames(volume, colour_paths, depth_paths, poses, intrinsic,
                              args.depth_scale, args.depth_trunc)

    # Extract mesh
    print("Extracting mesh...")
    mesh = extract_mesh(volume)
    print(f"  Raw mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles.")
    mesh = clean_mesh(mesh)

    if args.simplify > 0:
        mesh = simplify_mesh(mesh, target_triangles=args.simplify)

    os.makedirs(os.path.dirname(args.output_mesh) or ".", exist_ok=True)
    o3d.io.write_triangle_mesh(args.output_mesh, mesh)
    print(f"Saved mesh -> {args.output_mesh}")

    # Optional point cloud
    if args.output_pcd:
        pcd = extract_pointcloud(volume)
        os.makedirs(os.path.dirname(args.output_pcd) or ".", exist_ok=True)
        o3d.io.write_point_cloud(args.output_pcd, pcd)
        print(f"Saved point cloud -> {args.output_pcd}")

    print("Reconstruction complete.")


if __name__ == "__main__":
    main()
