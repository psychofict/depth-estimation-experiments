"""
Point Cloud Viewer and Screenshot Generator.

Loads .ply point clouds, creates Open3D visualisations, captures
screenshots from multiple viewpoints, and generates before/after
comparisons for outlier removal.

Author: Ebenezer Tarubinga, PRML Lab, Korea University
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d


# ---------------------------------------------------------------------------
# Viewpoint presets
# ---------------------------------------------------------------------------

VIEWPOINT_PRESETS: Dict[str, Dict[str, np.ndarray]] = {
    "front": {
        "eye": np.array([0.0, 0.0, -5.0]),
        "lookat": np.array([0.0, 0.0, 10.0]),
        "up": np.array([0.0, -1.0, 0.0]),
    },
    "top_down": {
        "eye": np.array([0.0, -15.0, 20.0]),
        "lookat": np.array([0.0, 0.0, 20.0]),
        "up": np.array([0.0, 0.0, 1.0]),
    },
    "side_left": {
        "eye": np.array([-10.0, -3.0, 10.0]),
        "lookat": np.array([0.0, 0.0, 10.0]),
        "up": np.array([0.0, -1.0, 0.0]),
    },
    "side_right": {
        "eye": np.array([10.0, -3.0, 10.0]),
        "lookat": np.array([0.0, 0.0, 10.0]),
        "up": np.array([0.0, -1.0, 0.0]),
    },
    "oblique": {
        "eye": np.array([8.0, -8.0, 5.0]),
        "lookat": np.array([0.0, 0.0, 15.0]),
        "up": np.array([0.0, -1.0, 0.0]),
    },
}


# ---------------------------------------------------------------------------
# Point cloud loading and info
# ---------------------------------------------------------------------------


def load_pointcloud(path: str) -> o3d.geometry.PointCloud:
    """Load a point cloud from a .ply or .pcd file.

    Parameters
    ----------
    path : str
        Path to the point cloud file.

    Returns
    -------
    o3d.geometry.PointCloud
        Loaded point cloud.
    """
    pcd = o3d.io.read_point_cloud(path)
    if len(pcd.points) == 0:
        raise ValueError(f"Empty point cloud: {path}")
    return pcd


def print_pointcloud_info(pcd: o3d.geometry.PointCloud, label: str = "") -> None:
    """Print summary information about a point cloud."""
    points = np.asarray(pcd.points)
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}Points:  {len(points)}")
    print(f"{prefix}Bounds:  min={points.min(axis=0)}, max={points.max(axis=0)}")
    print(f"{prefix}Centre:  {points.mean(axis=0)}")
    has_colours = pcd.has_colors()
    has_normals = pcd.has_normals()
    print(f"{prefix}Colours: {has_colours}  |  Normals: {has_normals}")


# ---------------------------------------------------------------------------
# Outlier removal for comparison
# ---------------------------------------------------------------------------


def apply_statistical_outlier_removal(
    pcd: o3d.geometry.PointCloud,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> Tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud]:
    """Apply SOR and return clean cloud + outlier cloud.

    Returns
    -------
    Tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud]
        (inlier_cloud, outlier_cloud)
    """
    cl, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    outlier_cloud = pcd.select_by_index(ind, invert=True)
    # Colour outliers red for visualisation
    outlier_cloud.paint_uniform_color([1.0, 0.0, 0.0])
    return cl, outlier_cloud


def apply_radius_outlier_removal(
    pcd: o3d.geometry.PointCloud,
    nb_points: int = 16,
    radius: float = 0.5,
) -> Tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud]:
    """Apply radius-based outlier removal.

    Returns
    -------
    Tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud]
        (inlier_cloud, outlier_cloud)
    """
    cl, ind = pcd.remove_radius_outlier(nb_points=nb_points, radius=radius)
    outlier_cloud = pcd.select_by_index(ind, invert=True)
    outlier_cloud.paint_uniform_color([1.0, 0.0, 0.0])
    return cl, outlier_cloud


# ---------------------------------------------------------------------------
# Off-screen rendering
# ---------------------------------------------------------------------------


def setup_offscreen_renderer(
    width: int = 1920,
    height: int = 1080,
) -> o3d.visualization.rendering.OffscreenRenderer:
    """Create an Open3D offscreen renderer.

    Parameters
    ----------
    width, height : int
        Image dimensions in pixels.

    Returns
    -------
    o3d.visualization.rendering.OffscreenRenderer
    """
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])
    return renderer


def capture_screenshot(
    renderer: o3d.visualization.rendering.OffscreenRenderer,
    pcd: o3d.geometry.PointCloud,
    viewpoint: Dict[str, np.ndarray],
    material: Optional[o3d.visualization.rendering.MaterialRecord] = None,
) -> np.ndarray:
    """Render a point cloud from a given viewpoint and return the image.

    Parameters
    ----------
    renderer : OffscreenRenderer
    pcd : o3d.geometry.PointCloud
    viewpoint : Dict[str, np.ndarray]
        Must contain ``eye``, ``lookat``, ``up``.
    material : MaterialRecord or None

    Returns
    -------
    np.ndarray
        Rendered image (H, W, 3) uint8.
    """
    if material is None:
        material = o3d.visualization.rendering.MaterialRecord()
        material.shader = "defaultUnlit"
        material.point_size = 2.0

    renderer.scene.clear_geometry()
    renderer.scene.add_geometry("pointcloud", pcd, material)
    renderer.setup_camera(60.0, pcd.get_axis_aligned_bounding_box(), pcd.get_center())
    renderer.scene.camera.look_at(
        viewpoint["lookat"],
        viewpoint["eye"],
        viewpoint["up"],
    )

    img = renderer.render_to_image()
    return np.asarray(img)


def capture_multi_view(
    pcd: o3d.geometry.PointCloud,
    output_dir: str,
    prefix: str = "view",
    viewpoints: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    width: int = 1920,
    height: int = 1080,
) -> List[str]:
    """Capture screenshots from multiple viewpoints.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
    output_dir : str
    prefix : str
    viewpoints : dict or None
        If None, uses ``VIEWPOINT_PRESETS``.
    width, height : int

    Returns
    -------
    List[str]
        Paths to saved images.
    """
    if viewpoints is None:
        viewpoints = VIEWPOINT_PRESETS

    os.makedirs(output_dir, exist_ok=True)
    renderer = setup_offscreen_renderer(width, height)
    saved: List[str] = []

    for name, vp in viewpoints.items():
        img = capture_screenshot(renderer, pcd, vp)
        out_path = os.path.join(output_dir, f"{prefix}_{name}.png")
        o3d.io.write_image(out_path, o3d.geometry.Image(img))
        saved.append(out_path)
        print(f"  Saved {name} view -> {out_path}")

    return saved


# ---------------------------------------------------------------------------
# Before / after comparison
# ---------------------------------------------------------------------------


def generate_before_after(
    pcd_raw: o3d.geometry.PointCloud,
    pcd_clean: o3d.geometry.PointCloud,
    output_path: str,
    viewpoint_name: str = "front",
    width: int = 960,
    height: int = 540,
) -> None:
    """Generate a side-by-side before/after outlier removal image.

    Parameters
    ----------
    pcd_raw : o3d.geometry.PointCloud
        Point cloud before filtering.
    pcd_clean : o3d.geometry.PointCloud
        Point cloud after filtering.
    output_path : str
        Path to save the comparison image.
    viewpoint_name : str
        Which preset viewpoint to use.
    width, height : int
        Per-panel dimensions.
    """
    vp = VIEWPOINT_PRESETS.get(viewpoint_name, VIEWPOINT_PRESETS["front"])
    renderer = setup_offscreen_renderer(width, height)

    img_before = capture_screenshot(renderer, pcd_raw, vp)
    img_after = capture_screenshot(renderer, pcd_clean, vp)

    # Concatenate side by side
    combined = np.concatenate([img_before, img_after], axis=1)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    o3d.io.write_image(output_path, o3d.geometry.Image(combined))
    print(f"  Before/after comparison saved to {output_path}")


# ---------------------------------------------------------------------------
# Interactive viewer (optional, requires display)
# ---------------------------------------------------------------------------


def launch_interactive_viewer(
    pcd: o3d.geometry.PointCloud,
    window_name: str = "Point Cloud Viewer",
    point_size: float = 2.0,
) -> None:
    """Launch an interactive Open3D viewer window.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
    window_name : str
    point_size : float
    """
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name, width=1280, height=720)
    vis.add_geometry(pcd)

    render_opt = vis.get_render_option()
    render_opt.point_size = point_size
    render_opt.background_color = np.array([0.1, 0.1, 0.1])
    render_opt.show_coordinate_frame = True

    vis.run()
    vis.destroy_window()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Point cloud viewer with multi-viewpoint screenshots.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=str, required=True, help="Path to .ply point cloud file.")
    parser.add_argument("--output_dir", type=str, default="results/figures/pointclouds", help="Screenshot output directory.")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive viewer.")
    parser.add_argument("--compare_outlier_removal", action="store_true", help="Generate before/after SOR comparison.")
    parser.add_argument("--sor_neighbors", type=int, default=20, help="SOR neighbour count.")
    parser.add_argument("--sor_std", type=float, default=2.0, help="SOR std ratio.")
    parser.add_argument("--width", type=int, default=1920, help="Screenshot width.")
    parser.add_argument("--height", type=int, default=1080, help="Screenshot height.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    pcd = load_pointcloud(args.input)
    stem = Path(args.input).stem
    print_pointcloud_info(pcd, label=stem)

    # Multi-view screenshots
    print("\nCapturing multi-view screenshots...")
    capture_multi_view(pcd, args.output_dir, prefix=stem, width=args.width, height=args.height)

    # Before / after outlier removal
    if args.compare_outlier_removal:
        print("\nGenerating outlier removal comparison...")
        pcd_clean, pcd_outliers = apply_statistical_outlier_removal(pcd, args.sor_neighbors, args.sor_std)
        print_pointcloud_info(pcd_clean, label="cleaned")
        print(f"  Outliers removed: {len(pcd.points) - len(pcd_clean.points)}")

        comparison_path = os.path.join(args.output_dir, f"{stem}_before_after_sor.png")
        generate_before_after(pcd, pcd_clean, comparison_path, width=args.width // 2, height=args.height // 2)

        # Save cleaned screenshots too
        capture_multi_view(pcd_clean, args.output_dir, prefix=f"{stem}_clean", width=args.width, height=args.height)

    # Interactive viewer
    if args.interactive:
        print("\nLaunching interactive viewer...")
        launch_interactive_viewer(pcd)

    print("\nDone.")


if __name__ == "__main__":
    main()
