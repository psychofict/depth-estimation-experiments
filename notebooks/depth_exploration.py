"""
Depth Estimation Exploration — Notebook-Style Script.

This script is structured for interactive exploration (e.g., in VS Code
with cell markers or via Jupyter with ``jupytext``).  Each section is
separated by ``# %%`` cell markers.

Author: Ebenezer Tarubinga, PRML Lab, Korea University
"""

# %% [markdown]
# # Depth Anything V2 — Interactive Exploration
#
# Quick exploration of Depth Anything V2 predictions on sample images.
# We will:
# 1. Load a model and run inference on a single image
# 2. Visualise the depth map with multiple colormaps
# 3. Inspect depth statistics and distributions
# 4. Compare model sizes on the same image
# 5. Generate a simple point cloud

# %%
# Imports
import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

# Add the repo root to path for local imports
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# %%
# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
SAMPLE_IMAGE = REPO_ROOT / "samples" / "example_driving.jpg"  # change to your image

print(f"Device: {DEVICE}")
print(f"Checkpoint dir: {CHECKPOINT_DIR}")
print(f"Sample image: {SAMPLE_IMAGE}")

# %%
# Helper: load and preprocess an image for Depth Anything V2

def preprocess_image(
    image_path: str,
    target_size: tuple[int, int] = (518, 518),
) -> tuple[np.ndarray, torch.Tensor]:
    """Load image, return (original_rgb, preprocessed_tensor)."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize for model
    img_resized = cv2.resize(img_rgb, (target_size[1], target_size[0]))
    img_norm = img_resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_norm = (img_norm - mean) / std
    tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).float()
    return img_rgb, tensor.to(DEVICE)

# %%
# Load the model

def load_depth_anything_v2(size: str = "small") -> torch.nn.Module:
    """Load a Depth Anything V2 model."""
    from depth_anything_v2.dpt import DepthAnythingV2

    configs = {
        "small": {"encoder": "vits", "features": 64, "checkpoint": "depth_anything_v2_vits.pth"},
        "base":  {"encoder": "vitb", "features": 128, "checkpoint": "depth_anything_v2_vitb.pth"},
        "large": {"encoder": "vitl", "features": 256, "checkpoint": "depth_anything_v2_vitl.pth"},
    }
    cfg = configs[size]
    model = DepthAnythingV2(encoder=cfg["encoder"], features=cfg["features"])
    ckpt = torch.load(CHECKPOINT_DIR / cfg["checkpoint"], map_location="cpu")
    model.load_state_dict(ckpt)
    return model.to(DEVICE).eval()


print("Loading model... (change size as needed)")
# model = load_depth_anything_v2("small")  # uncomment when checkpoints available

# %%
# Run inference on sample image

def predict_depth(model: torch.nn.Module, tensor: torch.Tensor) -> np.ndarray:
    """Run depth prediction and return numpy array."""
    with torch.no_grad():
        pred = model(tensor)
    return pred.squeeze().cpu().numpy()


# img_rgb, img_tensor = preprocess_image(SAMPLE_IMAGE)
# depth_pred = predict_depth(model, img_tensor)
# print(f"Depth shape: {depth_pred.shape}")
# print(f"Depth range: [{depth_pred.min():.3f}, {depth_pred.max():.3f}]")

# %%
# Visualise with multiple colormaps
# (Using synthetic data for demonstration when model is not loaded)

np.random.seed(42)
H, W = 480, 640
img_rgb_demo = np.random.randint(0, 255, (H, W, 3), dtype=np.uint8)
depth_demo = np.clip(np.random.exponential(scale=10.0, size=(H, W)), 0.1, 80.0).astype(np.float32)

cmaps = ["plasma", "inferno", "viridis", "magma"]
fig, axes = plt.subplots(1, len(cmaps), figsize=(20, 4))
for ax, cmap in zip(axes, cmaps):
    ax.imshow(depth_demo, cmap=cmap)
    ax.set_title(cmap, fontsize=12)
    ax.axis("off")
plt.suptitle("Depth Map — Colormap Comparison", fontsize=14)
plt.tight_layout()
plt.savefig(str(REPO_ROOT / "results" / "figures" / "colormap_comparison.png"), dpi=120, bbox_inches="tight")
plt.show()
print("Saved colormap comparison.")

# %%
# Depth statistics

def print_depth_stats(depth: np.ndarray, name: str = "depth") -> None:
    """Print summary statistics for a depth map."""
    valid = depth[np.isfinite(depth) & (depth > 0)]
    print(f"--- {name} ---")
    print(f"  Shape:   {depth.shape}")
    print(f"  Valid:   {valid.size} / {depth.size} ({100 * valid.size / depth.size:.1f}%)")
    print(f"  Min:     {valid.min():.4f}")
    print(f"  Max:     {valid.max():.4f}")
    print(f"  Mean:    {valid.mean():.4f}")
    print(f"  Median:  {np.median(valid):.4f}")
    print(f"  Std:     {valid.std():.4f}")

print_depth_stats(depth_demo, "demo_depth")

# %%
# Depth histogram

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].hist(depth_demo.ravel(), bins=100, color="steelblue", alpha=0.7, density=True)
axes[0].set_xlabel("Depth (m)")
axes[0].set_ylabel("Density")
axes[0].set_title("Depth Distribution")
axes[0].axvline(np.median(depth_demo), color="red", linestyle="--", label=f"Median: {np.median(depth_demo):.1f}m")
axes[0].legend()

axes[1].hist(np.log10(depth_demo.ravel() + 1e-3), bins=100, color="darkorange", alpha=0.7, density=True)
axes[1].set_xlabel("log10(Depth)")
axes[1].set_ylabel("Density")
axes[1].set_title("Log-Depth Distribution")

plt.tight_layout()
plt.savefig(str(REPO_ROOT / "results" / "figures" / "depth_histogram.png"), dpi=120, bbox_inches="tight")
plt.show()

# %%
# Horizontal and vertical depth profiles

mid_row = H // 2
mid_col = W // 2

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].plot(depth_demo[mid_row, :], color="steelblue", linewidth=1)
axes[0].set_xlabel("Pixel (horizontal)")
axes[0].set_ylabel("Depth (m)")
axes[0].set_title(f"Horizontal Depth Profile (row={mid_row})")
axes[0].grid(True, alpha=0.3)

axes[1].plot(depth_demo[:, mid_col], color="darkorange", linewidth=1)
axes[1].set_xlabel("Pixel (vertical)")
axes[1].set_ylabel("Depth (m)")
axes[1].set_title(f"Vertical Depth Profile (col={mid_col})")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(str(REPO_ROOT / "results" / "figures" / "depth_profiles.png"), dpi=120, bbox_inches="tight")
plt.show()

# %%
# Simple point cloud from depth (no Open3D needed for preview)

fx, fy, cx, cy = 721.5, 721.5, 320.0, 240.0
u_grid, v_grid = np.meshgrid(np.arange(W), np.arange(H))

# Subsample for quick visualisation
step = 4
z = depth_demo[::step, ::step]
u_sub = u_grid[::step, ::step]
v_sub = v_grid[::step, ::step]

x_3d = (u_sub - cx) * z / fx
y_3d = (v_sub - cy) * z / fy

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")
# Colour by depth
colours = plt.cm.plasma(z.ravel() / z.max())
ax.scatter(x_3d.ravel(), z.ravel(), -y_3d.ravel(), c=colours, s=0.5, alpha=0.5)
ax.set_xlabel("X (m)")
ax.set_ylabel("Z (m)")
ax.set_zlabel("-Y (m)")
ax.set_title("Point Cloud Preview (subsampled)")
plt.tight_layout()
plt.savefig(str(REPO_ROOT / "results" / "figures" / "pointcloud_preview.png"), dpi=120, bbox_inches="tight")
plt.show()

# %%
# Model size comparison (placeholder for when models are available)

model_sizes = ["Small", "Base", "Large", "Giant"]
abs_rel_values = [0.082, 0.068, 0.056, 0.047]
fps_values = [42, 28, 14, 6]
params_M = [24.8, 97.5, 335.3, 1012.0]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].bar(model_sizes, abs_rel_values, color=["#4c72b0", "#55a868", "#c44e52", "#8172b2"])
axes[0].set_ylabel("AbsRel (lower is better)")
axes[0].set_title("Accuracy by Model Size")
axes[0].grid(True, axis="y", alpha=0.3)

axes[1].bar(model_sizes, fps_values, color=["#4c72b0", "#55a868", "#c44e52", "#8172b2"])
axes[1].set_ylabel("FPS")
axes[1].set_title("Inference Speed by Model Size")
axes[1].grid(True, axis="y", alpha=0.3)

axes[2].scatter(fps_values, abs_rel_values, s=np.array(params_M) / 3, c=range(4), cmap="viridis",
                edgecolors="black", linewidth=1, zorder=5)
for i, name in enumerate(model_sizes):
    axes[2].annotate(name, (fps_values[i], abs_rel_values[i]),
                     textcoords="offset points", xytext=(8, 5), fontsize=9)
axes[2].set_xlabel("FPS")
axes[2].set_ylabel("AbsRel")
axes[2].set_title("Speed-Accuracy Trade-off (bubble size = params)")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(str(REPO_ROOT / "results" / "figures" / "model_comparison_notebook.png"), dpi=120, bbox_inches="tight")
plt.show()

# %%
# Summary

print("\n=== Exploration Summary ===")
print(f"Colormaps compared: {cmaps}")
print(f"Depth range (demo): [{depth_demo.min():.2f}, {depth_demo.max():.2f}]m")
print(f"Point cloud points: {x_3d.size}")
print("Next steps:")
print("  1. Run full benchmark: python evaluation/depth_quality_benchmark.py")
print("  2. Generate gallery: python visualizations/depth_map_gallery.py")
print("  3. Point cloud export: python evaluation/depth_to_pointcloud_improved.py")
print("Done.")
