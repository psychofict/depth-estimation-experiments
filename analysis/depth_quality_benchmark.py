"""
Depth Quality Benchmark for Depth Anything V2.

Loads Depth Anything V2 models (Small / Base / Large / Giant), runs inference
on a benchmark dataset, computes standard depth-estimation metrics, stratifies
results by scene type, and saves the output as CSV.

Author: Ebenezer Tarubinga, PRML Lab, Korea University
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

MODEL_CONFIGS: Dict[str, Dict] = {
    "small": {"encoder": "vits", "checkpoint": "depth_anything_v2_vits.pth", "features": 64},
    "base": {"encoder": "vitb", "checkpoint": "depth_anything_v2_vitb.pth", "features": 128},
    "large": {"encoder": "vitl", "checkpoint": "depth_anything_v2_vitl.pth", "features": 256},
    "giant": {"encoder": "vitg", "checkpoint": "depth_anything_v2_vitg.pth", "features": 384},
}

SCENE_TYPES = ["indoor", "outdoor_urban", "outdoor_nature", "driving"]

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def compute_depth_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    min_depth: float = 1e-3,
    max_depth: float = 80.0,
) -> Dict[str, float]:
    """Compute standard monocular depth estimation metrics.

    Parameters
    ----------
    pred : np.ndarray
        Predicted depth map (H, W).
    gt : np.ndarray
        Ground-truth depth map (H, W).
    min_depth : float
        Minimum valid depth value.
    max_depth : float
        Maximum valid depth value.

    Returns
    -------
    Dict[str, float]
        Dictionary of metric names to values.
    """
    valid_mask = (gt > min_depth) & (gt < max_depth)
    pred_valid = pred[valid_mask]
    gt_valid = gt[valid_mask]

    if pred_valid.size == 0:
        return {k: float("nan") for k in ["abs_rel", "sq_rel", "rmse", "rmse_log", "d1", "d2", "d3"]}

    # Align predicted scale using median scaling
    scale = np.median(gt_valid) / (np.median(pred_valid) + 1e-8)
    pred_valid = pred_valid * scale

    # Clip predictions to valid range
    pred_valid = np.clip(pred_valid, min_depth, max_depth)

    # Absolute relative error
    abs_rel = np.mean(np.abs(pred_valid - gt_valid) / gt_valid)

    # Squared relative error
    sq_rel = np.mean(((pred_valid - gt_valid) ** 2) / gt_valid)

    # Root mean squared error
    rmse = np.sqrt(np.mean((pred_valid - gt_valid) ** 2))

    # Root mean squared log error
    rmse_log = np.sqrt(np.mean((np.log(pred_valid) - np.log(gt_valid)) ** 2))

    # Threshold accuracies
    ratio = np.maximum(pred_valid / gt_valid, gt_valid / pred_valid)
    d1 = np.mean((ratio < 1.25).astype(np.float64))
    d2 = np.mean((ratio < 1.25**2).astype(np.float64))
    d3 = np.mean((ratio < 1.25**3).astype(np.float64))

    return {
        "abs_rel": float(abs_rel),
        "sq_rel": float(sq_rel),
        "rmse": float(rmse),
        "rmse_log": float(rmse_log),
        "d1": float(d1),
        "d2": float(d2),
        "d3": float(d3),
    }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_image(path: str, target_size: Tuple[int, int] = (518, 518)) -> torch.Tensor:
    """Load and preprocess a single image for Depth Anything V2.

    Parameters
    ----------
    path : str
        Path to the input RGB image.
    target_size : Tuple[int, int]
        (height, width) for model input.

    Returns
    -------
    torch.Tensor
        Preprocessed image tensor of shape (1, 3, H, W).
    """
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (target_size[1], target_size[0]), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return tensor


def load_ground_truth(path: str) -> np.ndarray:
    """Load a ground-truth depth map from .npy or 16-bit PNG.

    Parameters
    ----------
    path : str
        Path to the depth map file.

    Returns
    -------
    np.ndarray
        Depth map as a float32 array (H, W) in metres.
    """
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    elif path.endswith(".png"):
        depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise FileNotFoundError(f"Cannot read depth map: {path}")
        return depth.astype(np.float32) / 256.0
    else:
        raise ValueError(f"Unsupported depth format: {path}")


def discover_samples(
    dataset_path: str,
) -> List[Dict[str, str]]:
    """Discover image / ground-truth pairs and scene labels.

    Expects the following layout::

        dataset_path/
            images/
                <scene_type>/
                    *.png | *.jpg
            depth/
                <scene_type>/
                    *.npy | *.png

    Returns
    -------
    List[Dict[str, str]]
        Each dict contains keys ``image``, ``depth``, and ``scene_type``.
    """
    samples: List[Dict[str, str]] = []
    images_root = Path(dataset_path) / "images"
    depth_root = Path(dataset_path) / "depth"

    if not images_root.exists():
        raise FileNotFoundError(f"Images directory not found: {images_root}")

    for scene_dir in sorted(images_root.iterdir()):
        if not scene_dir.is_dir():
            continue
        scene_type = scene_dir.name
        for img_path in sorted(scene_dir.glob("*")):
            if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            stem = img_path.stem
            depth_npy = depth_root / scene_type / f"{stem}.npy"
            depth_png = depth_root / scene_type / f"{stem}.png"
            if depth_npy.exists():
                depth_path = str(depth_npy)
            elif depth_png.exists():
                depth_path = str(depth_png)
            else:
                continue
            samples.append({
                "image": str(img_path),
                "depth": depth_path,
                "scene_type": scene_type,
            })

    return samples


# ---------------------------------------------------------------------------
# Benchmarking loop
# ---------------------------------------------------------------------------


def load_model(model_size: str, checkpoint_dir: str, device: torch.device) -> torch.nn.Module:
    """Load a Depth Anything V2 model.

    Parameters
    ----------
    model_size : str
        One of ``small``, ``base``, ``large``, ``giant``.
    checkpoint_dir : str
        Directory containing model checkpoint files.
    device : torch.device
        Target device.

    Returns
    -------
    torch.nn.Module
        Loaded model in eval mode.
    """
    from depth_anything_v2.dpt import DepthAnythingV2  # type: ignore[import]

    cfg = MODEL_CONFIGS[model_size]
    model = DepthAnythingV2(encoder=cfg["encoder"], features=cfg["features"])
    ckpt_path = os.path.join(checkpoint_dir, cfg["checkpoint"])
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model = model.to(device).eval()
    return model


def run_benchmark(
    model: torch.nn.Module,
    samples: List[Dict[str, str]],
    device: torch.device,
    min_depth: float = 1e-3,
    max_depth: float = 80.0,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], float]:
    """Run the benchmark and return aggregated metrics.

    Returns
    -------
    Tuple
        (overall_metrics, per_scene_metrics, mean_fps)
    """
    all_metrics: List[Dict[str, float]] = []
    scene_metrics: Dict[str, List[Dict[str, float]]] = {s: [] for s in SCENE_TYPES}
    total_time = 0.0

    for sample in tqdm(samples, desc="Evaluating"):
        img_tensor = load_image(sample["image"]).to(device)
        gt = load_ground_truth(sample["depth"])

        with torch.no_grad():
            t0 = time.perf_counter()
            pred = model(img_tensor)
            torch.cuda.synchronize() if device.type == "cuda" else None
            total_time += time.perf_counter() - t0

        # Resize prediction to ground-truth resolution
        pred_np = pred.squeeze().cpu().numpy()
        if pred_np.shape != gt.shape:
            pred_np = cv2.resize(pred_np, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

        metrics = compute_depth_metrics(pred_np, gt, min_depth, max_depth)
        all_metrics.append(metrics)

        scene = sample["scene_type"]
        if scene in scene_metrics:
            scene_metrics[scene].append(metrics)

    # Aggregate overall
    overall = _average_metrics(all_metrics)
    per_scene = {s: _average_metrics(m) for s, m in scene_metrics.items() if m}
    mean_fps = len(samples) / total_time if total_time > 0 else 0.0

    return overall, per_scene, mean_fps


def _average_metrics(metric_list: List[Dict[str, float]]) -> Dict[str, float]:
    """Average a list of metric dictionaries."""
    if not metric_list:
        return {}
    keys = metric_list[0].keys()
    return {k: float(np.nanmean([m[k] for m in metric_list])) for k in keys}


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------


def save_results_csv(
    results: Dict[str, Dict],
    output_path: str,
) -> None:
    """Save benchmark results to CSV.

    Parameters
    ----------
    results : Dict[str, Dict]
        Mapping from model_size to result dict with keys ``overall``,
        ``per_scene``, ``fps``.
    output_path : str
        Path for the output CSV file.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fieldnames = ["model", "scene", "abs_rel", "sq_rel", "rmse", "rmse_log", "d1", "d2", "d3", "fps"]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for model_size, res in results.items():
            row_base = {"model": model_size, "fps": f"{res['fps']:.1f}"}
            # Overall row
            row = {**row_base, "scene": "overall"}
            row.update({k: f"{v:.4f}" for k, v in res["overall"].items()})
            writer.writerow(row)
            # Per-scene rows
            for scene, metrics in res["per_scene"].items():
                row = {**row_base, "scene": scene}
                row.update({k: f"{v:.4f}" for k, v in metrics.items()})
                writer.writerow(row)

    print(f"Results saved to {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Depth Anything V2 quality benchmark.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset_path", type=str, required=True, help="Root directory of the benchmark dataset.")
    parser.add_argument(
        "--model_size",
        type=str,
        default="all",
        choices=["small", "base", "large", "giant", "all"],
        help="Model variant to evaluate.",
    )
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory with model weights.")
    parser.add_argument("--output_dir", type=str, default="results/tables", help="Directory for CSV output.")
    parser.add_argument("--min_depth", type=float, default=1e-3, help="Minimum valid depth (metres).")
    parser.add_argument("--max_depth", type=float, default=80.0, help="Maximum valid depth (metres).")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    samples = discover_samples(args.dataset_path)
    print(f"Discovered {len(samples)} samples across {len(set(s['scene_type'] for s in samples))} scene types.")

    sizes = list(MODEL_CONFIGS.keys()) if args.model_size == "all" else [args.model_size]
    all_results: Dict[str, Dict] = {}

    for size in sizes:
        print(f"\n{'='*60}")
        print(f"Evaluating Depth Anything V2 - {size.upper()}")
        print(f"{'='*60}")
        model = load_model(size, args.checkpoint_dir, device)
        overall, per_scene, fps = run_benchmark(model, samples, device, args.min_depth, args.max_depth)
        all_results[size] = {"overall": overall, "per_scene": per_scene, "fps": fps}

        print(f"  AbsRel: {overall.get('abs_rel', float('nan')):.4f}")
        print(f"  RMSE:   {overall.get('rmse', float('nan')):.4f}")
        print(f"  d1:     {overall.get('d1', float('nan')):.4f}")
        print(f"  FPS:    {fps:.1f}")

        # Free GPU memory between models
        del model
        torch.cuda.empty_cache()

    output_csv = os.path.join(args.output_dir, "benchmark_results.csv")
    save_results_csv(all_results, output_csv)


if __name__ == "__main__":
    main()
