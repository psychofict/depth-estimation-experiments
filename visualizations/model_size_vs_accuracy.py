"""
Model Size vs Accuracy Study.

Plots:
  - Model parameters vs accuracy metrics
  - FPS vs accuracy Pareto front
  - Memory usage vs accuracy
  - Identifies optimal efficiency points on the Pareto frontier

Author: Ebenezer Tarubinga, PRML Lab, Korea University
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Default model catalogue (for standalone use without CSV)
# ---------------------------------------------------------------------------

DEFAULT_MODELS: Dict[str, Dict[str, float]] = {
    "DA-V2-Small": {
        "params_M": 24.8,
        "memory_GB": 1.2,
        "abs_rel": 0.082,
        "rmse": 3.21,
        "d1": 0.936,
        "fps": 42.0,
    },
    "DA-V2-Base": {
        "params_M": 97.5,
        "memory_GB": 2.4,
        "abs_rel": 0.068,
        "rmse": 2.87,
        "d1": 0.952,
        "fps": 28.0,
    },
    "DA-V2-Large": {
        "params_M": 335.3,
        "memory_GB": 5.1,
        "abs_rel": 0.056,
        "rmse": 2.43,
        "d1": 0.967,
        "fps": 14.0,
    },
    "DA-V2-Giant": {
        "params_M": 1012.0,
        "memory_GB": 11.6,
        "abs_rel": 0.047,
        "rmse": 2.11,
        "d1": 0.975,
        "fps": 6.0,
    },
}


# ---------------------------------------------------------------------------
# Pareto front computation
# ---------------------------------------------------------------------------


def compute_pareto_front(
    x: np.ndarray,
    y: np.ndarray,
    x_lower_better: bool = True,
    y_lower_better: bool = True,
) -> np.ndarray:
    """Find the Pareto-optimal indices.

    Parameters
    ----------
    x, y : np.ndarray
        Two objective arrays of the same length.
    x_lower_better, y_lower_better : bool
        Whether lower values are preferred.

    Returns
    -------
    np.ndarray
        Boolean mask indicating Pareto-optimal points.
    """
    n = len(x)
    is_pareto = np.ones(n, dtype=bool)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            x_dom = (x[j] <= x[i]) if x_lower_better else (x[j] >= x[i])
            y_dom = (y[j] <= y[i]) if y_lower_better else (y[j] >= y[i])
            x_strict = (x[j] < x[i]) if x_lower_better else (x[j] > x[i])
            y_strict = (y[j] < y[i]) if y_lower_better else (y[j] > y[i])
            if x_dom and y_dom and (x_strict or y_strict):
                is_pareto[i] = False
                break

    return is_pareto


# ---------------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------------


def plot_params_vs_accuracy(
    df: pd.DataFrame,
    output_path: str,
) -> None:
    """Scatter plot: model parameters vs AbsRel and delta1.

    Parameters
    ----------
    df : pd.DataFrame
        Must have columns ``model``, ``params_M``, ``abs_rel``, ``d1``.
    output_path : str
        Output figure path.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    palette = sns.color_palette("deep", len(df))

    # AbsRel
    ax = axes[0]
    for i, row in df.iterrows():
        ax.scatter(row["params_M"], row["abs_rel"], s=120, color=palette[i], zorder=5)
        ax.annotate(row["model"], (row["params_M"], row["abs_rel"]),
                    textcoords="offset points", xytext=(8, 5), fontsize=8)
    ax.plot(df["params_M"], df["abs_rel"], "--", color="gray", alpha=0.5)
    ax.set_xlabel("Parameters (M)")
    ax.set_ylabel("AbsRel (lower is better)")
    ax.set_title("Model Parameters vs AbsRel")
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)

    # Delta1
    ax = axes[1]
    for i, row in df.iterrows():
        ax.scatter(row["params_M"], row["d1"], s=120, color=palette[i], zorder=5)
        ax.annotate(row["model"], (row["params_M"], row["d1"]),
                    textcoords="offset points", xytext=(8, 5), fontsize=8)
    ax.plot(df["params_M"], df["d1"], "--", color="gray", alpha=0.5)
    ax.set_xlabel("Parameters (M)")
    ax.set_ylabel("delta1 (higher is better)")
    ax.set_title("Model Parameters vs Threshold Accuracy")
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved params vs accuracy -> {output_path}")


def plot_fps_vs_accuracy_pareto(
    df: pd.DataFrame,
    output_path: str,
) -> None:
    """Scatter plot with Pareto front: FPS vs AbsRel.

    Parameters
    ----------
    df : pd.DataFrame
        Must have columns ``model``, ``fps``, ``abs_rel``, ``d1``.
    output_path : str
        Output figure path.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # FPS vs AbsRel (both lower-better for AbsRel, higher-better for FPS -> invert FPS)
    fps = df["fps"].values
    abs_rel = df["abs_rel"].values
    pareto_mask = compute_pareto_front(abs_rel, 1.0 / fps, x_lower_better=True, y_lower_better=True)

    ax = axes[0]
    ax.scatter(fps, abs_rel, s=120, c="steelblue", zorder=5)
    for _, row in df.iterrows():
        ax.annotate(row["model"], (row["fps"], row["abs_rel"]),
                    textcoords="offset points", xytext=(8, 5), fontsize=8)
    # Draw Pareto front line
    pareto_df = df[pareto_mask].sort_values("fps")
    ax.plot(pareto_df["fps"], pareto_df["abs_rel"], "r--", linewidth=1.5, label="Pareto Front")
    ax.fill_between(pareto_df["fps"], pareto_df["abs_rel"], alpha=0.08, color="red")
    ax.set_xlabel("FPS (higher is better)")
    ax.set_ylabel("AbsRel (lower is better)")
    ax.set_title("FPS vs AbsRel — Pareto Front")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # FPS vs d1
    d1 = df["d1"].values
    pareto_mask_d1 = compute_pareto_front(1.0 / fps, 1.0 - d1, x_lower_better=True, y_lower_better=True)

    ax = axes[1]
    ax.scatter(fps, d1, s=120, c="darkorange", zorder=5)
    for _, row in df.iterrows():
        ax.annotate(row["model"], (row["fps"], row["d1"]),
                    textcoords="offset points", xytext=(8, 5), fontsize=8)
    pareto_df_d1 = df[pareto_mask_d1].sort_values("fps")
    ax.plot(pareto_df_d1["fps"], pareto_df_d1["d1"], "r--", linewidth=1.5, label="Pareto Front")
    ax.set_xlabel("FPS (higher is better)")
    ax.set_ylabel("delta1 (higher is better)")
    ax.set_title("FPS vs delta1 — Pareto Front")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved FPS vs accuracy Pareto -> {output_path}")


def plot_memory_vs_accuracy(
    df: pd.DataFrame,
    output_path: str,
) -> None:
    """Scatter plot: GPU memory vs accuracy metrics.

    Parameters
    ----------
    df : pd.DataFrame
        Must have columns ``model``, ``memory_GB``, ``abs_rel``, ``d1``.
    output_path : str
        Output figure path.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    palette = sns.color_palette("Set1", len(df))

    for ax, metric, label, higher_better in [
        (axes[0], "abs_rel", "AbsRel", False),
        (axes[1], "d1", "delta1", True),
    ]:
        for i, row in df.iterrows():
            ax.scatter(row["memory_GB"], row[metric], s=150, color=palette[i],
                       edgecolors="black", linewidth=0.5, zorder=5)
            ax.annotate(row["model"], (row["memory_GB"], row[metric]),
                        textcoords="offset points", xytext=(8, 5), fontsize=8)
        ax.plot(df["memory_GB"], df[metric], "--", color="gray", alpha=0.4)
        ax.set_xlabel("GPU Memory (GB)")
        direction = "higher is better" if higher_better else "lower is better"
        ax.set_ylabel(f"{label} ({direction})")
        ax.set_title(f"GPU Memory vs {label}")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved memory vs accuracy -> {output_path}")


def plot_efficiency_summary(
    df: pd.DataFrame,
    output_path: str,
) -> None:
    """Combined efficiency evaluation: normalised radar chart.

    Normalises each metric to [0, 1] (higher = better) and plots
    a grouped bar chart for quick comparison.

    Parameters
    ----------
    df : pd.DataFrame
    output_path : str
    """
    metrics = {
        "Accuracy (1-AbsRel)": 1.0 - df["abs_rel"].values,
        "delta1": df["d1"].values,
        "Speed (norm FPS)": df["fps"].values / df["fps"].max(),
        "Efficiency (1/memory)": (1.0 / df["memory_GB"].values) / (1.0 / df["memory_GB"].values).max(),
    }

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(df))
    width = 0.18
    palette = sns.color_palette("viridis", len(metrics))

    for i, (name, values) in enumerate(metrics.items()):
        offset = (i - len(metrics) / 2 + 0.5) * width
        ax.bar(x + offset, values, width, label=name, color=palette[i])

    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=15, ha="right")
    ax.set_ylabel("Normalised Score (higher is better)")
    ax.set_title("Model Efficiency Summary")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_ylim(0, 1.15)
    ax.grid(True, axis="y", alpha=0.3)

    # Annotate optimal efficiency point
    efficiency_score = (
        0.4 * (1.0 - df["abs_rel"].values / df["abs_rel"].max())
        + 0.3 * (df["fps"].values / df["fps"].max())
        + 0.3 * (1.0 - df["memory_GB"].values / df["memory_GB"].max())
    )
    best_idx = int(np.argmax(efficiency_score))
    ax.annotate(
        "Best efficiency",
        xy=(best_idx, 1.05),
        fontsize=9,
        fontweight="bold",
        color="red",
        ha="center",
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved efficiency summary -> {output_path}")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_results(csv_path: Optional[str]) -> pd.DataFrame:
    """Load results from CSV or use default values.

    Parameters
    ----------
    csv_path : str or None
        Path to a CSV with columns ``model``, ``abs_rel``, ``rmse``,
        ``d1``, ``fps``.  Additional columns ``params_M`` and
        ``memory_GB`` are used if present.

    Returns
    -------
    pd.DataFrame
    """
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # Keep only the 'overall' rows if the CSV has a scene column
        if "scene" in df.columns:
            df = df[df["scene"] == "overall"].copy()
        # Ensure numeric
        for col in ["abs_rel", "rmse", "d1", "fps"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        # Fill optional columns with defaults
        if "params_M" not in df.columns:
            df["params_M"] = [24.8, 97.5, 335.3, 1012.0][: len(df)]
        if "memory_GB" not in df.columns:
            df["memory_GB"] = [1.2, 2.4, 5.1, 11.6][: len(df)]
        return df.reset_index(drop=True)

    # Fallback to defaults
    records = []
    for name, vals in DEFAULT_MODELS.items():
        records.append({"model": name, **vals})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Model size vs accuracy evaluation and Pareto-front plots.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--results_csv", type=str, default=None,
                        help="Path to benchmark results CSV. If omitted, default values are used.")
    parser.add_argument("--output_dir", type=str, default="results/figures", help="Output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = load_results(args.results_csv)
    print("Model catalogue:")
    print(df.to_string(index=False))
    print()

    plot_params_vs_accuracy(df, os.path.join(args.output_dir, "params_vs_accuracy.png"))
    plot_fps_vs_accuracy_pareto(df, os.path.join(args.output_dir, "fps_vs_accuracy_pareto.png"))
    plot_memory_vs_accuracy(df, os.path.join(args.output_dir, "memory_vs_accuracy.png"))
    plot_efficiency_summary(df, os.path.join(args.output_dir, "efficiency_summary.png"))

    # Print optimal efficiency point
    efficiency_score = (
        0.4 * (1.0 - df["abs_rel"].values / df["abs_rel"].max())
        + 0.3 * (df["fps"].values / df["fps"].max())
        + 0.3 * (1.0 - df["memory_GB"].values / df["memory_GB"].max())
    )
    best_idx = int(np.argmax(efficiency_score))
    print(f"\nOptimal efficiency point: {df.iloc[best_idx]['model']}")
    print(f"  AbsRel={df.iloc[best_idx]['abs_rel']:.3f}, FPS={df.iloc[best_idx]['fps']:.0f}, "
          f"Memory={df.iloc[best_idx]['memory_GB']:.1f}GB")

    print("\nAll plots saved.")


if __name__ == "__main__":
    main()
