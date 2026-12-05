"""Publication-grade Matplotlib visualizations for TensorFlow training metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

from src.config import FIGURES_DIR, ISL_SIGNS


def generate_training_plots(metrics: Dict[str, object]) -> Dict[str, Path]:
    """Generate clean accuracy/loss curves and confusion matrix heatmaps into reports/figures/."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    history = metrics["history"]
    epochs = list(range(1, len(history["accuracy"]) + 1))

    # 1. Training & Validation Accuracy / Loss Figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    for ax in (ax1, ax2):
        ax.set_facecolor("#F8FAFC")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
        ax.tick_params(colors="#475467", labelsize=9)

    ax1.plot(epochs, [v * 100 for v in history["accuracy"]], color="#1D4ED8", linewidth=2.2, label="Train Accuracy")
    ax1.plot(epochs, [v * 100 for v in history["val_accuracy"]], color="#047857", linewidth=2.2, linestyle="--", label="Val Accuracy")
    ax1.set_title("Classification Accuracy (%)", fontsize=11, fontweight="bold", color="#101828", pad=10)
    ax1.set_xlabel("Epoch", fontsize=9.5, color="#475467")
    ax1.set_ylabel("Accuracy (%)", fontsize=9.5, color="#475467")
    ax1.set_ylim(0, 104)
    ax1.legend(frameon=False, fontsize=9, loc="lower right")

    ax2.plot(epochs, history["loss"], color="#1D4ED8", linewidth=2.2, label="Train Loss")
    ax2.plot(epochs, history["val_loss"], color="#B45309", linewidth=2.2, linestyle="--", label="Val Loss")
    ax2.set_title("Categorical Cross-Entropy Loss", fontsize=11, fontweight="bold", color="#101828", pad=10)
    ax2.set_xlabel("Epoch", fontsize=9.5, color="#475467")
    ax2.set_ylabel("Loss", fontsize=9.5, color="#475467")
    ax2.legend(frameon=False, fontsize=9, loc="upper right")

    fig.tight_layout(pad=2.0)
    curves_path = FIGURES_DIR / "training_curves.png"
    fig.savefig(curves_path, facecolor="#FFFFFF")
    plt.close(fig)

    # 2. Confusion Matrix Figure
    cm = np.asarray(metrics["confusion_matrix"], dtype=np.int32)
    short_labels: List[str] = [s.short_code for s in ISL_SIGNS]

    n_cls = len(short_labels)
    fig_w = 12.8 if n_cls > 24 else 8.6
    fig_h = 11.0 if n_cls > 24 else 7.2
    tick_sz = 6.5 if n_cls > 24 else 8.5
    cell_sz = 5.5 if n_cls > 24 else 7.5

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.04)
    cbar.ax.tick_params(labelsize=8.5, colors="#475467")

    ax.set_xticks(np.arange(n_cls))
    ax.set_yticks(np.arange(n_cls))
    ax.set_xticklabels(short_labels, rotation=60, ha="right", fontsize=tick_sz, color="#101828")
    ax.set_yticklabels(short_labels, fontsize=tick_sz, color="#101828")
    ax.set_xlabel("Predicted ISL Sign", fontsize=10, fontweight="bold", color="#101828", labelpad=8)
    ax.set_ylabel("True ISL Sign", fontsize=10, fontweight="bold", color="#101828", labelpad=8)
    ax.set_title(f"Held-Out Test Set Confusion Matrix ({n_cls} ISL Signs)", fontsize=11.5, fontweight="bold", color="#101828", pad=12)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=cell_sz,
                    color="#FFFFFF" if cm[i, j] > thresh else "#101828",
                    fontweight="bold" if i == j else "normal",
                )

    fig.tight_layout(pad=1.6)
    cm_path = FIGURES_DIR / "confusion_matrix.png"
    fig.savefig(cm_path, facecolor="#FFFFFF")
    plt.close(fig)

    return {"training_curves": curves_path, "confusion_matrix": cm_path}
