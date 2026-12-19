from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from data_loader import NUM_CLASSES

PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def _prepare_path(filename: str) -> Path:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    return PLOTS_DIR / filename


def plot_training_history(
    history: dict[str, list[float]],
    filename: str = "cnn_training.png",
) -> Path:
    epochs = range(1, len(history["loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax_loss.plot(epochs, history["loss"], label="Train Loss", marker="o", markersize=3)
    ax_loss.plot(epochs, history["val_loss"], label="Validation Loss", marker="o", markersize=3)
    ax_loss.set_title("CNN Loss (Cross-Entropy)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    ax_acc.plot(epochs, history["accuracy"], label="Train Accuracy", marker="o", markersize=3)
    ax_acc.plot(epochs, history["val_accuracy"], label="Validation Accuracy", marker="o", markersize=3)
    ax_acc.set_title("CNN Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend()

    fig.tight_layout()
    out_path = _prepare_path(filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    cm: np.ndarray,
    filename: str = "cnn_confusion_matrix.png",
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(NUM_CLASSES)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("MNIST CNN — Test Confusion Matrix")

    threshold = cm.max() / 2.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            color = "white" if cm[i, j] > threshold else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=9)

    fig.tight_layout()
    out_path = _prepare_path(filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_misclassified_examples(
    x_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    n_samples: int = 10,
    filename: str = "cnn_misclassified.png",
) -> Path:
    wrong_indices = np.where(y_test != y_pred)[0][:n_samples]
    cols = min(5, max(1, len(wrong_indices)))
    rows = max(1, int(np.ceil(len(wrong_indices) / cols)))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.8))
    axes = np.atleast_1d(axes).ravel()

    for ax, idx in zip(axes, wrong_indices):
        ax.imshow(x_test[idx].squeeze(), cmap="gray")
        ax.set_title(f"True: {y_test[idx]} | Pred: {y_pred[idx]}", fontsize=10, pad=6)
        ax.axis("off")

    for ax in axes[len(wrong_indices):]:
        ax.axis("off")

    fig.suptitle("Sample Misclassified Test Digits (CNN)", fontsize=13)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.04, hspace=0.30, wspace=0.08)
    out_path = _prepare_path(filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
