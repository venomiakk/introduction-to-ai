from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from data import IMAGE_SHAPE, NUM_CLASSES

PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def _prepare_path(filename: str) -> Path:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    return PLOTS_DIR / filename


def plot_classifier_history(history: dict[str, list[float]], filename: str = "classifier_training.png") -> Path:
    epochs = range(1, len(history["loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax_loss.plot(epochs, history["loss"], label="Train Loss", marker="o", markersize=3)
    ax_loss.plot(epochs, history["val_loss"], label="Validation Loss", marker="o", markersize=3)
    ax_loss.set_title("Classifier Loss (Cross-Entropy)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    ax_acc.plot(epochs, history["accuracy"], label="Train Accuracy", marker="o", markersize=3)
    ax_acc.plot(epochs, history["val_accuracy"], label="Validation Accuracy", marker="o", markersize=3)
    ax_acc.set_title("Classifier Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend()

    fig.tight_layout()
    out_path = _prepare_path(filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(cm: np.ndarray, filename: str = "classifier_confusion_matrix.png") -> Path:
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(NUM_CLASSES)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("MNIST Classifier — Test Confusion Matrix")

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
    filename: str = "classifier_misclassified.png",
) -> Path:
    wrong_indices = np.where(y_test != y_pred)[0][:n_samples]
    cols = min(5, len(wrong_indices))
    rows = max(1, int(np.ceil(len(wrong_indices) / cols)))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.8))
    axes = np.atleast_1d(axes).ravel()

    for ax, idx in zip(axes, wrong_indices):
        ax.imshow(x_test[idx].reshape(IMAGE_SHAPE), cmap="gray")
        ax.set_title(f"True: {y_test[idx]} | Pred: {y_pred[idx]}", fontsize=10, pad=6)
        ax.axis("off")

    for ax in axes[len(wrong_indices):]:
        ax.axis("off")

    fig.suptitle("Sample Misclassified Test Digits", fontsize=13)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.04, hspace=0.30, wspace=0.08)
    out_path = _prepare_path(filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_autoencoder_history(
    history: dict[str, list[float]],
    latent_dim: int,
    filename: str = "autoencoder_training.png",
) -> Path:
    epochs = range(1, len(history["loss"]) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.plot(epochs, history["loss"], label="Train MSE", marker="o", markersize=3)
    ax.plot(epochs, history["val_loss"], label="Validation MSE", marker="o", markersize=3)
    ax.set_title(f"Autoencoder Reconstruction Loss (latent_dim={latent_dim})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    out_path = _prepare_path(filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_reconstructions(
    x_original: np.ndarray,
    x_reconstructed: np.ndarray,
    y_labels: np.ndarray,
    latent_dim: int,
    filename: str = "autoencoder_reconstructions.png",
) -> Path:
    # Pick the first occurrence of each digit 0..9 so every class is represented.
    sample_indices = [int(np.where(y_labels == digit)[0][0]) for digit in range(NUM_CLASSES)]

    fig, axes = plt.subplots(2, NUM_CLASSES, figsize=(15.5, 4.4))
    for col, idx in enumerate(sample_indices):
        orig = x_original[idx]
        recon = x_reconstructed[idx]
        sample_mse = float(np.mean((orig - recon) ** 2))

        axes[0, col].imshow(orig.reshape(IMAGE_SHAPE), cmap="gray")
        axes[0, col].set_title(f"Digit {y_labels[idx]}", fontsize=10, pad=6)
        axes[0, col].axis("off")

        axes[1, col].imshow(recon.reshape(IMAGE_SHAPE), cmap="gray")
        axes[1, col].set_title(f"MSE: {sample_mse:.4f}", fontsize=9, pad=6)
        axes[1, col].axis("off")

    fig.suptitle(f"Autoencoder Reconstructions (784 -> {latent_dim} -> 784)", fontsize=13)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.04, hspace=0.32, wspace=0.08)
    fig.text(0.03, 0.65, "Original", va="center", ha="center", rotation=90, fontsize=11, fontweight="bold")
    fig.text(0.03, 0.24, "Reconstructed", va="center", ha="center", rotation=90, fontsize=11, fontweight="bold")

    out_path = _prepare_path(filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_latent_space_2d(
    latent_2d: np.ndarray,
    y_labels: np.ndarray,
    filename: str = "autoencoder_latent_2d.png",
) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 7))
    scatter = ax.scatter(
        latent_2d[:, 0],
        latent_2d[:, 1],
        c=y_labels,
        cmap="tab10",
        s=6,
        alpha=0.75,
    )
    colorbar = fig.colorbar(scatter, ax=ax, ticks=range(NUM_CLASSES))
    colorbar.set_label("Digit Class (used for coloring only)")

    ax.set_title("2D Autoencoder Latent Space (MNIST Test Set)")
    ax.set_xlabel("Latent Dimension 1")
    ax.set_ylabel("Latent Dimension 2")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    out_path = _prepare_path(filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_latent_dim_comparison(
    latent_dims: list[int],
    test_mses: list[float],
    filename: str = "autoencoder_latent_dim_comparison.png",
) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(latent_dims, test_mses, marker="o", linewidth=2, markersize=6)
    for dim, mse in zip(latent_dims, test_mses):
        ax.annotate(f"{mse:.4f}", (dim, mse), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)

    ax.set_title("Autoencoder Reconstruction Error vs Latent Dimension")
    ax.set_xlabel("Latent Dimension (Bottleneck Size)")
    ax.set_ylabel("Test MSE")
    ax.set_xticks(latent_dims)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = _prepare_path(filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
