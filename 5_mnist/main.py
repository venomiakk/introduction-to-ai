import argparse
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from tensorflow import keras

from autoencoder import build_autoencoder, evaluate_autoencoder, train_autoencoder
from classifier import build_classifier, evaluate_classifier, train_classifier
from data import INPUT_DIM, load_mnist_data
from experiments import run_all_experiments
from plotter import (
    plot_autoencoder_history,
    plot_classifier_history,
    plot_confusion_matrix,
    plot_latent_space_2d,
    plot_misclassified_examples,
    plot_reconstructions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MNIST Fully Connected Classifier & Autoencoder")
    parser.add_argument(
        "--only",
        choices=("all", "classifier", "autoencoder"),
        default="all",
        help="Run only one model or both (default: all).",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Max training epochs (default: 25).")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size (default: 128).")
    parser.add_argument("--latent-dim", type=int, default=32, help="Autoencoder bottleneck size (default: 32).")
    parser.add_argument(
        "--skip-2d",
        action="store_true",
        help="Skip training the auxiliary 2D-bottleneck autoencoder used for latent-space visualization.",
    )
    parser.add_argument(
        "--experiments",
        action="store_true",
        help="Also run hyperparameter experiments and export results to mnist_experiment_results.xlsx.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


def run_classifier_pipeline(data: dict, epochs: int, batch_size: int) -> None:
    print("\n" + "=" * 70)
    print("PART 1: FULLY CONNECTED CLASSIFIER (MNIST)")
    print("=" * 70)

    model = build_classifier(hidden_units=(256, 128), dropout_rate=0.2, learning_rate=1e-3)
    model.summary()

    start_time = time.perf_counter()
    history = train_classifier(model, data, epochs=epochs, batch_size=batch_size, patience=4)
    elapsed = time.perf_counter() - start_time

    results = evaluate_classifier(model, data["x_test"], data["y_test"])

    print(f"\nTraining finished in {elapsed:.2f}s ({len(history.history['loss'])} epochs)")
    print(f"Test Loss:     {results['test_loss']:.4f}")
    print(f"Test Accuracy: {results['test_accuracy'] * 100:.2f}%\n")
    print("Per-class Classification Report:")
    print(results["classification_report"])

    p1 = plot_classifier_history(history.history)
    p2 = plot_confusion_matrix(results["confusion_matrix"])
    p3 = plot_misclassified_examples(data["x_test"], data["y_test"], results["y_pred"])
    print(f"Saved classifier plots:\n  - {p1}\n  - {p2}\n  - {p3}")


def run_autoencoder_pipeline(
    data: dict,
    epochs: int,
    batch_size: int,
    latent_dim: int,
    include_2d_viz: bool,
) -> None:
    print("\n" + "=" * 70)
    print(f"PART 2: FULLY CONNECTED AUTOENCODER (latent_dim={latent_dim})")
    print("=" * 70)

    autoencoder, encoder, _decoder = build_autoencoder(
        hidden_units=(256, 64),
        latent_dim=latent_dim,
        learning_rate=1e-3,
        loss="mse",
    )
    autoencoder.summary()

    start_time = time.perf_counter()
    history = train_autoencoder(autoencoder, data, epochs=epochs, batch_size=batch_size, patience=4)
    elapsed = time.perf_counter() - start_time

    results = evaluate_autoencoder(autoencoder, encoder, data["x_test"])
    compression_ratio = INPUT_DIM / latent_dim

    print(f"\nTraining finished in {elapsed:.2f}s ({len(history.history['loss'])} epochs)")
    print(f"Compression:   {INPUT_DIM} -> {latent_dim} ({compression_ratio:.1f}x reduction)")
    print(f"Test MSE Loss: {results['test_mse']:.5f}")
    print(f"Test MAE:      {results['test_mae']:.5f}")

    p1 = plot_autoencoder_history(history.history, latent_dim=latent_dim)
    p2 = plot_reconstructions(data["x_test"], results["reconstructed"], data["y_test"], latent_dim=latent_dim)
    saved_plots = [p1, p2]

    # Optionally train a 2D-bottleneck autoencoder to visualize how digits cluster without labels.
    if include_2d_viz:
        if latent_dim == 2:
            p3 = plot_latent_space_2d(results["latent_codes"], data["y_test"])
            saved_plots.append(p3)
        else:
            print("\n--- Training auxiliary 2D-bottleneck autoencoder for latent space visualization ---")
            ae_2d, enc_2d, _ = build_autoencoder(hidden_units=(256, 64), latent_dim=2, learning_rate=1e-3, loss="mse")
            train_autoencoder(ae_2d, data, epochs=epochs, batch_size=batch_size, patience=4, verbose=0)
            res_2d = evaluate_autoencoder(ae_2d, enc_2d, data["x_test"])
            print(f"2D Autoencoder Test MSE: {res_2d['test_mse']:.5f} | Test MAE: {res_2d['test_mae']:.5f}")
            p3 = plot_latent_space_2d(res_2d["latent_codes"], data["y_test"])
            p4 = plot_reconstructions(
                data["x_test"],
                res_2d["reconstructed"],
                data["y_test"],
                latent_dim=2,
                filename="autoencoder_reconstructions_2d.png",
            )
            saved_plots.extend([p3, p4])

    print("Saved autoencoder plots:")
    for path in saved_plots:
        print(f"  - {path}")


def main() -> None:
    args = parse_args()
    keras.utils.set_random_seed(args.seed)

    print("Loading and preprocessing MNIST dataset...")
    data = load_mnist_data(val_split=0.1, seed=args.seed)
    print(
        f"Dataset shapes — Train: {data['x_train'].shape}, "
        f"Val: {data['x_val'].shape}, Test: {data['x_test'].shape}"
    )

    if args.only in ("all", "classifier"):
        run_classifier_pipeline(data, epochs=args.epochs, batch_size=args.batch_size)

    if args.only in ("all", "autoencoder"):
        run_autoencoder_pipeline(
            data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            latent_dim=args.latent_dim,
            include_2d_viz=not args.skip_2d,
        )

    if args.experiments:
        run_all_experiments(seed=args.seed)


if __name__ == "__main__":
    main()
