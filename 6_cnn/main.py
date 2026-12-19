import argparse
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from tensorflow import keras

from cnn import build_cnn, evaluate_cnn, train_cnn
from data_loader import load_mnist_data
from experiments import run_all_experiments
from plotter import (
    plot_confusion_matrix,
    plot_misclassified_examples,
    plot_training_history,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MNIST CNN Classifier (Lab 6)")
    parser.add_argument("--epochs", type=int, default=15, help="Max training epochs (default: 15).")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size (default: 128).")
    parser.add_argument(
        "--experiments",
        action="store_true",
        help="Run hyperparameter experiments and export results to cnn_experiment_results.xlsx.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


def run_cnn_pipeline(data: dict, epochs: int, batch_size: int) -> None:
    print("\n" + "=" * 70)
    print("CONVOLUTIONAL NEURAL NETWORK CLASSIFIER (MNIST)")
    print("=" * 70)

    model = build_cnn()
    model.summary()

    start_time = time.perf_counter()
    history = train_cnn(model, data, epochs=epochs, batch_size=batch_size, patience=3)
    elapsed = time.perf_counter() - start_time

    results = evaluate_cnn(model, data["x_test"], data["y_test"])

    print(f"\nTraining finished in {elapsed:.2f}s ({len(history.history['loss'])} epochs)")
    print(f"Test Loss:     {results['test_loss']:.4f}")
    print(f"Test Accuracy: {results['test_accuracy'] * 100:.2f}%\n")
    print("Per-class Classification Report:")
    print(results["classification_report"])

    p1 = plot_training_history(history.history)
    p2 = plot_confusion_matrix(results["confusion_matrix"])
    p3 = plot_misclassified_examples(data["x_test"], data["y_test"], results["y_pred"])
    print(f"Saved CNN plots:\n  - {p1}\n  - {p2}\n  - {p3}")


def main() -> None:
    args = parse_args()
    keras.utils.set_random_seed(args.seed)

    if args.experiments:
        run_all_experiments(epochs=args.epochs, seed=args.seed)
        return

    print("Loading and preprocessing MNIST dataset...")
    data = load_mnist_data(val_split=0.1, seed=args.seed)
    print(
        f"Dataset shapes — Train: {data['x_train'].shape}, "
        f"Val: {data['x_val'].shape}, Test: {data['x_test'].shape}"
    )

    run_cnn_pipeline(data, epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
