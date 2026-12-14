import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sklearn.metrics import precision_recall_fscore_support
from tensorflow import keras

from autoencoder import build_autoencoder, evaluate_autoencoder, train_autoencoder
from classifier import build_classifier, evaluate_classifier, train_classifier
from data import INPUT_DIM, NUM_CLASSES, load_mnist_data
from plotter import plot_latent_dim_comparison

RESULTS_EXCEL = Path(__file__).resolve().parent / "mnist_experiment_results.xlsx"

CLASSIFIER_DEFAULTS = {
    "hidden_units": (256, 128),
    "dropout_rate": 0.2,
    "learning_rate": 1e-3,
    "batch_size": 128,
}

AUTOENCODER_DEFAULTS = {
    "hidden_units": (256, 64),
    "latent_dim": 32,
    "loss": "mse",
    "learning_rate": 1e-3,
    "batch_size": 128,
}


def _style_sheet(ws) -> None:
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for col_idx, column_cells in enumerate(ws.columns, start=1):
        max_len = max(len(str(c.value)) if c.value is not None else 0 for c in column_cells)
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 4, 34)


def run_classifier_experiments(
    data: dict,
    epochs: int = 15,
    patience: int = 3,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    experiment_groups = {
        "Hidden Architecture": ("hidden_units", [(64,), (128, 64), (256, 128), (512, 256)]),
        "Dropout Regularization": ("dropout_rate", [0.0, 0.2, 0.5]),
        "Learning Rate (Adam)": ("learning_rate", [1e-4, 1e-3, 1e-2]),
        "Batch Size": ("batch_size", [32, 128, 512]),
    }

    records: list[dict] = []
    per_class_rows: list[dict] = []
    cache: dict[tuple, dict] = {}

    print("\n=== Running Classifier Hyperparameter Experiments ===")
    for group_name, (param_name, values) in experiment_groups.items():
        print(f"\n--- {group_name} ({param_name}) ---")
        for val in values:
            params = CLASSIFIER_DEFAULTS.copy()
            params[param_name] = val
            config_key = (
                params["hidden_units"],
                params["dropout_rate"],
                params["learning_rate"],
                params["batch_size"],
            )

            if config_key in cache:
                metrics = cache[config_key]
            else:
                keras.utils.set_random_seed(seed)
                model = build_classifier(
                    hidden_units=params["hidden_units"],
                    dropout_rate=params["dropout_rate"],
                    learning_rate=params["learning_rate"],
                )
                start = time.perf_counter()
                history = train_classifier(
                    model,
                    data,
                    epochs=epochs,
                    batch_size=params["batch_size"],
                    patience=patience,
                    verbose=0,
                )
                elapsed = time.perf_counter() - start
                eval_res = evaluate_classifier(model, data["x_test"], data["y_test"])

                best_epoch = int(min(range(len(history.history["val_loss"])), key=lambda i: history.history["val_loss"][i]))
                train_acc = history.history["accuracy"][best_epoch] * 100.0
                val_acc = history.history["val_accuracy"][best_epoch] * 100.0
                train_loss = history.history["loss"][best_epoch]
                test_acc = eval_res["test_accuracy"] * 100.0
                test_loss = eval_res["test_loss"]

                metrics = {
                    "params": int(model.count_params()),
                    "epochs_run": len(history.history["loss"]),
                    "best_epoch": best_epoch + 1,
                    "train_acc": round(train_acc, 2),
                    "val_acc": round(val_acc, 2),
                    "test_acc": round(test_acc, 2),
                    "train_loss": round(train_loss, 4),
                    "test_loss": round(test_loss, 4),
                    "overfit_gap": round(train_acc - test_acc, 2),
                    "train_time_s": round(elapsed, 2),
                }
                cache[config_key] = metrics

                # Save per-class metrics for the default classifier configuration.
                if config_key == (
                    CLASSIFIER_DEFAULTS["hidden_units"],
                    CLASSIFIER_DEFAULTS["dropout_rate"],
                    CLASSIFIER_DEFAULTS["learning_rate"],
                    CLASSIFIER_DEFAULTS["batch_size"],
                ):
                    prec, rec, f1, sup = precision_recall_fscore_support(
                        data["y_test"], eval_res["y_pred"], labels=list(range(NUM_CLASSES))
                    )
                    for digit in range(NUM_CLASSES):
                        per_class_rows.append(
                            {
                                "digit": digit,
                                "precision": round(float(prec[digit]), 4),
                                "recall": round(float(rec[digit]), 4),
                                "f1_score": round(float(f1[digit]), 4),
                                "support": int(sup[digit]),
                            }
                        )

            print(
                f"  {param_name}={str(val):<12} | Params: {metrics['params']:>7} | "
                f"Train: {metrics['train_acc']:5.2f}% | Val: {metrics['val_acc']:5.2f}% | "
                f"Test: {metrics['test_acc']:5.2f}% | Gap: {metrics['overfit_gap']:+5.2f}% | "
                f"Time: {metrics['train_time_s']:5.2f}s"
            )

            records.append(
                {
                    "group": group_name,
                    "parameter": param_name,
                    "value": str(val),
                    **metrics,
                }
            )

    return records, per_class_rows


def run_autoencoder_experiments(
    data: dict,
    epochs: int = 20,
    patience: int = 3,
    seed: int = 42,
) -> list[dict]:
    experiment_groups = {
        "Bottleneck Size (Latent Dim)": ("latent_dim", [2, 8, 16, 32, 64]),
        "Reconstruction Loss Function": ("loss", ["mse", "binary_crossentropy"]),
        "Encoder/Decoder Architecture": ("hidden_units", [(128,), (256, 64), (512, 128)]),
    }

    records: list[dict] = []
    cache: dict[tuple, dict] = {}
    latent_dims_for_plot: list[int] = []
    latent_mses_for_plot: list[float] = []

    print("\n=== Running Autoencoder Hyperparameter Experiments ===")
    for group_name, (param_name, values) in experiment_groups.items():
        print(f"\n--- {group_name} ({param_name}) ---")
        for val in values:
            params = AUTOENCODER_DEFAULTS.copy()
            params[param_name] = val
            config_key = (
                params["hidden_units"],
                params["latent_dim"],
                params["loss"],
                params["learning_rate"],
                params["batch_size"],
            )

            if config_key in cache:
                metrics = cache[config_key]
            else:
                keras.utils.set_random_seed(seed)
                ae, enc, _dec = build_autoencoder(
                    hidden_units=params["hidden_units"],
                    latent_dim=params["latent_dim"],
                    learning_rate=params["learning_rate"],
                    loss=params["loss"],
                )
                start = time.perf_counter()
                history = train_autoencoder(
                    ae,
                    data,
                    epochs=epochs,
                    batch_size=params["batch_size"],
                    patience=patience,
                    verbose=0,
                )
                elapsed = time.perf_counter() - start
                eval_res = evaluate_autoencoder(ae, enc, data["x_test"])

                best_epoch = int(min(range(len(history.history["val_loss"])), key=lambda i: history.history["val_loss"][i]))
                train_mse = history.history["mse"][best_epoch]
                val_mse = history.history["val_mse"][best_epoch]

                metrics = {
                    "params": int(ae.count_params()),
                    "compression_ratio": round(INPUT_DIM / params["latent_dim"], 2),
                    "epochs_run": len(history.history["loss"]),
                    "train_mse": round(float(train_mse), 5),
                    "val_mse": round(float(val_mse), 5),
                    "test_mse": round(eval_res["test_mse"], 5),
                    "test_mae": round(eval_res["test_mae"], 5),
                    "train_time_s": round(elapsed, 2),
                }
                cache[config_key] = metrics

            if param_name == "latent_dim":
                latent_dims_for_plot.append(int(val))
                latent_mses_for_plot.append(metrics["test_mse"])

            print(
                f"  {param_name}={str(val):<20} | Params: {metrics['params']:>7} | "
                f"Ratio: {metrics['compression_ratio']:>6.2f}x | "
                f"Test MSE: {metrics['test_mse']:.5f} | Test MAE: {metrics['test_mae']:.5f} | "
                f"Time: {metrics['train_time_s']:5.2f}s"
            )

            records.append(
                {
                    "group": group_name,
                    "parameter": param_name,
                    "value": str(val),
                    **metrics,
                }
            )

    plot_path = plot_latent_dim_comparison(latent_dims_for_plot, latent_mses_for_plot)
    print(f"\nSaved latent dimension comparison plot: {plot_path}")
    return records


def save_results_to_excel(
    classifier_records: list[dict],
    autoencoder_records: list[dict],
    per_class_rows: list[dict],
    output_file: Path = RESULTS_EXCEL,
) -> Path:
    wb = Workbook()

    # Sheet 1: Classifier Experiments
    ws_clf = wb.active
    ws_clf.title = "Classifier_Experiments"
    ws_clf.append(
        [
            "Experiment Group",
            "Parameter",
            "Value",
            "Total Params",
            "Epochs Run",
            "Best Epoch",
            "Train Acc (%)",
            "Val Acc (%)",
            "Test Acc (%)",
            "Train Loss",
            "Test Loss",
            "Overfit Gap (%)",
            "Train Time (s)",
        ]
    )
    for rec in classifier_records:
        ws_clf.append(
            [
                rec["group"],
                rec["parameter"],
                rec["value"],
                rec["params"],
                rec["epochs_run"],
                rec["best_epoch"],
                rec["train_acc"],
                rec["val_acc"],
                rec["test_acc"],
                rec["train_loss"],
                rec["test_loss"],
                rec["overfit_gap"],
                rec["train_time_s"],
            ]
        )
    _style_sheet(ws_clf)

    # Sheet 2: Autoencoder Experiments
    ws_ae = wb.create_sheet(title="Autoencoder_Experiments")
    ws_ae.append(
        [
            "Experiment Group",
            "Parameter",
            "Value",
            "Total Params",
            "Compression Ratio (x)",
            "Epochs Run",
            "Train MSE",
            "Val MSE",
            "Test MSE",
            "Test MAE",
            "Train Time (s)",
        ]
    )
    for rec in autoencoder_records:
        ws_ae.append(
            [
                rec["group"],
                rec["parameter"],
                rec["value"],
                rec["params"],
                rec["compression_ratio"],
                rec["epochs_run"],
                rec["train_mse"],
                rec["val_mse"],
                rec["test_mse"],
                rec["test_mae"],
                rec["train_time_s"],
            ]
        )
    _style_sheet(ws_ae)

    # Sheet 3: Per-Class Metrics for Default Classifier
    ws_cls = wb.create_sheet(title="Classifier_Per_Class")
    ws_cls.append(["Digit Class", "Precision", "Recall", "F1-Score", "Test Support"])
    for row in per_class_rows:
        ws_cls.append([row["digit"], row["precision"], row["recall"], row["f1_score"], row["support"]])
    _style_sheet(ws_cls)

    wb.save(output_file)
    return output_file


def run_all_experiments(seed: int = 42) -> Path:
    data = load_mnist_data(val_split=0.1, seed=seed)
    clf_records, per_class_rows = run_classifier_experiments(data, seed=seed)
    ae_records = run_autoencoder_experiments(data, seed=seed)
    out_path = save_results_to_excel(clf_records, ae_records, per_class_rows, RESULTS_EXCEL)
    print(f"\nSaved Excel experiment report: {out_path}")
    return out_path


if __name__ == "__main__":
    run_all_experiments()
