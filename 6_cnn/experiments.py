import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sklearn.metrics import precision_recall_fscore_support
from tensorflow import keras

from cnn import build_cnn, evaluate_cnn, train_cnn
from data_loader import NUM_CLASSES, load_mnist_data

RESULTS_EXCEL = Path(__file__).resolve().parent / "cnn_experiment_results.xlsx"

CNN_DEFAULTS = {
    "conv_filters": (32, 64),
    "kernel_size": (3, 3),
    "dropout_rate": 0.3,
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


def run_cnn_experiments(
    data: dict,
    epochs: int = 12,
    patience: int = 3,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    experiment_groups = {
        "Conv Architecture": ("conv_filters", [(32,), (16, 32), (32, 64), (32, 64, 128)]),
        "Kernel Size": ("kernel_size", [(3, 3), (5, 5)]),
        "Dropout Regularization": ("dropout_rate", [0.0, 0.3, 0.5]),
        "Learning Rate (Adam)": ("learning_rate", [1e-4, 1e-3, 1e-2]),
        "Batch Size": ("batch_size", [32, 128, 512]),
    }

    records: list[dict] = []
    per_class_rows: list[dict] = []
    cache: dict[tuple, dict] = {}
    default_key = (
        CNN_DEFAULTS["conv_filters"],
        CNN_DEFAULTS["kernel_size"],
        CNN_DEFAULTS["dropout_rate"],
        CNN_DEFAULTS["learning_rate"],
        CNN_DEFAULTS["batch_size"],
    )

    print("\n=== Running CNN Hyperparameter Experiments ===")
    for group_name, (param_name, values) in experiment_groups.items():
        print(f"\n--- {group_name} ({param_name}) ---")
        for val in values:
            params = CNN_DEFAULTS.copy()
            params[param_name] = val
            config_key = (
                params["conv_filters"],
                params["kernel_size"],
                params["dropout_rate"],
                params["learning_rate"],
                params["batch_size"],
            )

            if config_key in cache:
                metrics = cache[config_key]
            else:
                keras.utils.set_random_seed(seed)
                model = build_cnn(
                    conv_filters=params["conv_filters"],
                    kernel_size=params["kernel_size"],
                    dropout_rate=params["dropout_rate"],
                    learning_rate=params["learning_rate"],
                )
                start = time.perf_counter()
                history = train_cnn(
                    model,
                    data,
                    epochs=epochs,
                    batch_size=params["batch_size"],
                    patience=patience,
                    verbose=0,
                )
                elapsed = time.perf_counter() - start
                eval_res = evaluate_cnn(model, data["x_test"], data["y_test"])

                best_epoch = int(
                    min(range(len(history.history["val_loss"])), key=lambda i: history.history["val_loss"][i])
                )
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

                if config_key == default_key:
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
                f"  {param_name}={str(val):<14} | Params: {metrics['params']:>7} | "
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


def save_results_to_excel(
    cnn_records: list[dict],
    per_class_rows: list[dict],
    output_file: Path = RESULTS_EXCEL,
) -> Path:
    wb = Workbook()

    # Sheet 1: CNN Hyperparameter Experiments
    ws_exp = wb.active
    ws_exp.title = "CNN_Experiments"
    ws_exp.append(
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
    for rec in cnn_records:
        ws_exp.append(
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
    _style_sheet(ws_exp)

    # Sheet 2: Per-Class Metrics for Default CNN
    ws_cls = wb.create_sheet(title="CNN_Per_Class")
    ws_cls.append(["Digit Class", "Precision", "Recall", "F1-Score", "Test Support"])
    for row in per_class_rows:
        ws_cls.append([row["digit"], row["precision"], row["recall"], row["f1_score"], row["support"]])
    _style_sheet(ws_cls)

    wb.save(output_file)
    return output_file


def run_all_experiments(epochs: int = 12, seed: int = 42) -> Path:
    data = load_mnist_data(val_split=0.1, seed=seed)
    cnn_records, per_class_rows = run_cnn_experiments(data, epochs=epochs, seed=seed)
    out_path = save_results_to_excel(cnn_records, per_class_rows, RESULTS_EXCEL)
    print(f"\nSaved Excel experiment report: {out_path}")
    return out_path


if __name__ == "__main__":
    run_all_experiments()
