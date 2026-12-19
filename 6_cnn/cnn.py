import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

from data_loader import IMAGE_SHAPE, NUM_CLASSES


def build_cnn(
    input_shape: tuple[int, int, int] = IMAGE_SHAPE,
    conv_filters: tuple[int, ...] = (32, 64),
    kernel_size: tuple[int, int] = (3, 3),
    dense_units: int = 64,
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
    num_classes: int = NUM_CLASSES,
) -> keras.Model:
    """
    Build a simple CNN for MNIST classification:
    Input(28, 28, 1) -> [Conv2D(ReLU, same) -> MaxPooling2D(2x2)]* -> Flatten -> Dense(ReLU) -> Dropout -> Dense(10, Softmax)
    """
    model = keras.Sequential(name="mnist_cnn")
    model.add(keras.Input(shape=input_shape))

    for filters in conv_filters:
        model.add(layers.Conv2D(filters, kernel_size, activation="relu", padding="same"))
        model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    model.add(layers.Flatten())
    model.add(layers.Dense(dense_units, activation="relu"))
    if dropout_rate > 0.0:
        model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_cnn(
    model: keras.Model,
    data: dict[str, np.ndarray],
    epochs: int = 15,
    batch_size: int = 128,
    patience: int = 3,
    verbose: int = 1,
) -> keras.callbacks.History:
    """Train the CNN with EarlyStopping on validation loss."""
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
    )

    return model.fit(
        data["x_train"],
        data["y_train"],
        validation_data=(data["x_val"], data["y_val"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=verbose,
    )


def evaluate_cnn(
    model: keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Evaluate the trained CNN on the test set and compute confusion matrix and report."""
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    y_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    return {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "y_pred": y_pred,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, digits=4),
    }
