import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

from data import INPUT_DIM, NUM_CLASSES


def build_classifier(
    input_dim: int = INPUT_DIM,
    hidden_units: tuple[int, ...] = (256, 128),
    dropout_rate: float = 0.2,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """
    Input(784) -> [Dense(ReLU) -> Dropout]* -> Dense(10, Softmax).
    """
    inputs = keras.Input(shape=(input_dim,), name="image_flat")
    x = inputs

    for idx, units in enumerate(hidden_units, start=1):
        x = layers.Dense(units, activation="relu", name=f"dense_{idx}")(x)
        if dropout_rate > 0.0:
            x = layers.Dropout(dropout_rate, name=f"dropout_{idx}")(x)

    # Softmax -> probability distribution
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probs")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="mnist_fc_classifier")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_classifier(
    model: keras.Model,
    data: dict[str, np.ndarray],
    epochs: int = 25,
    batch_size: int = 128,
    patience: int = 4,
    verbose: int = 1,
) -> keras.callbacks.History:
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


def evaluate_classifier(
    model: keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    y_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=4)

    return {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "y_probs": y_probs,
        "y_pred": y_pred,
        "confusion_matrix": cm,
        "classification_report": report,
    }
