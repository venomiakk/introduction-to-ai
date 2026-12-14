import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from data import INPUT_DIM


def build_autoencoder(
    input_dim: int = INPUT_DIM,
    hidden_units: tuple[int, ...] = (256, 64),
    latent_dim: int = 32,
    learning_rate: float = 1e-3,
    loss: str = "mse",
) -> tuple[keras.Model, keras.Model, keras.Model]:
    """
        Encoder: 784 -> 256 (ReLU) -> 64 (ReLU) -> latent_dim (Linear)
        Decoder: latent_dim -> 64 (ReLU) -> 256 (ReLU) -> 784 (Sigmoid)
    """
    # --- Encoder ---
    encoder_input = keras.Input(shape=(input_dim,), name="encoder_input")
    x = encoder_input
    for idx, units in enumerate(hidden_units, start=1):
        x = layers.Dense(units, activation="relu", name=f"enc_dense_{idx}")(x)

    # Linear activation on the bottleneck
    latent = layers.Dense(latent_dim, activation="linear", name="latent_space")(x)
    encoder = keras.Model(inputs=encoder_input, outputs=latent, name="mnist_encoder")

    # --- Decoder (mirror of the encoder) ---
    decoder_input = keras.Input(shape=(latent_dim,), name="decoder_input")
    y = decoder_input
    for idx, units in enumerate(reversed(hidden_units), start=1):
        y = layers.Dense(units, activation="relu", name=f"dec_dense_{idx}")(y)

    reconstructed = layers.Dense(input_dim, activation="sigmoid", name="reconstruction")(y)
    decoder = keras.Model(inputs=decoder_input, outputs=reconstructed, name="mnist_decoder")

    # --- Full Autoencoder ---
    autoencoder_output = decoder(encoder(encoder_input))
    autoencoder = keras.Model(
        inputs=encoder_input,
        outputs=autoencoder_output,
        name=f"mnist_fc_autoencoder_d{latent_dim}",
    )

    autoencoder.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=["mse", "mae"],
    )
    return autoencoder, encoder, decoder


def train_autoencoder(
    autoencoder: keras.Model,
    data: dict[str, np.ndarray],
    epochs: int = 30,
    batch_size: int = 128,
    patience: int = 4,
    verbose: int = 1,
) -> keras.callbacks.History:
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
    )

    return autoencoder.fit(
        data["x_train"],
        data["x_train"],
        validation_data=(data["x_val"], data["x_val"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=verbose,
    )


def evaluate_autoencoder(
    autoencoder: keras.Model,
    encoder: keras.Model,
    x_test: np.ndarray,
) -> dict:
    test_loss, test_mse, test_mae = autoencoder.evaluate(x_test, x_test, verbose=0)
    reconstructed = autoencoder.predict(x_test, verbose=0)
    latent_codes = encoder.predict(x_test, verbose=0)

    return {
        "test_loss": float(test_loss),
        "test_mse": float(test_mse),
        "test_mae": float(test_mae),
        "reconstructed": reconstructed,
        "latent_codes": latent_codes,
    }
