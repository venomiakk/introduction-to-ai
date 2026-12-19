import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras

IMAGE_SHAPE = (28, 28, 1)  # Height, Width, Channels (1 = grayscale)
NUM_CLASSES = 10


def load_mnist_data(val_split: float = 0.1, seed: int = 42) -> dict[str, np.ndarray]:
    """Load MNIST, normalize pixels to [0, 1], add channel dim, and split validation set."""
    (x_train_full, y_train_full), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Scale pixel values from [0, 255] to float32 [0.0, 1.0] for stable gradient descent.
    x_train_full = x_train_full.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Conv2D expects 4D input: (samples, height, width, channels).
    # Unlike an MLP, we keep the 2D spatial layout instead of flattening to 784.
    x_train_full = np.expand_dims(x_train_full, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    # Stratified split preserves equal class proportions in train and validation sets.
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=val_split,
        stratify=y_train_full,
        random_state=seed,
    )

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "x_test": x_test,
        "y_test": y_test,
    }
