import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras

IMAGE_SHAPE = (28, 28)
INPUT_DIM = IMAGE_SHAPE[0] * IMAGE_SHAPE[1]  # 784 features per flattened image
NUM_CLASSES = 10


def load_mnist_data(val_split: float = 0.1, seed: int = 42) -> dict[str, np.ndarray]:
    #Load MNIST, normalize pixel intensities to [0, 1], flatten to 784D, and split validation set.


    (x_train_full, y_train_full), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Scale integer pixel values [0, 255] -> float32 [0.0, 1.0] for stable gradients
    # and compatibility with the sigmoid output of the autoencoder.
    x_train_full = x_train_full.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Flatten 28x28 grayscale images into 1D vectors of length 784 for Dense layers.
    x_train_full = x_train_full.reshape(-1, INPUT_DIM)
    x_test = x_test.reshape(-1, INPUT_DIM)

    # Stratified split keeps class frequencies balanced across train and validation sets.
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
