"""
data_loader.py
──────────────
Load, preprocess, and explore the MNIST dataset.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import to_categorical


def load_mnist():
    """
    Load the MNIST dataset and return raw + processed splits.

    Returns
    -------
    dict with keys:
        x_train, y_train, x_test, y_test          – processed (flattened, normalised, one-hot)
        x_train_raw, y_train_raw, x_test_raw, y_test_raw  – original for visualisation
    """
    (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = (
        tf.keras.datasets.mnist.load_data()
    )

    # Flatten 28×28 → 784 and normalise to [0, 1]
    x_train = x_train_raw.reshape(-1, 784).astype("float32") / 255.0
    x_test = x_test_raw.reshape(-1, 784).astype("float32") / 255.0

    # One-hot encode labels
    y_train = to_categorical(y_train_raw, 10)
    y_test = to_categorical(y_test_raw, 10)

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "x_train_raw": x_train_raw,
        "y_train_raw": y_train_raw,
        "x_test_raw": x_test_raw,
        "y_test_raw": y_test_raw,
    }


def get_dataset_info(data: dict) -> dict:
    """Return quick stats about the loaded dataset."""
    return {
        "train_samples": len(data["x_train"]),
        "test_samples": len(data["x_test"]),
        "image_shape": "28 × 28",
        "num_classes": 10,
        "pixel_range": "0 – 255 → normalised to 0 – 1",
    }
