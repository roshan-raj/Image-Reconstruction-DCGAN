"""Dataset loading. Images are returned as float32 in [-1, 1], shape (N, 28, 28, 1)."""

from __future__ import annotations

import numpy as np

DATASETS = ("mnist", "fashion_mnist")


def to_model_range(images: np.ndarray) -> np.ndarray:
    """uint8 [0, 255] -> float32 [-1, 1] with a channel axis."""
    x = images.astype("float32") / 127.5 - 1.0
    if x.ndim == 3:
        x = x[..., None]
    return x


def to_pixel_range(images: np.ndarray) -> np.ndarray:
    """float [-1, 1] -> uint8 [0, 255]."""
    return np.clip((np.asarray(images) + 1.0) * 127.5, 0, 255).round().astype("uint8")


def load_dataset(name: str = "mnist", split: str = "train", limit: int | None = None) -> np.ndarray:
    """Load MNIST or Fashion-MNIST through Keras (downloads once, then cached in ~/.keras)."""
    import keras

    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}, choose from {DATASETS}")
    loader = getattr(keras.datasets, name)
    (x_train, _), (x_test, _) = loader.load_data()
    x = x_train if split == "train" else x_test
    if limit:
        x = x[:limit]
    return to_model_range(x)
