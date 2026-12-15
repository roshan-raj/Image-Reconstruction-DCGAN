"""DCGAN generator and discriminator.

The layer layout follows the original 2019 notebook, with small fixes:
- The discriminator returns a raw score (a "logit") instead of a sigmoid probability.
  The loss applies the sigmoid itself, which is more numerically stable.
- Batch normalisation is used in the generator only. Because real and fake images are
  passed to the discriminator separately, batch statistics there would differ between
  the two and leak a shortcut; leaving it out keeps the discriminator simple.

Shapes: images are 28x28 with 1 channel (grayscale), values in [-1, 1].
"""

from __future__ import annotations

import keras
from keras import layers

IMG_SHAPE = (28, 28, 1)
LATENT_DIM = 100


def build_generator(latent_dim: int = LATENT_DIM) -> keras.Model:
    """Noise vector (latent_dim,) -> image (28, 28, 1) in [-1, 1].

    It starts from a small 7x7 "sketch" with 128 channels and doubles the size twice
    (7 -> 14 -> 28). Each convolution after an upsample fills in detail. BatchNorm keeps the
    values in a healthy range while training; ReLU adds non-linearity; tanh at the end
    squeezes pixels into [-1, 1], the same range we scale real images to.
    """
    return keras.Sequential(
        [
            keras.Input(shape=(latent_dim,)),
            layers.Dense(128 * 7 * 7, use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),
            layers.Reshape((7, 7, 128)),
            layers.UpSampling2D(),  # 14x14
            layers.Conv2D(128, 3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),
            layers.UpSampling2D(),  # 28x28
            layers.Conv2D(64, 3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),
            layers.Conv2D(IMG_SHAPE[-1], 3, padding="same", activation="tanh"),
        ],
        name="generator",
    )


def build_discriminator() -> keras.Model:
    """Image (28, 28, 1) -> one logit (higher means "looks real").

    Strided convolutions shrink the image (28 -> 14 -> 7 -> 4) while learning features
    such as strokes and shapes. LeakyReLU lets a little signal through for negative values,
    which keeps gradients flowing to the generator. Dropout stops the discriminator from
    memorising the training images and overpowering the generator.
    """
    return keras.Sequential(
        [
            keras.Input(shape=IMG_SHAPE),
            layers.Conv2D(32, 3, strides=2, padding="same"),  # 14x14
            layers.LeakyReLU(0.2),
            layers.Dropout(0.25),
            layers.Conv2D(64, 3, strides=2, padding="same"),  # 7x7
            layers.LeakyReLU(0.2),
            layers.Dropout(0.25),
            layers.Conv2D(128, 3, strides=2, padding="same"),  # 4x4
            layers.LeakyReLU(0.2),
            layers.Dropout(0.25),
            layers.Conv2D(256, 3, strides=1, padding="same"),
            layers.LeakyReLU(0.2),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(1),
        ],
        name="discriminator",
    )
