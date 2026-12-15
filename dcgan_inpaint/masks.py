"""Masks say which pixels we still have. 1 = known pixel, 0 = missing (to be reconstructed)."""

from __future__ import annotations

import numpy as np

MASK_TYPES = ("center", "left", "right", "top", "bottom", "random", "lines")


DEFAULT_FRACTION = {"center": 0.25, "random": 0.5}


def make_mask(kind: str = "center", size: int = 28, *, fraction: float | None = None, rng=None) -> np.ndarray:
    """Return a (size, size, 1) float32 mask.

    fraction: share of pixels to hide, used by "center" (a square hole) and "random"
    (scattered pixels). Defaults: 0.25 for center, 0.5 for random. Other masks hide a
    fixed half (or every other row, for "lines").
    """
    rng = rng or np.random.default_rng()
    if fraction is None:
        fraction = DEFAULT_FRACTION.get(kind, 0.5)
    m = np.ones((size, size), dtype="float32")
    half = size // 2
    if kind == "center":
        s = int(round(size * np.sqrt(fraction) / 2))  # square covering ~fraction of the image
        m[half - s : half + s, half - s : half + s] = 0
    elif kind == "left":
        m[:, :half] = 0
    elif kind == "right":
        m[:, half:] = 0
    elif kind == "top":
        m[:half, :] = 0
    elif kind == "bottom":
        m[half:, :] = 0
    elif kind == "random":
        m = (rng.random((size, size)) > fraction).astype("float32")
    elif kind == "lines":
        m[::2, :] = 0  # every other row missing
    else:
        raise ValueError(f"unknown mask {kind!r}, choose from {MASK_TYPES}")
    return m[..., None]


def uniform_weights(mask: np.ndarray) -> np.ndarray:
    """Every known pixel counts the same; missing pixels count 0."""
    return np.asarray(mask, dtype="float32")


def importance_weights(mask: np.ndarray, window: int = 7) -> np.ndarray:
    """Known pixels near the hole matter more (Yeh et al. 2017, eq. 2).

    Weight of a known pixel = share of its neighbours (window x window) that are missing.
    Missing pixels get weight 0.
    """
    m = mask[..., 0] if mask.ndim == 3 else mask
    missing = 1.0 - m
    pad = window // 2
    padded = np.pad(missing, pad)
    h, w = m.shape
    acc = np.zeros_like(m)
    for dy in range(window):
        for dx in range(window):
            acc += padded[dy : dy + h, dx : dx + w]
    weights = m * acc / (window * window)
    return weights[..., None].astype("float32")
