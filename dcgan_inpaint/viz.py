"""Save image grids as PNG without needing matplotlib."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .data import to_pixel_range


def make_grid(images: np.ndarray, rows: int, cols: int, pad: int = 2, scale: int = 1) -> Image.Image:
    """images: (N, H, W, 1) in [-1, 1] -> one grayscale PIL image laid out row by row."""
    imgs = to_pixel_range(images)[..., 0]
    n, h, w = imgs.shape
    canvas = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad), 255, dtype="uint8")
    for i in range(min(n, rows * cols)):
        r, c = divmod(i, cols)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        canvas[y : y + h, x : x + w] = imgs[i]
    img = Image.fromarray(canvas, mode="L")
    if scale > 1:
        img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    return img


def save_grid(images: np.ndarray, path: str | Path, rows: int, cols: int, scale: int = 1) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    make_grid(images, rows, cols, scale=scale).save(path)
    return path
