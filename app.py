"""Small web demo: pick an image, choose what to hide, watch the DCGAN fill it back in.

    pip install -r requirements.txt gradio
    python app.py
"""

from __future__ import annotations

import os
from functools import lru_cache

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import gradio as gr
import numpy as np
from PIL import Image

from dcgan_inpaint.data import load_dataset, to_model_range, to_pixel_range
from dcgan_inpaint.inpaint import InpaintConfig, complete
from dcgan_inpaint.masks import MASK_TYPES, make_mask
from dcgan_inpaint.train import load_models

MODELS = {"MNIST digits": ("pretrained/mnist", "mnist"), "Fashion-MNIST clothes": ("pretrained/fashion_mnist", "fashion_mnist")}


@lru_cache(maxsize=None)
def _models(name: str):
    return load_models(MODELS[name][0])


@lru_cache(maxsize=None)
def _test_images(name: str) -> np.ndarray:
    return load_dataset(MODELS[name][1], "test", limit=2_000)


def _big(x: np.ndarray) -> Image.Image:
    return Image.fromarray(to_pixel_range(x)[..., 0], mode="L").resize((224, 224), Image.NEAREST)


def random_image(name: str) -> Image.Image:
    imgs = _test_images(name)
    return _big(imgs[np.random.randint(len(imgs))])


def reconstruct(name: str, image, mask_kind: str, fraction: float, iters: int, invert: bool):
    if image is None:
        raise gr.Error("Pick or upload an image first.")
    arr = np.array(Image.fromarray(image).convert("L").resize((28, 28)))
    x = to_model_range(arr[None])
    if invert:
        x = -x
    mask = make_mask(mask_kind, fraction=fraction, rng=np.random.default_rng(0))
    g, d = _models(name)
    res = complete(g, d, x, mask, InpaintConfig(iters=int(iters), restarts=8))
    damaged = x * mask + (1 - mask) * -0.2
    return _big(damaged[0]), _big(res["completed"][0])


def build() -> gr.Blocks:
    with gr.Blocks(title="DCGAN image reconstruction") as demo:
        gr.Markdown(
            "## DCGAN image reconstruction\n"
            "Hide part of an image, then let the DCGAN search for the picture that fits what's left."
        )
        with gr.Row():
            with gr.Column():
                model = gr.Dropdown(list(MODELS), value="MNIST digits", label="Model")
                image = gr.Image(type="numpy", label="Input image", image_mode="L")
                pick = gr.Button("Random test image")
                mask = gr.Dropdown(list(MASK_TYPES), value="center", label="What to hide")
                fraction = gr.Slider(0.1, 0.9, value=0.3, step=0.05, label="How much to hide (center / random masks)")
                iters = gr.Slider(100, 2000, value=600, step=100, label="Search steps")
                invert = gr.Checkbox(False, label="Invert colours (dark drawing on light background)")
                run = gr.Button("Reconstruct", variant="primary")
            with gr.Column():
                damaged = gr.Image(label="Damaged")
                result = gr.Image(label="Reconstructed")
        pick.click(random_image, model, image)
        run.click(reconstruct, [model, image, mask, fraction, iters, invert], [damaged, result])
    return demo


if __name__ == "__main__":
    build().launch()
