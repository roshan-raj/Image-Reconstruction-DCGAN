"""End-to-end smoke test: tiny training run, export, reload, reconstruct."""

import numpy as np

from dcgan_inpaint.data import to_model_range, to_pixel_range
from dcgan_inpaint.inpaint import InpaintConfig, complete, masked_mse
from dcgan_inpaint.masks import make_mask
from dcgan_inpaint.models import build_discriminator, build_generator
from dcgan_inpaint.train import DCGAN, TrainConfig, export, load_models


def test_model_shapes():
    g, d = build_generator(), build_discriminator()
    z = np.zeros((2, 100), "float32")
    img = g(z).numpy()
    assert img.shape == (2, 28, 28, 1)
    assert img.min() >= -1 and img.max() <= 1
    assert d(img).shape == (2, 1)


def test_pixel_range_roundtrip():
    x = np.arange(256, dtype="uint8").reshape(1, 16, 16)
    assert np.array_equal(to_pixel_range(to_model_range(x))[..., 0], x)


def test_train_export_reload_and_complete(tmp_path):
    cfg = TrainConfig(steps=3, batch_size=8)
    gan = DCGAN(cfg)
    real = np.random.default_rng(0).uniform(-1, 1, (8, 28, 28, 1)).astype("float32")
    for _ in range(cfg.steps):
        metrics = gan.train_step(real)
    assert all(np.isfinite(float(v)) for v in metrics.values())
    assert int(gan.step) == 3

    export(gan, tmp_path)
    g, d = load_models(tmp_path)

    images = real[:2]
    mask = make_mask("center")
    res = complete(g, d, images, mask, InpaintConfig(iters=5, restarts=2))
    out = res["completed"]
    assert out.shape == images.shape
    # known pixels must be untouched
    np.testing.assert_allclose(out * mask, images * mask, atol=1e-6)
    assert np.isfinite(masked_mse(out, images, mask))


def test_restarts_pick_lowest_loss(tmp_path):
    g, d = build_generator(), build_discriminator()
    images = np.zeros((1, 28, 28, 1), "float32")
    one = complete(g, d, images, make_mask("left"), InpaintConfig(iters=3, restarts=1, seed=1))
    many = complete(g, d, images, make_mask("left"), InpaintConfig(iters=3, restarts=6, seed=1))
    assert many["loss"][0] <= one["loss"][0] + 1e-5
