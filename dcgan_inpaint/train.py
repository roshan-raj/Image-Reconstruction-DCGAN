"""DCGAN training loop (TensorFlow 2 / Keras 3).

Plain-English version of what happens each step:
1. Show the discriminator some real images and some fakes from the generator,
   and teach it to tell them apart.
2. Teach the generator to make fakes that the discriminator calls "real".
Repeat until the fakes look like the dataset.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from .data import load_dataset
from .models import LATENT_DIM, build_discriminator, build_generator
from .viz import save_grid


@dataclass
class TrainConfig:
    dataset: str = "mnist"
    steps: int = 10_000
    batch_size: int = 64
    lr: float = 2e-4
    beta1: float = 0.5
    label_smoothing: float = 0.1  # real labels become 0.9: keeps D from getting overconfident
    latent_dim: int = LATENT_DIM
    seed: int = 42
    out_dir: str = "runs/mnist"
    sample_every: int = 1_000
    checkpoint_every: int = 1_000
    limit: int | None = None  # use only the first N training images (handy for quick tests)
    log_every: int = 100


def set_seed(seed: int) -> None:
    keras.utils.set_random_seed(seed)  # seeds Python, NumPy and TensorFlow


class DCGAN:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.generator = build_generator(cfg.latent_dim)
        self.discriminator = build_discriminator()
        self.g_opt = keras.optimizers.Adam(cfg.lr, beta_1=cfg.beta1)
        self.d_opt = keras.optimizers.Adam(cfg.lr, beta_1=cfg.beta1)
        self.bce = keras.losses.BinaryCrossentropy(from_logits=True)
        self.step = tf.Variable(0, dtype=tf.int64, trainable=False)
        self.ckpt = tf.train.Checkpoint(
            generator=self.generator,
            discriminator=self.discriminator,
            g_opt=self.g_opt,
            d_opt=self.d_opt,
            step=self.step,
        )

    @tf.function
    def train_step(self, real: tf.Tensor) -> dict[str, tf.Tensor]:
        batch = tf.shape(real)[0]
        z = tf.random.normal((batch, self.cfg.latent_dim))
        real_labels = tf.ones((batch, 1)) * (1.0 - self.cfg.label_smoothing)
        fake_labels = tf.zeros((batch, 1))

        # 1) discriminator
        with tf.GradientTape() as tape:
            fake = self.generator(z, training=True)
            real_logits = self.discriminator(real, training=True)
            fake_logits = self.discriminator(fake, training=True)
            d_loss = 0.5 * (self.bce(real_labels, real_logits) + self.bce(fake_labels, fake_logits))
        grads = tape.gradient(d_loss, self.discriminator.trainable_variables)
        self.d_opt.apply_gradients(zip(grads, self.discriminator.trainable_variables))

        # 2) generator (wants D to say "real" for its fakes)
        with tf.GradientTape() as tape:
            fake = self.generator(z, training=True)
            fake_logits = self.discriminator(fake, training=True)
            g_loss = self.bce(tf.ones((batch, 1)), fake_logits)
        grads = tape.gradient(g_loss, self.generator.trainable_variables)
        self.g_opt.apply_gradients(zip(grads, self.generator.trainable_variables))

        d_acc = 0.5 * (
            tf.reduce_mean(tf.cast(real_logits > 0, tf.float32))
            + tf.reduce_mean(tf.cast(fake_logits <= 0, tf.float32))
        )
        self.step.assign_add(1)
        return {"d_loss": d_loss, "g_loss": g_loss, "d_acc": d_acc}


def train(cfg: TrainConfig, resume: bool = True) -> DCGAN:
    set_seed(cfg.seed)
    out = Path(cfg.out_dir)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    x = load_dataset(cfg.dataset, "train", cfg.limit)
    ds = (
        tf.data.Dataset.from_tensor_slices(x)
        .shuffle(min(len(x), 60_000), seed=cfg.seed, reshuffle_each_iteration=True)
        .repeat()
        .batch(cfg.batch_size, drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )

    gan = DCGAN(cfg)
    manager = tf.train.CheckpointManager(gan.ckpt, out / "ckpt", max_to_keep=2)
    if resume and manager.latest_checkpoint:
        gan.ckpt.restore(manager.latest_checkpoint)
        print(f"resumed from {manager.latest_checkpoint} at step {int(gan.step)}")

    fixed_z = np.random.default_rng(cfg.seed).normal(size=(64, cfg.latent_dim)).astype("float32")
    t0 = time.time()
    it = iter(ds)
    while int(gan.step) < cfg.steps:
        m = gan.train_step(next(it))
        s = int(gan.step)
        if s % cfg.log_every == 0 or s == cfg.steps:
            print(
                f"step {s:>6}/{cfg.steps}  D loss {float(m['d_loss']):.3f}  "
                f"D acc {100 * float(m['d_acc']):5.1f}%  G loss {float(m['g_loss']):.3f}  "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )
        if s % cfg.sample_every == 0 or s == cfg.steps:
            imgs = gan.generator(fixed_z, training=False).numpy()
            save_grid(imgs, out / "samples" / f"step_{s:06d}.png", 8, 8, scale=2)
        if s % cfg.checkpoint_every == 0 or s == cfg.steps:
            manager.save(checkpoint_number=s)

    export(gan, out)
    return gan


def export(gan: DCGAN, out: Path) -> None:
    """Save inference-ready models (what `complete` and the demo load)."""
    gan.generator.save(out / "generator.keras")
    gan.discriminator.save(out / "discriminator.keras")
    print(f"saved {out / 'generator.keras'} and {out / 'discriminator.keras'}")


def load_models(model_dir: str | Path) -> tuple[keras.Model, keras.Model]:
    model_dir = Path(model_dir)
    g = keras.models.load_model(model_dir / "generator.keras", compile=False)
    d = keras.models.load_model(model_dir / "discriminator.keras", compile=False)
    return g, d
