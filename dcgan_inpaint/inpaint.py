"""Image reconstruction by searching the generator's latent space.

The generator turns a 100-number "recipe" z into an image. To fix a damaged
image we look for the recipe whose image (a) matches the pixels we still have
and (b) the discriminator thinks looks real. Then we keep our known pixels and
take the generator's guess for the missing ones.

Reference: Yeh et al., "Semantic Image Inpainting with Deep Generative Models", CVPR 2017.
"""

from __future__ import annotations

from dataclasses import dataclass

import keras
import numpy as np
import tensorflow as tf

from .masks import importance_weights, uniform_weights

WEIGHTINGS = ("uniform", "importance")


@dataclass
class InpaintConfig:
    iters: int = 1_000
    lr: float = 0.05
    lam: float = 0.003  # weight of the "looks real" (perceptual) loss
    restarts: int = 8  # random starting points per image; the best one wins
    weighting: str = "uniform"  # "uniform" or "importance" (the paper's near-the-hole weighting)
    seed: int = 0


def complete(
    generator: keras.Model,
    discriminator: keras.Model,
    images: np.ndarray,
    masks: np.ndarray,
    cfg: InpaintConfig | None = None,
    verbose: bool = False,
) -> dict[str, np.ndarray]:
    """Reconstruct the missing pixels.

    images: (N, 28, 28, 1) in [-1, 1]; masks: (N, 28, 28, 1) or (28, 28, 1), 1 = known.
    Returns dict with "completed" (known pixels kept, holes filled), "generated"
    (the raw generator output) and "loss" (final loss per image).
    """
    cfg = cfg or InpaintConfig()
    images = np.asarray(images, dtype="float32")
    n = len(images)
    masks = np.broadcast_to(np.asarray(masks, dtype="float32"), images.shape).copy()
    # How much each known pixel counts in the contextual loss. The paper weights pixels
    # near the hole more; on 28x28 MNIST, treating all known pixels equally scored better
    # (see the Results section of the README), so that's the default.
    if cfg.weighting not in WEIGHTINGS:
        raise ValueError(f"unknown weighting {cfg.weighting!r}, choose from {WEIGHTINGS}")
    weight_fn = importance_weights if cfg.weighting == "importance" else uniform_weights
    weights = np.stack([weight_fn(m) for m in masks])

    k = cfg.restarts
    latent_dim = generator.input_shape[-1]
    # Repeat every image k times so all restarts run in one batch.
    y = tf.constant(np.repeat(images, k, axis=0))
    w = tf.constant(np.repeat(weights, k, axis=0))
    rng = np.random.default_rng(cfg.seed)
    z = tf.Variable(rng.normal(size=(n * k, latent_dim)).astype("float32"))
    opt = keras.optimizers.Adam(cfg.lr)

    # tf.function compiles these into a TensorFlow graph, which runs much faster than
    # calling the models eagerly 1,000 times. training=False freezes BatchNorm/Dropout:
    # we only move z, never the network weights.
    @tf.function
    def losses():
        g = generator(z, training=False)
        # Contextual loss: weighted L1 distance on the pixels we know (weights are 0 in the hole).
        contextual = tf.reduce_sum(tf.abs(w * (g - y)), axis=[1, 2, 3])
        # Perceptual loss: small when the discriminator thinks G(z) looks real.
        perceptual = tf.nn.softplus(-discriminator(g, training=False)[:, 0])  # = -log D(G(z))
        return contextual + cfg.lam * perceptual

    @tf.function
    def step():
        with tf.GradientTape() as tape:
            per_sample = losses()
            total = tf.reduce_sum(per_sample)
        opt.apply_gradients([(tape.gradient(total, z), z)])
        return per_sample

    for i in range(cfg.iters):
        per_sample = step()
        if verbose and (i % 200 == 0 or i == cfg.iters - 1):
            print(f"  iter {i:>5}  mean loss {float(tf.reduce_mean(per_sample)):.4f}", flush=True)

    # Pick the restart with the lowest final loss for each image.
    final = losses().numpy().reshape(n, k)
    best = final.argmin(axis=1)
    gen = generator(z, training=False).numpy().reshape(n, k, *images.shape[1:])
    gen = gen[np.arange(n), best]
    # Keep the pixels we had; take only the missing ones from the generator.
    completed = masks * images + (1.0 - masks) * gen
    return {"completed": completed, "generated": gen, "loss": final[np.arange(n), best]}


def masked_mse(a: np.ndarray, b: np.ndarray, masks: np.ndarray) -> float:
    """Mean squared error over the missing pixels only, on a 0..1 scale."""
    missing = 1.0 - np.broadcast_to(masks, a.shape)
    diff = ((a - b) / 2.0) ** 2 * missing  # [-1,1] -> [0,1] scale
    return float(diff.sum() / max(missing.sum(), 1.0))


def psnr(mse: float) -> float:
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))
