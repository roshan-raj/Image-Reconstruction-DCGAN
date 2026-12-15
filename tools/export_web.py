"""Export the trained models and a few test images for the browser demo (web/).

    python tools/export_web.py                              # both bundled models
    python tools/export_web.py --dataset mnist --model-dir runs/mnist   # one model you trained

For each dataset this writes to web/public/models/<dataset>/:
  weights.bin    every layer's weights as little-endian float32, back to back
  manifest.json  which layer each block of numbers belongs to, and its shape
  samples.bin    64 test images, 28x28 uint8 each, shown as examples on the page
  check.json     a fixed input and the generator's output for it, so
                 the web tests (web/src/lib/inpaint.test.ts) can confirm the browser model
                 gives the same numbers as this one
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import keras  # noqa: E402
import numpy as np  # noqa: E402

from dcgan_inpaint.data import to_pixel_range  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("mnist", "fashion_mnist")


def export_model(model: keras.Model, offset: int, chunks: list[bytes]) -> tuple[list[dict], int]:
    """Append each layer's weights to `chunks`; return the layer list for the manifest."""
    layers = []
    for layer in model.layers:
        weights = layer.get_weights()  # Keras order, e.g. BatchNorm: gamma, beta, moving mean, moving var
        if not weights:
            continue
        entries = []
        for w in weights:
            data = np.asarray(w, dtype="<f4").tobytes()
            entries.append({"shape": list(w.shape), "offset": offset, "length": len(data) // 4})
            chunks.append(data)
            offset += len(data)
        layers.append({"name": layer.name, "class": type(layer).__name__, "weights": entries})
    return layers, offset


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", choices=DATASETS, nargs="+", default=list(DATASETS))
    p.add_argument("--model-dir", default=None,
                   help="folder with generator.keras and discriminator.keras (default: pretrained/<dataset>); "
                        "only with a single --dataset")
    p.add_argument("--out", default=str(ROOT / "web/public/models"))
    p.add_argument("--samples", type=int, default=64)
    a = p.parse_args()
    if a.model_dir and len(a.dataset) != 1:
        p.error("--model-dir needs exactly one --dataset")

    for name in a.dataset:
        model_dir = Path(a.model_dir) if a.model_dir else ROOT / "pretrained" / name
        out = Path(a.out) / name
        out.mkdir(parents=True, exist_ok=True)
        g = keras.models.load_model(Path(model_dir) / "generator.keras", compile=False)
        d = keras.models.load_model(Path(model_dir) / "discriminator.keras", compile=False)

        chunks: list[bytes] = []
        g_layers, offset = export_model(g, 0, chunks)
        d_layers, offset = export_model(d, offset, chunks)
        (out / "weights.bin").write_bytes(b"".join(chunks))
        manifest = {"latent_dim": int(g.input_shape[-1]), "generator": g_layers, "discriminator": d_layers}
        (out / "manifest.json").write_text(json.dumps(manifest))

        (x_test, _) = getattr(keras.datasets, name).load_data()[1]
        idx = np.random.default_rng(0).choice(len(x_test), a.samples, replace=False)
        (out / "samples.bin").write_bytes(x_test[idx].astype("uint8").tobytes())

        z = np.random.default_rng(1).normal(size=(2, manifest["latent_dim"])).astype("float32")
        gen = g(z, training=False).numpy()
        score = d(gen, training=False).numpy()
        check = {
            "z": z.tolist(),
            "generated": to_pixel_range(gen)[..., 0].tolist(),
            "generated_raw_first_row": gen[0, 14, :, 0].tolist(),
            "discriminator_logits": score[:, 0].tolist(),
        }
        (out / "check.json").write_text(json.dumps(check))
        size = (out / "weights.bin").stat().st_size / 1e6
        print(f"{name}: {size:.1f} MB of weights, {a.samples} samples -> {out}")


if __name__ == "__main__":
    main()
