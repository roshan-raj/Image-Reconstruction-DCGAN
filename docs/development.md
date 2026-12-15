# Development

## Set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .        # optional: adds the `dcgan-inpaint` command
```

Python 3.10 to 3.13. Everything runs on CPU; a GPU is used automatically if TensorFlow finds one.

## Tests

```bash
pytest -q
```

The suite takes a few seconds. It checks the mask shapes and weights, the model shapes, and a
tiny end-to-end run: train a few steps, save, reload, reconstruct, and confirm the known pixels are
untouched. GitHub Actions runs it on every push and pull request
([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) and also runs a short reconstruction with
the bundled model.

## Code map

| File | What's in it |
|---|---|
| `dcgan_inpaint/data.py` | Loads MNIST / Fashion-MNIST and converts between pixel values (0..255) and model values (-1..1). |
| `dcgan_inpaint/models.py` | The generator and discriminator. |
| `dcgan_inpaint/train.py` | `TrainConfig`, the `DCGAN` class with its training step, checkpoints, `export` and `load_models`. |
| `dcgan_inpaint/masks.py` | Mask shapes and the importance weights used by the reconstruction loss. |
| `dcgan_inpaint/inpaint.py` | `complete()`, the latent-space search, plus `masked_mse` / `psnr`. |
| `dcgan_inpaint/viz.py` | Saves image grids as PNG. |
| `dcgan_inpaint/cli.py` | The `train`, `complete` and `evaluate` commands. |
| `app.py` | Gradio web demo. |

## Updating the bundled models

```bash
python -m dcgan_inpaint train --dataset mnist --steps 8000 --out-dir runs/mnist
cp runs/mnist/generator.keras runs/mnist/discriminator.keras pretrained/mnist/
```

Each pair is about 5 MB, small enough to keep in git.
