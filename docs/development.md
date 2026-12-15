# Development

## Set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .        # optional: adds the `dcgan-inpaint` command
```

Python 3.11 to 3.13. Everything runs on CPU; a GPU is used automatically if TensorFlow finds one.

## Tests

```bash
pytest -q
```

The suite takes a few seconds. It checks the mask shapes and weights, the model shapes, and a
tiny end-to-end run: train a few steps, save, reload, reconstruct, and confirm the known pixels are
untouched. GitHub Actions runs it on every push and pull request
([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) and also runs a short reconstruction with
the bundled model.

The web page has its own tests (`pnpm install && pnpm test`). They load the exported models and check that
the browser generator and discriminator give the same numbers as Python (saved in each model
folder's `check.json`), that reconstruction keeps the visible pixels, and that the page renders.
CI runs them too, along with a type check and a production build.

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
| `app.py` | Python demo app (Gradio). |
| `web/` | Browser demo; see [web/README.md](../web/README.md). |
| `tools/export_web.py` | Writes the models in the format the browser demo reads. |
| `tools/train_for_web.sh` | Train, score, copy to `pretrained/` and export for the web, in one go. |
| `sst.config.ts` | AWS hosting for the browser demo; see [deploy-aws.md](deploy-aws.md). |

## Updating the bundled models

```bash
tools/train_for_web.sh mnist 20000
```

This trains, copies the result to `pretrained/mnist/` and exports it to `web/public/models/mnist/`.
See [train-on-mac.md](train-on-mac.md). Each pair is about 5 MB, small enough to keep in git.
