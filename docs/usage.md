# Command reference

Everything runs through one command: `python -m dcgan_inpaint <command> [options]`
(or `dcgan-inpaint <command>` after `pip install -e .`). Add `--help` to any command for the full list.

## `train`: train a DCGAN

```bash
python -m dcgan_inpaint train --dataset mnist --steps 8000
```

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | `mnist` | `mnist` (digits) or `fashion_mnist` (clothes). Downloaded automatically the first time. |
| `--steps` | `10000` | Number of training steps (one batch each). |
| `--batch-size` | `64` | Images per step. |
| `--lr` | `0.0002` | Learning rate for both networks (Adam, beta1 = 0.5, as in the DCGAN paper). |
| `--seed` | `42` | Random seed, for repeatable runs. |
| `--out-dir` | `runs/<dataset>` | Where samples, checkpoints and the final models go. |
| `--sample-every` | `1000` | Save an 8x8 grid of generated images this often. |
| `--checkpoint-every` | `1000` | Save a resumable checkpoint this often. |
| `--limit` | all | Train on only the first N images (quick experiments). |
| `--no-resume` | off | Start fresh even if `out-dir` has checkpoints. |

Output folder:

```
runs/mnist/
  config.json             the settings used
  samples/step_001000.png generated images over time, same noise each time so you can compare
  ckpt/                   resumable checkpoints (models + optimizers + step)
  generator.keras         final models, used by `complete` and the demo
  discriminator.keras
```

## `complete`: reconstruct images

```bash
python -m dcgan_inpaint complete --model-dir pretrained/mnist --mask center --n 8
```

| Option | Default | Meaning |
|---|---|---|
| `--model-dir` | `pretrained/mnist` | Folder with `generator.keras` and `discriminator.keras`. |
| `--dataset` | `mnist` | Which test set to sample images from. |
| `--image` | none | Your own image file(s) instead of test images. Resized to 28x28 grayscale. |
| `--invert` | off | Use with `--image` when you have a dark drawing on a light background. |
| `--mask` | `center` | `center`, `left`, `right`, `top`, `bottom`, `random`, `lines`. |
| `--fraction` | `0.25` center, `0.5` random | Share of pixels hidden (for `center` and `random`). |
| `--n` | `8` | How many test images. |
| `--iters` | `1000` | Search steps. More is slower but usually a bit better. |
| `--restarts` | `8` | Random starting recipes per image; the best is kept. |
| `--lr` | `0.05` | Step size of the search. |
| `--weighting` | `uniform` | `uniform`: every visible pixel counts the same. `importance`: pixels next to the hole count more (as in the paper). |
| `--lam` | `0.003` | Weight of the "looks real" loss. |
| `--out` | `outputs/completion.png` | Result grid: original / damaged / reconstructed. |

With test images it also prints the PSNR of the reconstructed hole (higher is better).

## `evaluate`: compare with a naive fill

```bash
python -m dcgan_inpaint evaluate --model-dir pretrained/mnist --n 64 --out results.json
```

Reconstructs `--n` test images for each mask in `--masks` and prints the PSNR on the hidden pixels
for the DCGAN and for a naive fill (the average of the visible pixels).

## Using it from Python

```python
import numpy as np
from dcgan_inpaint.data import load_dataset
from dcgan_inpaint.inpaint import InpaintConfig, complete
from dcgan_inpaint.masks import make_mask
from dcgan_inpaint.train import load_models

generator, discriminator = load_models("pretrained/mnist")
images = load_dataset("mnist", "test", limit=4)          # (4, 28, 28, 1) in [-1, 1]
mask = make_mask("bottom")                                 # 1 = keep, 0 = fill in
result = complete(generator, discriminator, images, mask, InpaintConfig(iters=500))
filled = result["completed"]
```
