# Image Reconstruction with DCGAN

Fill in missing parts of an image with a Deep Convolutional GAN.
This started as my engineering final-year project (2019, Keras + Colab) and was rebuilt in 2026
so it runs on current Python and TensorFlow, on a plain laptop CPU.

![MNIST reconstruction](assets/mnist_center.png)

*Top: original test images. Middle: the grey part is hidden from the model. Bottom: the model's reconstruction.*

## How it works, in plain words

1. **Train a GAN.** Two networks play a game. The *generator* turns a list of 100 random numbers
   (a "latent vector", think of it as a recipe) into a 28x28 image. The *discriminator* looks at an
   image and says whether it's real or made up. They train against each other until the
   generator's images look like the dataset.
2. **Reconstruct by searching.** Given a damaged image, we don't retrain anything. We search for the
   recipe whose generated image
   - matches the pixels we *can* still see (the "contextual" loss), and
   - still looks real to the discriminator (the "perceptual" loss).

   We start from several random recipes at once, nudge them with gradient descent, keep the best
   one, and paste its pixels into the hole.

More detail, still in plain words: [docs/how-it-works.md](docs/how-it-works.md).

This is the method from Yeh et al., *Semantic Image Inpainting with Deep Generative Models*
(CVPR 2017).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Reconstruct 8 MNIST test digits with the bundled model (about a minute on CPU)
python -m dcgan_inpaint complete --mask center --out outputs/center.png
```

Masks: `center`, `left`, `right`, `top`, `bottom`, `random` (scattered pixels), `lines` (every other row).

```bash
python -m dcgan_inpaint complete --model-dir pretrained/fashion_mnist --dataset fashion_mnist --mask left
python -m dcgan_inpaint complete --image my_digit.png --invert --mask bottom   # your own image
```

### Web page

[`web/`](web/) is a page that runs the whole thing in your browser with TensorFlow.js: pick a
picture, hide part of it (or paint over it with the mouse), and watch the model fill it in.

```bash
cd web && npm install && npm run dev
```

It's a static site, hosted on AWS (S3 behind Cloudflare) the same way as latentfader:
[docs/deploy-aws.md](docs/deploy-aws.md).

### Python demo app

```bash
pip install gradio
python app.py
```

## Train your own model

```bash
python -m dcgan_inpaint train --dataset mnist --steps 8000
python -m dcgan_inpaint train --dataset fashion_mnist --steps 8000
```

Each run writes to `runs/<dataset>/`: sample grids every 1,000 steps, resumable checkpoints
(stop it and run the same command again to carry on), `config.json`, and the final
`generator.keras` / `discriminator.keras`. 8,000 steps takes about 20 minutes on a 4-core CPU.
Runs are seeded (`--seed`), so the same command gives the same model on the same machine.

Point `complete` or `evaluate` at a run with `--model-dir runs/mnist`.

The bundled models in `pretrained/` were trained this way on a 4-core CPU (8,000 steps each,
about 40 minutes with both running side by side).

### Train faster on a free GPU (Google Colab)

TensorFlow uses a GPU automatically when one is available, so the same commands run much faster on
Colab:

1. Open [colab.research.google.com](https://colab.research.google.com), create a new notebook, and
   choose **Runtime > Change runtime type > T4 GPU**.
2. Run these cells:

   ```bash
   !git clone https://github.com/roshan-raj/Image-Reconstruction-DCGAN.git
   %cd Image-Reconstruction-DCGAN
   !pip install -q -r requirements.txt
   !python -m dcgan_inpaint train --dataset mnist --steps 30000 --batch-size 128
   !python -m dcgan_inpaint complete --model-dir runs/mnist --mask center --out outputs/center.png
   ```

3. Download `runs/mnist/generator.keras` and `discriminator.keras` from the Files panel to keep them.
   Colab deletes its files when the session ends; to resume long runs, point `--out-dir` at a mounted
   Google Drive folder.

### Train on your Mac and update the web page

One command trains a model, scores it, and puts it on the web page:

```bash
tools/train_for_web.sh mnist 20000
```

Details, including Apple Silicon notes: [docs/train-on-mac.md](docs/train-on-mac.md).

Longer runs and bigger batches give sharper samples. The networks are built for 28x28 grayscale
images; larger colour images (for example faces) would need a bigger generator and discriminator,
which is a natural next step for this project.

## Results

Both bundled models were trained for 8,000 steps on CPU. Images the generator makes from random noise:

| MNIST | Fashion-MNIST |
|---|---|
| ![MNIST samples](assets/mnist_generated.png) | ![Fashion-MNIST samples](assets/fashion_generated.png) |

Reconstructions (rows: original, damaged, reconstructed):

**MNIST, bottom half hidden**

![MNIST bottom](assets/mnist_bottom.png)

**Fashion-MNIST, left half hidden**

![Fashion-MNIST left](assets/fashion_left.png)

### Scores

PSNR on the hidden pixels only (higher is better), 32 test images per mask, 600 search steps,
8 restarts. "Naive fill" paints the hole with the average of the visible pixels.

| Mask | MNIST DCGAN | MNIST naive | Fashion DCGAN | Fashion naive |
|---|---|---|---|---|
| center (25% hidden) | **8.75 dB** | 5.16 dB | **14.29 dB** | 7.44 dB |
| left half | **12.64 dB** | 10.33 dB | **13.67 dB** | 9.37 dB |
| bottom half | **11.63 dB** | 9.69 dB | **13.18 dB** | 9.25 dB |
| random 50% of pixels | **20.52 dB** | 9.92 dB | **19.46 dB** | 9.44 dB |

Reproduce with `python -m dcgan_inpaint evaluate --n 32 --iters 600` (add
`--model-dir pretrained/fashion_mnist --dataset fashion_mnist` for clothes).

PSNR rewards safe, blurry guesses, so it undersells a GAN: when the model fills a hidden digit with a
sharp but different digit (a 7 that becomes a 9), the score drops even though the result looks
plausible. The pictures are the better judge.

## Documentation

- [How it works](docs/how-it-works.md): the GAN and the reconstruction search, explained simply
- [Command reference](docs/usage.md): every option of `train`, `complete` and `evaluate`, plus Python usage
- [Train on your Mac](docs/train-on-mac.md): train a better model and put it on the web page
- [Host on AWS](docs/deploy-aws.md): deploy the web page to S3 behind Cloudflare
- [Development](docs/development.md): setup, tests, CI and a map of the code

## Project layout

```
dcgan_inpaint/
  models.py    generator and discriminator
  train.py     training loop, checkpoints, export
  masks.py     mask shapes and loss weights
  inpaint.py   latent-space search that does the reconstruction
  cli.py       train / complete / evaluate commands
app.py         Python demo app (Gradio)
web/           browser demo (React + TensorFlow.js)
sst.config.ts  AWS hosting for the browser demo
tools/         export models for the web; train-and-publish script
pretrained/    small trained models for MNIST and Fashion-MNIST
tests/         pytest suite (runs in CI on every push)
docs/          longer documentation
legacy/        the original 2019 Colab notebook
```

## What changed from the 2019 version

- The original was a Colab notebook that only *generated* digits; the reconstruction step was
  planned but never finished. It's now implemented.
- Ported from Keras 2 / TensorFlow 1 era APIs (`keras.layers.advanced_activations`,
  `tf.train.Saver`, `trainable = False` on a compiled model) to TensorFlow 2 / Keras 3.
- Fixed the "discrepancy between trainable weights" bug by writing an explicit training step.
- Added one-sided label smoothing, seeding, resumable checkpoints, a CLI, an evaluation command,
  tests, CI, a Python demo app and a browser demo.

## Reference

Raymond A. Yeh, Chen Chen, Teck Yian Lim, Alexander G. Schwing, Mark Hasegawa-Johnson, Minh N. Do.
*Semantic Image Inpainting with Deep Generative Models.* CVPR 2017. [arXiv:1607.07539](https://arxiv.org/abs/1607.07539)
