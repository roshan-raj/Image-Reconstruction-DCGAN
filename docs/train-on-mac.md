# Train a model on your Mac

The bundled models were trained for only 8,000 steps on a small cloud CPU. Training longer gives
sharper digits and clothes, and a Mac is plenty for that: these are small networks and 28x28 images.

## One-time setup

You need Python 3.11 to 3.13 (check with `python3 --version`; `brew install python@3.13` if not) and,
for the web page, Node 20 or newer (`brew install node`).

```bash
git clone https://github.com/roshan-raj/Image-Reconstruction-DCGAN.git
cd Image-Reconstruction-DCGAN
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
(cd web && npm install)
```

TensorFlow ships a ready-made build for Apple Silicon (M1 to M4), so `pip install` is all it needs.
It trains on the CPU cores. There is an Apple plug-in called `tensorflow-metal` for the Mac's GPU,
but it hasn't kept up with recent TensorFlow versions, so leave it out; the CPU is fast enough here.

## Train and update the web page: one command

```bash
source .venv/bin/activate
tools/train_for_web.sh mnist 20000            # digits
tools/train_for_web.sh fashion_mnist 30000    # clothes
```

The second number is how many training steps to run. The script:

1. trains in `runs/<dataset>/`, saving a checkpoint every 1,000 steps and a grid of sample images in
   `runs/<dataset>/samples/` so you can watch it improve;
2. scores the new model on 32 test images, the same way as the table in the README;
3. copies it into `pretrained/<dataset>/`, where the command line tool and the Gradio app look;
4. exports it to `web/public/models/<dataset>/` and runs the web tests, which check the browser
   copy gives the same numbers as the Python model.

You can stop it with **Ctrl+C** at any time. Running the same command again carries on from the last
checkpoint, so a long run can be done over a few evenings. To start over from scratch, delete
`runs/<dataset>/`. To train for longer later, run it again with a bigger number: `20000` then `40000`
trains another 20,000 steps.

Keep the Mac awake while it trains: `caffeinate -i tools/train_for_web.sh mnist 20000`.

## See it, then publish it

```bash
cd web && npm run dev        # opens a local copy of the page, usually at http://localhost:5173
```

If you like the result, commit the changed files in `pretrained/` and `web/public/models/`, and
redeploy the page ([deploy-aws.md](deploy-aws.md)). If you don't, `git checkout pretrained web/public/models`
puts the old models back.

## Doing the steps by hand

```bash
python -m dcgan_inpaint train --dataset mnist --steps 20000
python -m dcgan_inpaint evaluate --model-dir runs/mnist --n 32 --iters 600
python tools/export_web.py --dataset mnist --model-dir runs/mnist
```

`export_web.py` reads `pretrained/<dataset>/` unless you pass `--model-dir`.

## Ideas for better models

- **More steps.** The biggest win. Look at the sample grids: when they stop improving, stop.
- **Bigger batches** (`--batch-size 128`) give smoother training.
- **A different seed** (`--seed 7`) gives a different model; GAN training is luck-sensitive, so
  trying two or three and keeping the best-scoring one is normal practice.

The page and the export expect the same network shape as `dcgan_inpaint/models.py`. If you change
the layers there, update `web/src/lib/inpaint.ts` to match; the web tests will tell you if they differ.
