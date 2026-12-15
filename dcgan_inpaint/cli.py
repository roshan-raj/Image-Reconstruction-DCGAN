"""Command line: `python -m dcgan_inpaint {train,complete,evaluate} ...`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _cmd_train(a: argparse.Namespace) -> None:
    from .train import TrainConfig, train

    cfg = TrainConfig(
        dataset=a.dataset,
        steps=a.steps,
        batch_size=a.batch_size,
        lr=a.lr,
        seed=a.seed,
        out_dir=a.out_dir or f"runs/{a.dataset}",
        sample_every=a.sample_every,
        checkpoint_every=a.checkpoint_every,
        limit=a.limit,
        log_every=a.log_every,
    )
    train(cfg, resume=not a.no_resume)


def _load_inputs(a: argparse.Namespace) -> np.ndarray:
    from .data import load_dataset, to_model_range

    if a.image:
        from PIL import Image

        imgs = [np.array(Image.open(p).convert("L").resize((28, 28))) for p in a.image]
        x = to_model_range(np.stack(imgs))
        if a.invert:  # MNIST digits are white on black
            x = -x
        return x
    x = load_dataset(a.dataset, "test")
    idx = np.random.default_rng(a.seed).choice(len(x), a.n, replace=False)
    return x[idx]


def _cmd_complete(a: argparse.Namespace) -> None:
    from .inpaint import InpaintConfig, complete, masked_mse, psnr
    from .masks import make_mask
    from .train import load_models
    from .viz import save_grid

    g, d = load_models(a.model_dir)
    x = _load_inputs(a)
    mask = make_mask(a.mask, fraction=a.fraction, rng=np.random.default_rng(a.seed))
    cfg = InpaintConfig(
        iters=a.iters, lr=a.lr, lam=a.lam, restarts=a.restarts, weighting=a.weighting, seed=a.seed
    )
    res = complete(g, d, x, mask, cfg, verbose=True)

    damaged = x * mask + (1 - mask) * -0.2  # grey-ish hole so it's visible
    rows = [x, damaged, res["completed"]] if not a.image else [damaged, res["completed"]]
    grid = np.concatenate(rows, axis=0)
    path = save_grid(grid, a.out, rows=len(rows), cols=len(x), scale=4)
    print(f"saved {path}  (rows: {'original, ' if not a.image else ''}damaged, reconstructed)")
    if not a.image:
        mse = masked_mse(res["completed"], x, mask)
        print(f"hole MSE {mse:.4f}  PSNR {psnr(mse):.2f} dB")


def _cmd_evaluate(a: argparse.Namespace) -> None:
    """Compare against a naive fill (mean of the known pixels) on test images."""
    from .data import load_dataset
    from .inpaint import InpaintConfig, complete, masked_mse, psnr
    from .masks import make_mask
    from .train import load_models

    g, d = load_models(a.model_dir)
    x = load_dataset(a.dataset, "test")
    x = x[np.random.default_rng(a.seed).choice(len(x), a.n, replace=False)]
    cfg = InpaintConfig(iters=a.iters, restarts=a.restarts, weighting=a.weighting, seed=a.seed)
    results = {}
    for kind in a.masks:
        mask = make_mask(kind, rng=np.random.default_rng(a.seed))
        res = complete(g, d, x, mask, cfg)
        known_mean = (x * mask).sum(axis=(1, 2, 3), keepdims=True) / mask.sum()
        naive = x * mask + (1 - mask) * known_mean
        m_gan, m_naive = masked_mse(res["completed"], x, mask), masked_mse(naive, x, mask)
        results[kind] = {
            "dcgan_psnr": round(psnr(m_gan), 2),
            "naive_fill_psnr": round(psnr(m_naive), 2),
        }
        print(f"{kind:>7}: DCGAN {psnr(m_gan):5.2f} dB   naive fill {psnr(m_naive):5.2f} dB", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=2))


def main(argv: list[str] | None = None) -> None:
    from .data import DATASETS
    from .masks import MASK_TYPES

    p = argparse.ArgumentParser(prog="dcgan_inpaint", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train a DCGAN")
    t.add_argument("--dataset", choices=DATASETS, default="mnist")
    t.add_argument("--steps", type=int, default=10_000)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--out-dir", default=None, help="default: runs/<dataset>")
    t.add_argument("--sample-every", type=int, default=1_000)
    t.add_argument("--checkpoint-every", type=int, default=1_000)
    t.add_argument("--log-every", type=int, default=100)
    t.add_argument("--limit", type=int, default=None, help="use only the first N images")
    t.add_argument("--no-resume", action="store_true", help="ignore existing checkpoints")
    t.set_defaults(func=_cmd_train)

    c = sub.add_parser("complete", help="reconstruct masked images")
    c.add_argument("--model-dir", default="pretrained/mnist")
    c.add_argument("--dataset", choices=DATASETS, default="mnist")
    c.add_argument("--image", nargs="*", help="your own image files instead of test images")
    c.add_argument("--invert", action="store_true", help="invert --image colours (dark digit on light paper)")
    c.add_argument("--mask", choices=MASK_TYPES, default="center")
    c.add_argument("--fraction", type=float, default=None, help="share of pixels missing (center: 0.25, random: 0.5)")
    c.add_argument("--n", type=int, default=8)
    c.add_argument("--iters", type=int, default=1_000)
    c.add_argument("--lr", type=float, default=0.05)
    c.add_argument("--weighting", choices=["uniform", "importance"], default="uniform")
    c.add_argument("--lam", type=float, default=0.003)
    c.add_argument("--restarts", type=int, default=8)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", default="outputs/completion.png")
    c.set_defaults(func=_cmd_complete)

    e = sub.add_parser("evaluate", help="PSNR of DCGAN reconstruction vs a naive fill")
    e.add_argument("--model-dir", default="pretrained/mnist")
    e.add_argument("--dataset", choices=DATASETS, default="mnist")
    e.add_argument("--masks", nargs="+", choices=MASK_TYPES, default=["center", "left", "bottom", "random"])
    e.add_argument("--n", type=int, default=64)
    e.add_argument("--iters", type=int, default=1_000)
    e.add_argument("--restarts", type=int, default=8)
    e.add_argument("--weighting", choices=["uniform", "importance"], default="uniform")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", default=None, help="write results JSON here")
    e.set_defaults(func=_cmd_evaluate)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
