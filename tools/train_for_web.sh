#!/usr/bin/env bash
# Train a model on this computer (e.g. your Mac) and put it on the web demo, in one go.
#
#   tools/train_for_web.sh                  # digits, 20,000 steps
#   tools/train_for_web.sh fashion_mnist 30000
#
# What it does:
#   1. trains in runs/<dataset>/ (stop any time with Ctrl+C; running it again carries on
#      from the last checkpoint, so long runs can be done in pieces)
#   2. scores the new model, so you can compare it with the table in the README
#   3. copies it to pretrained/<dataset>/ (used by the command line tool and the Gradio app)
#   4. exports it to web/public/models/<dataset>/ and checks the web copy matches
#
# Afterwards: commit the changed files and redeploy the page (docs/deploy-aws.md).
set -euo pipefail

DATASET="${1:-mnist}"
STEPS="${2:-20000}"
cd "$(dirname "$0")/.."

case "$DATASET" in
  mnist|fashion_mnist) ;;
  *) echo "dataset must be mnist or fashion_mnist, not '$DATASET'" >&2; exit 1 ;;
esac

echo "== 1/4 Training $DATASET for $STEPS steps (resumes if runs/$DATASET has checkpoints)"
python -m dcgan_inpaint train --dataset "$DATASET" --steps "$STEPS"

echo "== 2/4 Scoring the new model (higher dB is better)"
python -m dcgan_inpaint evaluate --model-dir "runs/$DATASET" --dataset "$DATASET" --n 32 --iters 600

echo "== 3/4 Copying it to pretrained/$DATASET"
mkdir -p "pretrained/$DATASET"
cp "runs/$DATASET/generator.keras" "runs/$DATASET/discriminator.keras" "pretrained/$DATASET/"

echo "== 4/4 Exporting it for the web page"
python tools/export_web.py --dataset "$DATASET"
if command -v npm >/dev/null && [ -d web/node_modules ]; then
  (cd web && npm test)
else
  echo "(skipping the web check: run 'cd web && npm install && npm test' to do it)"
fi

echo
echo "Done. To see it: cd web && npm run dev   (then open the address it prints)"
