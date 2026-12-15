# Web demo

A single page that runs the DCGAN reconstruction in the browser with TensorFlow.js. Pick a picture,
hide part of it (preset shapes or paint with the mouse), and watch the model fill it back in.

Built with React, Vite, Tailwind and TypeScript, styled like latentfader.

```bash
pnpm install       # run anywhere in the repo; installs the page and the hosting tools
pnpm dev           # local copy with live reload
pnpm test          # checks the browser model matches the Python model, and the page renders
pnpm build         # production files in dist/
```

| Path | What's in it |
|---|---|
| `src/lib/inpaint.ts` | The generator, discriminator and the reconstruction search, ported from `dcgan_inpaint/` |
| `src/lib/imageFile.ts` | Turns an uploaded picture into a 28x28 image like the training data |
| `src/App.tsx` | The page |
| `src/components/PixelCanvas.tsx` | Draws a 28x28 image and lets you paint the hidden area |
| `public/models/<dataset>/` | Model weights and sample pictures, written by `tools/export_web.py` |

New model: see [docs/train-on-mac.md](../docs/train-on-mac.md). Hosting: [docs/deploy-aws.md](../docs/deploy-aws.md).
