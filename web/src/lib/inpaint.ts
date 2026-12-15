// DCGAN image reconstruction in the browser, with TensorFlow.js (core ops only, which keeps the download small).
//
// This is a port of dcgan_inpaint/models.py and dcgan_inpaint/inpaint.py, so the page and
// the Python package give the same answers (src/lib/inpaint.test.ts checks this).
//
// The weights come from tools/export_web.py: one binary file of float32 numbers
// (weights.bin) plus a manifest that says which layer each block of numbers belongs to.
//
// The two networks are written as plain functions of TensorFlow.js ops rather than
// tf.layers models. The search only needs gradients with respect to its input z, and
// tf.layers models also compute a gradient for every weight, which made each search
// step about 100 times slower on the CPU backend.

import * as tf from "@tensorflow/tfjs-core";
import "@tensorflow/tfjs-backend-cpu"; // always-available fallback (and what the tests use)
import "@tensorflow/tfjs-core/dist/public/chained_ops/register_all_chained_ops"; // lets us write x.add(y)
import "@tensorflow/tfjs-core/dist/register_all_gradients"; // the search needs gradients

export const IMG = 28;
export const PIXELS = IMG * IMG;
const BN_EPSILON = 1e-3; // Keras BatchNormalization default

export type Net = (x: tf.Tensor) => tf.Tensor;

export interface Models {
  generator: Net; // z [n, latentDim] -> images [n, 28, 28, 1] in [-1, 1]
  discriminator: Net; // images -> logits [n, 1]; higher means "looks real"
  latentDim: number;
  samples: Uint8Array; // test images, 28x28 uint8 each, back to back
}

interface WeightEntry {
  shape: number[];
  offset: number; // in bytes
  length: number; // in float32 values
}
interface LayerEntry {
  name: string;
  class: string;
  weights: WeightEntry[];
}
interface Manifest {
  latent_dim: number;
  generator: LayerEntry[];
  discriminator: LayerEntry[];
}

/** Reads one file of a model folder: "json" -> parsed object, "bytes" -> ArrayBuffer. */
export type Loader = (file: string, kind: "json" | "bytes") => Promise<unknown>;

/** Loader for the browser: files live under `baseUrl` (e.g. "models/mnist/"). */
export const httpLoader =
  (baseUrl: string): Loader =>
  async (file, kind) => {
    const res = await fetch(baseUrl + file);
    if (!res.ok) throw new Error(`${file}: HTTP ${res.status}`);
    return kind === "json" ? res.json() : res.arrayBuffer();
  };

/** Read one layer's weight tensors (in Keras order) out of the weights file. */
function layerWeights(entry: LayerEntry, buffer: ArrayBuffer): tf.Tensor[] {
  return entry.weights.map((w) => tf.tensor(new Float32Array(buffer, w.offset, w.length), w.shape));
}

/** BatchNorm at inference time is one multiply and one add per channel; fold its 4 numbers into those. */
function batchNorm([gamma, beta, mean, variance]: tf.Tensor[]): Net {
  const scale = tf.tidy(() => gamma.div(variance.add(BN_EPSILON).sqrt()));
  const shift = tf.tidy(() => beta.sub(mean.mul(scale)));
  tf.dispose([gamma, beta, mean, variance]);
  return (x) => x.mul(scale).add(shift);
}

const conv = (x: tf.Tensor, kernel: tf.Tensor, stride = 1) =>
  tf.conv2d(x as tf.Tensor4D, kernel as tf.Tensor4D, stride, "same");
const upsample = (x: tf.Tensor) =>
  tf.image.resizeNearestNeighbor(x as tf.Tensor4D, [x.shape[1]! * 2, x.shape[2]! * 2]);

function checkLayout(name: string, entries: LayerEntry[], want: string[]) {
  const got = entries.map((e) => e.class);
  if (got.join() !== want.join()) throw new Error(`${name}: expected layers ${want}, file has ${got}`);
}

/** Same layers, in the same order, as build_generator() in models.py. */
function makeGenerator(entries: LayerEntry[], buffer: ArrayBuffer): Net {
  checkLayout("generator", entries, [
    "Dense", "BatchNormalization", "Conv2D", "BatchNormalization", "Conv2D", "BatchNormalization", "Conv2D",
  ]);
  const [dense] = layerWeights(entries[0], buffer);
  const bn1 = batchNorm(layerWeights(entries[1], buffer));
  const [k1] = layerWeights(entries[2], buffer);
  const bn2 = batchNorm(layerWeights(entries[3], buffer));
  const [k2] = layerWeights(entries[4], buffer);
  const bn3 = batchNorm(layerWeights(entries[5], buffer));
  const [k3, b3] = layerWeights(entries[6], buffer);
  return (z) => {
    let x = bn1(tf.matMul(z as tf.Tensor2D, dense as tf.Tensor2D)).relu().reshape([-1, 7, 7, 128]); // 7x7 sketch
    x = bn2(conv(upsample(x), k1)).relu(); // 14x14
    x = bn3(conv(upsample(x), k2)).relu(); // 28x28
    return conv(x, k3).add(b3).tanh(); // one grey channel in [-1, 1]
  };
}

/** Same layers as build_discriminator() in models.py. Dropout only acts while training, so it's left out. */
function makeDiscriminator(entries: LayerEntry[], buffer: ArrayBuffer): Net {
  checkLayout("discriminator", entries, ["Conv2D", "Conv2D", "Conv2D", "Conv2D", "Dense"]);
  const convs = entries.slice(0, 4).map((e) => layerWeights(e, buffer));
  const [dk, db] = layerWeights(entries[4], buffer);
  const strides = [2, 2, 2, 1]; // 28 -> 14 -> 7 -> 4 -> 4
  return (img) => {
    let x = img;
    convs.forEach(([k, b], i) => (x = tf.leakyRelu(conv(x, k, strides[i]).add(b), 0.2)));
    return tf.matMul(x.reshape([x.shape[0]!, -1]) as tf.Tensor2D, dk as tf.Tensor2D).add(db);
  };
}

/** Load a model folder written by tools/export_web.py. */
export async function loadModels(load: Loader): Promise<Models> {
  const [manifest, buffer, samples] = await Promise.all([
    load("manifest.json", "json") as Promise<Manifest>,
    load("weights.bin", "bytes") as Promise<ArrayBuffer>,
    load("samples.bin", "bytes") as Promise<ArrayBuffer>,
  ]);
  return {
    generator: makeGenerator(manifest.generator, buffer),
    discriminator: makeDiscriminator(manifest.discriminator, buffer),
    latentDim: manifest.latent_dim,
    samples: new Uint8Array(samples),
  };
}

/** Uint8 pixels (0..255) -> values in [-1, 1], like to_model_range() in data.py. */
export function toModelRange(pixels: ArrayLike<number>): Float32Array {
  const out = new Float32Array(pixels.length);
  for (let i = 0; i < pixels.length; i++) out[i] = pixels[i] / 127.5 - 1;
  return out;
}

/** Values in [-1, 1] -> Uint8 pixels, like to_pixel_range() in data.py. */
export function toPixelRange(values: ArrayLike<number>): Uint8ClampedArray {
  const out = new Uint8ClampedArray(values.length);
  for (let i = 0; i < values.length; i++) out[i] = Math.round((values[i] + 1) * 127.5);
  return out;
}

export const MASK_TYPES = ["center", "left", "right", "top", "bottom", "random", "lines"] as const;
export type MaskType = (typeof MASK_TYPES)[number];

/** Masks: 1 = pixel we keep, 0 = pixel to reconstruct. Same shapes as masks.py. */
export function makeMask(kind: MaskType, fraction?: number, seed = 0): Float32Array {
  const m = new Float32Array(PIXELS).fill(1);
  const half = IMG / 2;
  for (let y = 0; y < IMG; y++) {
    for (let x = 0; x < IMG; x++) {
      let hide = false;
      if (kind === "center") {
        const s = Math.round((IMG * Math.sqrt(fraction ?? 0.25)) / 2);
        hide = y >= half - s && y < half + s && x >= half - s && x < half + s;
      } else if (kind === "left") hide = x < half;
      else if (kind === "right") hide = x >= half;
      else if (kind === "top") hide = y < half;
      else if (kind === "bottom") hide = y >= half;
      else if (kind === "lines") hide = y % 2 === 0;
      if (hide) m[y * IMG + x] = 0;
    }
  }
  if (kind === "random") {
    let s = seed + 1; // tiny repeatable random number generator
    const rand = () => (s = (s * 1664525 + 1013904223) % 4294967296) / 4294967296;
    for (let i = 0; i < PIXELS; i++) if (rand() < (fraction ?? 0.5)) m[i] = 0;
  }
  return m;
}

export interface CompleteOptions {
  iters?: number; // search steps
  lr?: number; // step size
  lam?: number; // weight of the "looks real" loss
  restarts?: number; // random starting points; the best one wins
  seed?: number;
  /** Called every few steps with the current best guess, so the page can show it forming. */
  onProgress?: (step: number, total: number, preview: Float32Array) => void | Promise<void>;
  /** Return true to stop early (e.g. the user picked another image). */
  shouldStop?: () => boolean;
}

export interface CompleteResult {
  completed: Float32Array; // visible pixels kept, holes filled; [-1, 1]
  generated: Float32Array; // the generator's whole image
  steps: number;
}

/**
 * Fill in the missing pixels of one image: the latent-space search from complete() in inpaint.py.
 *
 * We look for the 100-number "recipe" z whose generated image (a) matches the visible pixels and
 * (b) the discriminator thinks looks real, then keep the visible pixels and take the rest from G(z).
 */
export async function complete(
  models: Models,
  image: Float32Array,
  mask: Float32Array,
  opts: CompleteOptions = {},
): Promise<CompleteResult> {
  const { iters = 600, lr = 0.05, lam = 0.003, restarts = 8, seed = 0, onProgress, shouldStop } = opts;
  const { generator, discriminator, latentDim } = models;
  const k = restarts;

  // Every restart works on the same image, so repeat the image and the mask k times.
  const y = tf.tidy(() => tf.tensor4d(image, [1, IMG, IMG, 1]).tile([k, 1, 1, 1]));
  const w = tf.tidy(() => tf.tensor4d(mask, [1, IMG, IMG, 1]).tile([k, 1, 1, 1]));
  const z = tf.variable(tf.randomNormal([k, latentDim], 0, 1, "float32", seed));
  const optimizer = tf.train.adam(lr);

  // Loss for each restart. Contextual: distance to the visible pixels (mask is 0 in the hole).
  // Perceptual: -log D(G(z)), small when the discriminator thinks the image is real.
  const lossPerRestart = () => {
    const g = generator(z);
    const contextual = tf.sum(tf.abs(tf.mul(w, tf.sub(g, y))), [1, 2, 3]);
    const perceptual = tf.softplus(tf.neg(discriminator(g).reshape([k])));
    return tf.add(contextual, tf.mul(perceptual, lam));
  };
  // Known pixels from the image, the rest from the generator.
  const blend = (g: tf.Tensor) => tf.add(tf.mul(w.slice(0, 1), y.slice(0, 1)), tf.mul(tf.sub(1, w.slice(0, 1)), g));
  const bestImage = () => tf.tidy(() => {
    const best = lossPerRestart().argMin();
    return generator(tf.gather(z, best.reshape([1])));
  });

  let step = 0;
  try {
    for (; step < iters; step++) {
      if (shouldStop?.()) break;
      optimizer.minimize(() => tf.sum(lossPerRestart()) as tf.Scalar, false, [z]);
      if (onProgress && (step % 20 === 0 || step === iters - 1)) {
        const preview = tf.tidy(() => blend(bestImage()));
        await onProgress(step + 1, iters, (await preview.data()) as Float32Array);
        preview.dispose();
        await tf.nextFrame(); // give the page a chance to redraw
      }
    }
    const g = bestImage();
    const c = tf.tidy(() => blend(g));
    const out = {
      completed: (await c.data()) as Float32Array,
      generated: (await g.data()) as Float32Array,
      steps: step,
    };
    tf.dispose([g, c]);
    return out;
  } finally {
    tf.dispose([y, w, z]);
    optimizer.dispose();
  }
}

/** Mean squared error over the hidden pixels on a 0..1 scale, and the matching PSNR in dB. */
export function holeScore(result: Float32Array, original: Float32Array, mask: Float32Array) {
  let sum = 0;
  let n = 0;
  for (let i = 0; i < result.length; i++) {
    if (mask[i] === 0) {
      const d = (result[i] - original[i]) / 2;
      sum += d * d;
      n++;
    }
  }
  const mse = n ? sum / n : 0;
  return { mse, psnr: 10 * Math.log10(1 / Math.max(mse, 1e-12)) };
}
