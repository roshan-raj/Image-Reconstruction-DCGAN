// Checks that the browser model gives the same answers as the Python model.
// tools/export_web.py saves a fixed input and the Python outputs for it in check.json.

import { readFile } from "node:fs/promises";
import path from "node:path";
import * as tf from "@tensorflow/tfjs-core";
import "@tensorflow/tfjs-core/dist/public/chained_ops/register_all_chained_ops";
import { describe, expect, it } from "vitest";
import { complete, loadModels, makeMask, MASK_TYPES, PIXELS, toModelRange, toPixelRange, type Loader } from "./inpaint";

const modelsDir = path.resolve(__dirname, "../../public/models");

const fileLoader =
  (dir: string): Loader =>
  async (file, kind) => {
    const buf = await readFile(path.join(dir, file));
    return kind === "json" ? JSON.parse(buf.toString()) : buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length);
  };

describe.each(["mnist", "fashion_mnist"])("%s model", (name) => {
  const dir = path.join(modelsDir, name);

  it("matches the Python generator and discriminator", async () => {
    const models = await loadModels(fileLoader(dir));
    const check = JSON.parse(await readFile(path.join(dir, "check.json"), "utf8"));
    const g = models.generator(tf.tensor2d(check.z));
    const row = await g.slice([0, 14, 0, 0], [1, 1, 28, 1]).data();
    check.generated_raw_first_row.forEach((v: number, i: number) => expect(row[i]).toBeCloseTo(v, 4));
    const logits = await models.discriminator(g).data();
    check.discriminator_logits.forEach((v: number, i: number) => expect(logits[i]).toBeCloseTo(v, 3));
  });

  it("keeps every visible pixel when reconstructing", async () => {
    const models = await loadModels(fileLoader(dir));
    const image = toModelRange(models.samples.slice(0, PIXELS));
    const mask = makeMask("bottom");
    const res = await complete(models, image, mask, { iters: 3, restarts: 2 });
    expect(res.steps).toBe(3);
    for (let i = 0; i < PIXELS; i++) if (mask[i] === 1) expect(res.completed[i]).toBeCloseTo(image[i], 5);
  }, 60_000);
});

describe("masks", () => {
  it.each(MASK_TYPES)("%s hides some pixels and keeps some", (kind) => {
    const m = makeMask(kind);
    const hidden = m.filter((v) => v === 0).length;
    expect(hidden).toBeGreaterThan(0);
    expect(hidden).toBeLessThan(PIXELS);
  });

  it("center hides about a quarter by default, like masks.py", () => {
    const hidden = makeMask("center").filter((v) => v === 0).length;
    expect(Math.abs(hidden / PIXELS - 0.25)).toBeLessThan(0.05);
  });

  it("pixel range conversion round-trips", () => {
    const px = Uint8Array.from({ length: 256 }, (_, i) => i);
    expect(Array.from(toPixelRange(toModelRange(px)))).toEqual(Array.from(px));
  });
});
