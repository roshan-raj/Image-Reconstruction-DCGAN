// Turn a picture the visitor picks into a 28x28 greyscale image like the training data:
// white strokes on a black background, centred, values in [-1, 1].

import { IMG, PIXELS, toModelRange } from "./inpaint";

export async function imageFileTo28(file: File): Promise<Float32Array> {
  const bitmap = await createImageBitmap(file);
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = IMG;
  const ctx = canvas.getContext("2d")!;
  // Fit the whole picture inside a 20x20 box in the middle, the way MNIST digits are framed.
  const box = 20;
  const scale = box / Math.max(bitmap.width, bitmap.height);
  const w = bitmap.width * scale;
  const h = bitmap.height * scale;
  ctx.drawImage(bitmap, (IMG - w) / 2, (IMG - h) / 2, w, h);
  bitmap.close();

  const rgba = ctx.getImageData(0, 0, IMG, IMG).data;
  const grey = new Uint8Array(PIXELS);
  for (let i = 0; i < PIXELS; i++) {
    const a = rgba[i * 4 + 3] / 255; // transparent areas count as background
    grey[i] = Math.round((0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]) * a);
  }
  // Most photos and scans are dark ink on light paper; the models expect the opposite.
  const corners = [0, IMG - 1, PIXELS - IMG, PIXELS - 1].map((i) => grey[i]);
  if (corners.reduce((s, v) => s + v, 0) / 4 > 127) for (let i = 0; i < PIXELS; i++) grey[i] = 255 - grey[i];
  return toModelRange(grey);
}
