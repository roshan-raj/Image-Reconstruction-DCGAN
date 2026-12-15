// Draws a 28x28 image, large and pixel-sharp. Hidden pixels (mask = 0) are painted in the
// "hole" colour so you can see what the model has to fill in. Optionally lets you paint
// the mask with the mouse or a finger.

import { useEffect, useRef } from "react";
import { IMG, PIXELS, toPixelRange } from "../lib/inpaint";

const HOLE = [232, 87, 63]; // matches --color-hole

interface Props {
  image: Float32Array | null; // values in [-1, 1]
  mask?: Float32Array; // 1 = shown, 0 = drawn as a hole
  label: string;
  /** If set, pointer strokes call this with the pixel index under the pointer. */
  onPaint?: (index: number) => void;
}

export default function PixelCanvas({ image, mask, label, onPaint }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const painting = useRef(false);

  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    const data = ctx.createImageData(IMG, IMG);
    const px = image ? toPixelRange(image) : new Uint8ClampedArray(PIXELS);
    for (let i = 0; i < PIXELS; i++) {
      const hole = mask && mask[i] === 0;
      data.data[i * 4] = hole ? HOLE[0] : px[i];
      data.data[i * 4 + 1] = hole ? HOLE[1] : px[i];
      data.data[i * 4 + 2] = hole ? HOLE[2] : px[i];
      data.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(data, 0, 0);
  }, [image, mask]);

  // Turn a pointer position into the index of the 28x28 pixel under it.
  const paintAt = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!onPaint || !painting.current) return;
    const r = e.currentTarget.getBoundingClientRect();
    const x = Math.floor(((e.clientX - r.left) / r.width) * IMG);
    const y = Math.floor(((e.clientY - r.top) / r.height) * IMG);
    if (x >= 0 && x < IMG && y >= 0 && y < IMG) onPaint(y * IMG + x);
  };

  return (
    <canvas
      ref={ref}
      width={IMG}
      height={IMG}
      role="img"
      aria-label={label}
      className={`pixels aspect-square w-full rounded-md border border-rule-strong bg-well ${onPaint ? "cursor-crosshair touch-none" : ""}`}
      onPointerDown={(e) => {
        if (!onPaint) return;
        painting.current = true;
        e.currentTarget.setPointerCapture(e.pointerId);
        paintAt(e);
      }}
      onPointerMove={paintAt}
      onPointerUp={() => (painting.current = false)}
      onPointerCancel={() => (painting.current = false)}
    />
  );
}
