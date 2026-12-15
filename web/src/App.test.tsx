// Renders the page once with the real MNIST model to catch mistakes in the layout code.
// (Drawing on canvases and running the search need a real browser, so they aren't covered here.)

import { readFile } from "node:fs/promises";
import path from "node:path";
import { renderToString } from "react-dom/server";
import { expect, it } from "vitest";
import App, { Workbench } from "./App";
import { loadModels } from "./lib/inpaint";

it("renders the loading screen", () => {
  expect(renderToString(<App />)).toContain("Image Reconstruction");
});

it("renders the workbench with a model loaded", async () => {
  const dir = path.resolve(__dirname, "../public/models/mnist");
  const models = await loadModels(async (file, kind) => {
    const buf = await readFile(path.join(dir, file));
    return kind === "json" ? JSON.parse(buf.toString()) : buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length);
  });
  const html = renderToString(<Workbench models={models} dataset="mnist" />);
  expect(html).toContain("Fill in the hidden part");
  expect(html).toContain("196 of 784 pixels hidden"); // the default "Middle" hole is a 14x14 square
});
