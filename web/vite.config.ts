/// <reference types="vitest/config" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  base: "./", // relative paths, so the built site works from any folder or bucket
  test: { environment: "node" },
  build: { chunkSizeWarningLimit: 2000 }, // TensorFlow.js alone is about 1.4 MB (240 KB gzipped)
});
