import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, normalizePath } from "vite";
import { viteStaticCopy } from "vite-plugin-static-copy";

const projectRoot = dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  plugins: [
    viteStaticCopy({
      targets: [
        {
          src: normalizePath(
            resolve(projectRoot, "node_modules/onnxruntime-web/dist/*.wasm"),
          ),
          dest: "ort-wasm",
          rename: { stripBase: true },
        },
        {
          src: normalizePath(
            resolve(
              projectRoot,
              "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded*.mjs",
            ),
          ),
          dest: "ort-wasm",
          rename: { stripBase: true },
        },
      ],
    }),
  ],
});
