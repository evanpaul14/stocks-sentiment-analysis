import path from "node:path";
import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    alias: { "@": path.resolve(__dirname) },
  },
  test: {
    environment: "node",
    include: ["**/*.test.ts"],
    exclude: ["node_modules/**", ".next/**"],
    // Module-level state (caches, rate limiters) is per test file, so files must not share a module graph.
    isolate: true,
    restoreMocks: true,
    unstubEnvs: true,
    unstubGlobals: true,
  },
});
