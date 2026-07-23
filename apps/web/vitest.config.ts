import { resolve } from "node:path";

import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    // Mirror the "@/*" path alias from tsconfig so imports resolve in tests.
    alias: { "@": resolve(__dirname, "src") },
  },
  test: {
    // Default to node; component tests opt into jsdom via a file directive.
    environment: "node",
    include: ["src/**/*.test.{ts,tsx}"],
  },
});
