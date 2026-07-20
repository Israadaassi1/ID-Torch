import path from "node:path";

import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Emit a self-contained server bundle for the production `studio-web` image
  // (docs/10-devops-deployment.md §3). Harmless for `next dev`.
  output: "standalone",
  // Pin the file-tracing root to the workspace root (silences the multi-
  // lockfile inference warning and scopes the standalone bundle correctly).
  outputFileTracingRoot: path.join(__dirname, "../../"),
};

export default nextConfig;
