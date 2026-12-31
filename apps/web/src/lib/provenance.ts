/** Run provenance (FR-8.1, R2.4): turns the `environment` snapshot the
 * trainer records at run start into a short list of display lines. Pure so
 * it's easy to test against whatever shape actually landed in the JSON blob. */
export function formatEnvironment(env: Record<string, unknown> | null | undefined): string[] {
  if (!env) return [];
  const lines: string[] = [];
  if (typeof env.python_version === "string" && env.python_version) {
    lines.push(`Python ${env.python_version}`);
  }
  if (typeof env.torch_version === "string" && env.torch_version) {
    lines.push(`PyTorch ${env.torch_version}`);
  }
  if (typeof env.device === "string" && env.device) {
    lines.push(env.device === "cuda" ? "GPU (CUDA)" : env.device === "cpu" ? "CPU" : env.device);
  }
  if (typeof env.platform === "string" && env.platform) {
    lines.push(env.platform);
  }
  return lines;
}

/** The trainer's installed packages as "name version" lines; none for runs
 * recorded before they were captured. */
export function formatPackages(env: Record<string, unknown> | null | undefined): string[] {
  const packages = env?.packages;
  if (!packages || typeof packages !== "object") return [];
  return Object.entries(packages).map(([name, version]) => `${name} ${String(version)}`);
}

/** Shortens the run's pinned code snapshot hash (R2.4) to a `git`-style
 * short form for display; the full hash still round-trips through the API
 * for anyone who wants to compare two runs exactly. */
export function shortCodeHash(hash: string | null | undefined): string | null {
  if (!hash) return null;
  return hash.length > 12 ? hash.slice(0, 12) : hash;
}
