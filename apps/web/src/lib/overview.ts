/** Project overview helpers (docs/07-ui-ux-spec.md §4.1). */

export type ProjectCounts = {
  datasets: number;
  models: number;
  runs: number;
  succeededRuns: number;
  registry: number;
  deployments: number;
};

export type NextStep = {
  key: string;
  title: string;
  detail: string;
  /** Workspace section that owns this step. */
  segment: string;
  /** What "Ask the AI" sends. */
  prompt: string;
};

/** The single most useful thing to do next, following the ML lifecycle:
 * data → model → train → register → deploy. Null once the loop is complete. */
export function nextStep(c: ProjectCounts): NextStep | null {
  if (c.datasets === 0) {
    return {
      key: "dataset",
      title: "Add a dataset",
      detail: "Upload a CSV, an image archive, or text to get automatic analysis and charts.",
      segment: "data",
      prompt: "Help me get started: what kind of dataset should I upload, and how do I set it up?",
    };
  }
  if (c.models === 0) {
    return {
      key: "model",
      title: "Create a model",
      detail: "Start from a template or describe the model you want.",
      segment: "models",
      prompt: "Build a model suited to my dataset and explain the architecture you chose.",
    };
  }
  if (c.runs === 0) {
    return {
      key: "train",
      title: "Train your first model",
      detail: "Launch a run and watch the loss curves live.",
      segment: "train",
      prompt: "Train my model on my dataset with sensible defaults and show me the results.",
    };
  }
  if (c.succeededRuns === 0) {
    return {
      key: "diagnose",
      title: "No run has succeeded yet",
      detail: "Check the failed runs; the AI Debugger explains what went wrong.",
      segment: "train",
      prompt: "Why did my training runs fail, and how do I fix them?",
    };
  }
  if (c.registry === 0) {
    return {
      key: "register",
      title: "Register your best run",
      detail: "Version the model in the registry so it can be promoted and deployed.",
      segment: "deploy",
      prompt: "Register my best successful run in the model registry.",
    };
  }
  if (c.deployments === 0) {
    return {
      key: "deploy",
      title: "Deploy an endpoint",
      detail: "Serve a registered version behind an API.",
      segment: "deploy",
      prompt: "Deploy my production model version as an endpoint.",
    };
  }
  return null;
}

export type Tone = "default" | "primary" | "success" | "warning" | "danger";

const DEPLOY_TONE: Record<string, Tone> = {
  healthy: "success",
  building: "warning",
  deploying: "warning",
  degraded: "warning",
  failed: "danger",
  stopped: "default",
};

export const deployTone = (status: string): Tone => DEPLOY_TONE[status] ?? "default";

/** Newest first, capped: the API already sorts, this just bounds the card. */
export function latest<T>(items: readonly T[] | undefined, n = 3): T[] {
  return (items ?? []).slice(0, n);
}
