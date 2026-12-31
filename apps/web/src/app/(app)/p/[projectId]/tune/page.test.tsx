// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const db = vi.hoisted(() => ({
  models: [] as { id: string; name: string; task: string }[],
  datasets: [] as { id: string; name: string; modality: string }[],
  studies: [] as Record<string, unknown>[],
  trials: [] as Record<string, unknown>[],
  // Path endings that answer with this server error instead.
  broken: [] as string[],
}));
const handlers = vi.hoisted(() => [] as ((envelope: { event: string; data: object }) => void)[]);
const post = vi.hoisted(() => vi.fn());

vi.mock("next/navigation", () => ({
  useParams: () => ({ projectId: "p1" }),
  useRouter: () => ({ push: vi.fn() }),
}));
vi.mock("@/lib/ws", () => ({
  studioSocket: {
    subscribe: (_channel: string, handler: (typeof handlers)[number]) => {
      handlers.push(handler);
      return () => {};
    },
  },
}));
vi.mock("@/lib/api/client", () => ({
  api: {
    GET: async (path: string, options: { params: { path: Record<string, string> } }) => {
      const id = options.params.path;
      const broken = db.broken.find((ending) => path.endsWith(ending));
      if (broken) return { error: { error: { message: `no ${broken}` } } };
      if (path.endsWith("/{project_id}/models")) return { data: db.models };
      if (path.endsWith("/{project_id}/datasets")) return { data: db.datasets };
      if (path.endsWith("/{dataset_id}/versions")) {
        return {
          data: [
            { id: "dv2", version: 2, status: "processing" },
            { id: "dv1", version: 1, status: "ready" },
          ],
        };
      }
      if (path.endsWith("/{model_id}/versions")) {
        return { data: [{ id: `${id.model_id}-v2`, version: 2 }, { id: `${id.model_id}-v1`, version: 1 }] };
      }
      if (path.endsWith("/model-versions/{version_id}")) {
        return { data: { id: id.version_id, ml_model_id: "tab", version: 3 } };
      }
      if (path.endsWith("/hpo-studies")) return { data: db.studies };
      if (path.endsWith("/trials")) return { data: db.trials };
      return { data: [] };
    },
    POST: post,
  },
  errorMessage: (e: { error: { message: string } }) => e.error.message,
}));
vi.mock("@/components/hpo-charts", () => ({ HpoCharts: () => null }));

import TunePage from "./page";

const study = (over: Record<string, unknown>) => ({
  id: "s1",
  name: "sweep",
  status: "completed",
  algorithm: "tpe",
  max_trials: 3,
  best_params: { lr: 0.01 },
  best_value: 0.9,
  summary_md: null,
  objective: { direction: "maximize", metric: "val_accuracy" },
  model_version_id: null,
  ...over,
});

beforeEach(() => {
  db.models = [
    { id: "img", name: "Image net", task: "image_classification" },
    { id: "tab", name: "Churn net", task: "tabular_classification" },
    { id: "reg", name: "Price net", task: "tabular_regression" },
  ];
  db.datasets = [{ id: "d1", name: "Rows", modality: "tabular" }];
  db.studies = [];
  db.trials = [];
  db.broken = [];
  handlers.length = 0;
  post.mockReset();
  post.mockResolvedValue({ data: { id: "r1", name: "run" } });
});
afterEach(cleanup);

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <TunePage />
    </QueryClientProvider>,
  );
  return client;
}

const select = (label: string) => screen.getByLabelText(label) as HTMLSelectElement;
const options = (label: string) => [...select(label).options].map((o) => o.textContent);
const launchButton = () => screen.getByRole("button", { name: "Launch sweep" }) as HTMLButtonElement;
const sentBody = () => post.mock.calls[0][1].body;

async function openForm() {
  const client = renderPage();
  fireEvent.click(screen.getByRole("button", { name: "New sweep" }));
  await screen.findByRole("option", { name: "Rows" });
  fireEvent.change(screen.getByLabelText("Sweep name"), { target: { value: "s" } });
  fireEvent.change(select("Dataset"), { target: { value: "d1" } });
  await waitFor(() => expect(options("Dataset version")).toContain("v1"));
  fireEvent.change(select("Dataset version"), { target: { value: "dv1" } });
  return client;
}

async function launch() {
  await waitFor(() => expect(launchButton().disabled).toBe(false));
  fireEvent.click(launchButton());
  await waitFor(() => expect(post).toHaveBeenCalled());
}

describe("new sweep form", () => {
  it("defaults to the newest model that fits the dataset, at its latest version", async () => {
    await openForm();
    expect(options("Model")).toEqual(["Churn net", "Price net", "Built-in test network"]);
    expect(select("Model").value).toBe("tab");
    expect(screen.getByText(/real training run/)).toBeTruthy();
    expect(screen.queryByLabelText("Hidden size choices")).toBeNull();
    await launch();
    expect(sentBody().model_version_id).toBe("tab-v2");
    expect(sentBody().direction).toBe("maximize");
    expect(sentBody().search_space).toEqual({
      lr: { type: "loguniform", low: 0.0001, high: 0.1 },
      epochs: { type: "int", low: 5, high: 25 },
    });
  });

  it("names the built-in network, warns about it, and offers hidden_dim only there", async () => {
    await openForm();
    fireEvent.change(select("Model"), { target: { value: "" } });
    expect(screen.getByText(/does not describe your model/)).toBeTruthy();
    fireEvent.click(screen.getByLabelText("Batch size"));
    fireEvent.change(screen.getByLabelText("Batch size choices"), { target: { value: "8, 16" } });
    fireEvent.click(screen.getByLabelText("Epochs"));
    await launch();
    expect(sentBody().model_version_id).toBeNull();
    expect(sentBody().search_space).toEqual({
      lr: { type: "loguniform", low: 0.0001, high: 0.1 },
      batch_size: { type: "categorical", choices: [8, 16] },
      hidden_dim: { type: "categorical", choices: [16, 32, 64, 128] },
    });
  });

  it("does not offer accuracy for a regression model", async () => {
    await openForm();
    fireEvent.change(select("Model"), { target: { value: "reg" } });
    expect(options("Objective")).toEqual(["Lowest validation loss"]);
    await launch();
    expect(sentBody().direction).toBe("minimize");
  });

  it("rejects a batch size outside the training limits", async () => {
    await openForm();
    fireEvent.click(screen.getByLabelText("Batch size"));
    fireEvent.change(screen.getByLabelText("Batch size choices"), { target: { value: "16, 5000" } });
    await waitFor(() => expect(launchButton().disabled).toBe(false));
    fireEvent.click(launchButton());
    expect((await screen.findByRole("alert")).textContent).toContain("from 1 to 4096");
    expect(post).not.toHaveBeenCalled();
  });

  it("shows the server's error as it is", async () => {
    post.mockResolvedValue({ error: { error: { message: "Search space parameter 'lr' needs 'low' below 'high'." } } });
    await openForm();
    await launch();
    expect((await screen.findByRole("alert")).textContent).toBe(
      "Search space parameter 'lr' needs 'low' below 'high'.",
    );
  });
});

describe("study cards", () => {
  it("names the tuned model and shows why a trial failed", async () => {
    db.studies = [study({ status: "running", model_version_id: "tab-v3" })];
    db.trials = [
      { number: 0, params: { lr: 0.01 }, value: null, state: "failed", reason: "CUDA out of memory" },
    ];
    renderPage();
    expect(await screen.findByText("Tuned: Churn net v3")).toBeTruthy();
    expect(await screen.findByText("CUDA out of memory")).toBeTruthy();
  });

  it("shows a failed study's summary", async () => {
    db.studies = [study({ status: "failed", best_params: null, summary_md: "No trial completed." })];
    renderPage();
    expect(await screen.findByText("No trial completed.")).toBeTruthy();
    expect(screen.getByText(/built-in test network \(not your model\)/)).toBeTruthy();
  });

  it("promotes a study with its own model without asking for one", async () => {
    db.studies = [study({ model_version_id: "tab-v3" })];
    renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Promote to run" }));
    await waitFor(() => expect(post).toHaveBeenCalled());
    expect(sentBody()).toEqual({});
    expect(screen.queryByLabelText("Model to train")).toBeNull();
  });

  it("still asks for a model when the study has none", async () => {
    db.studies = [study({})];
    renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Promote to run" }));
    expect(screen.getByLabelText("Model to train")).toBeTruthy();
    expect(post).not.toHaveBeenCalled();
  });
});

const send = (event: string, data: object = {}) =>
  act(() => handlers.forEach((handler) => handler({ event, data })));

describe("shared cache", () => {
  it("offers ready versions only, but caches the whole list the other pages read", async () => {
    const client = await openForm();
    expect(options("Dataset version")).not.toContain("v2");
    expect(client.getQueryData(["versions", "d1"])).toHaveLength(2);
  });
});

describe("loading errors", () => {
  it("says why the sweep list is missing", async () => {
    db.broken = ["/hpo-studies"];
    renderPage();
    expect((await screen.findByRole("alert")).textContent).toBe("no /hpo-studies");
  });

  it("says why trials are missing", async () => {
    db.studies = [study({ status: "running" })];
    db.broken = ["/trials"];
    renderPage();
    expect(await screen.findByText("no /trials")).toBeTruthy();
  });

  it.each(["/datasets", "/{dataset_id}/versions", "/{model_id}/versions"])(
    "shows a failed %s request in the form",
    async (ending) => {
      db.broken = [ending];
      renderPage();
      fireEvent.click(screen.getByRole("button", { name: "New sweep" }));
      if (ending === "/{dataset_id}/versions") {
        await screen.findByRole("option", { name: "Rows" });
        fireEvent.change(select("Dataset"), { target: { value: "d1" } });
      }
      expect(await screen.findByText(`no ${ending}`)).toBeTruthy();
    },
  );
});

describe("best trial", () => {
  it("does not highlight a pruned trial over a completed one", async () => {
    db.studies = [study({ status: "running" })];
    db.trials = [
      { number: 0, params: {}, value: 0.99, state: "pruned", reason: null },
      { number: 1, params: {}, value: 0.8, state: "complete", reason: null },
    ];
    renderPage();
    expect((await screen.findByRole("cell", { name: "0.8000" })).className).toContain("text-accent");
    expect(screen.getByRole("cell", { name: "0.9900" }).className).not.toContain("text-accent");
  });
});

describe("live refresh", () => {
  it("shows each trial as its event arrives", async () => {
    db.studies = [study({ status: "running" })];
    renderPage();
    await screen.findByText("No trials yet.");
    db.trials = [{ number: 0, params: {}, value: 0.7, state: "complete", reason: null }];
    send("hpo.trial_completed");
    // Well inside the 3 s poll, so only the event can have done it.
    expect(await screen.findByRole("cell", { name: "0.7000" })).toBeTruthy();
  });

  it("shows a sweep started elsewhere when its job starts", async () => {
    renderPage();
    await screen.findByText(/No sweeps yet/);
    db.studies = [study({ name: "from the assistant", status: "queued" })];
    send("job.status_changed", { kind: "training.run", status: "running" });
    send("job.status_changed", { kind: "training.hpo_study", status: "running" });
    expect(await screen.findByText("from the assistant")).toBeTruthy();
  });
});

describe("cancelling a sweep", () => {
  const running = (over: Record<string, unknown> = {}) =>
    study({ status: "running", best_params: null, best_value: null, job_id: "j1", ...over });
  const cancelButton = () =>
    screen.findByRole("button", { name: "Cancel sweep sweep" }) as Promise<HTMLButtonElement>;
  const region = () => screen.getByRole("status").textContent;

  it("asks once, stays disabled while the sweep winds down, and announces it", async () => {
    post.mockResolvedValue({ data: {} });
    db.studies = [running()];
    renderPage();
    const button = await cancelButton();
    fireEvent.click(button);
    fireEvent.click(button);
    await waitFor(() => expect(region()).toBe("Cancelling sweep."));
    expect(post).toHaveBeenCalledTimes(1);
    expect(post.mock.calls[0]).toEqual([
      "/api/v1/jobs/{job_id}/cancel",
      { params: { path: { job_id: "j1" } } },
    ]);
    expect(button.disabled).toBe(true);
    expect(button.textContent).toBe("Cancelling…");
  });

  it("is offered for queued and running sweeps with a job only", async () => {
    db.studies = [
      running({ id: "a", name: "waiting", status: "queued" }),
      running({ id: "b", name: "no job", job_id: null }),
      study({ id: "c", name: "done", job_id: "j3" }),
      running({ id: "d", name: "going" }),
    ];
    renderPage();
    await screen.findByRole("button", { name: "Cancel sweep waiting" });
    expect(screen.getAllByRole("button", { name: /^Cancel sweep/ })).toHaveLength(2);
    expect(screen.getByRole("button", { name: "Cancel sweep going" })).toBeTruthy();
  });

  it("just refreshes when the sweep had already finished", async () => {
    db.studies = [running()];
    post.mockImplementation(async () => {
      db.studies = [study({ job_id: "j1" })];
      return { error: { error: { code: "resource.conflict", message: "Job already finished." } } };
    });
    renderPage();
    fireEvent.click(await cancelButton());
    expect(await screen.findByText("completed")).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(region()).toBe("");
  });

  it("shows why it failed and lets you try again", async () => {
    db.studies = [running()];
    post.mockResolvedValue({ error: { error: { code: "auth.forbidden", message: "Editors only." } } });
    renderPage();
    const button = await cancelButton();
    fireEvent.click(button);
    expect((await screen.findByRole("alert")).textContent).toBe("Editors only.");
    expect(button.disabled).toBe(false);
  });

  it.each([
    ["failed", "Sweep cancelled before it started.", null],
    ["completed", "Sweep cancelled after 1 of 3 trials.", { lr: 0.01 }],
  ])("presents a %s cancelled sweep as cancelled", async (status, summary, best) => {
    db.studies = [study({ status, summary_md: summary, best_params: best })];
    renderPage();
    expect(await screen.findByText("cancelled")).toBeTruthy();
    expect(screen.queryByText(status)).toBeNull();
    expect(screen.getByText(summary).closest('[class*="danger"]')).toBeNull();
    // What did finish can still be promoted.
    expect(!!screen.queryByRole("button", { name: "Promote to run" })).toBe(!!best);
  });

  it.each([
    ["Sweep cancelled before it could finish.", "A tuning sweep was cancelled."],
    ["Study failed: boom", "A tuning sweep failed."],
  ])("announces the end of a sweep: %s", async (summary, said) => {
    db.studies = [running()];
    renderPage();
    await cancelButton();
    db.studies = [running({ status: "failed", summary_md: summary })];
    send("hpo.failed", { study_id: "s1" });
    await waitFor(() => expect(region()).toBe(said));
  });
});

describe("promoting a built-in network sweep", () => {
  it("does not offer regression models", async () => {
    db.models = [db.models[2]!, db.models[1]!];
    db.studies = [study({})];
    renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Promote to run" }));
    await screen.findByRole("option", { name: "Churn net" });
    expect(options("Model to train")).toEqual(["Churn net"]);
    expect(select("Model to train").value).toBe("tab");
  });

  it("says so when only regression models exist", async () => {
    db.models = [db.models[2]!];
    db.studies = [study({})];
    renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Promote to run" }));
    await screen.findByRole("option", { name: "no classification model in this project yet" });
    expect((screen.getByRole("button", { name: "Launch run" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("shows the server's refusal", async () => {
    post.mockResolvedValue({ error: { error: { message: "This sweep tuned a classifier." } } });
    db.studies = [study({})];
    renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Promote to run" }));
    const launchRun = screen.getByRole("button", { name: "Launch run" }) as HTMLButtonElement;
    await waitFor(() => expect(launchRun.disabled).toBe(false));
    await screen.findByRole("option", { name: "Churn net" });
    fireEvent.click(launchRun);
    expect((await screen.findByRole("alert")).textContent).toContain("tuned a classifier");
  });
});

describe("trial budgets", () => {
  it("sends the limits that were typed, and null otherwise", async () => {
    await openForm();
    fireEvent.change(screen.getByLabelText("Time limit per trial (seconds)"), {
      target: { value: "90" },
    });
    await launch();
    expect(sentBody().max_trial_seconds).toBe(90);
    expect(sentBody().max_trial_memory_mb).toBeNull();
  });

  it("offers a memory limit for a model of yours only", async () => {
    await openForm();
    fireEvent.change(screen.getByLabelText("Memory limit per trial (MB of RAM)"), {
      target: { value: "900" },
    });
    await launch();
    expect(sentBody().max_trial_memory_mb).toBe(900);
    cleanup();
    post.mockClear();
    await openForm();
    fireEvent.change(select("Model"), { target: { value: "" } });
    expect(screen.queryByLabelText("Memory limit per trial (MB of RAM)")).toBeNull();
  });

  it("shows the limits and why a trial was pruned", async () => {
    db.studies = [
      study({
        status: "running",
        objective: { direction: "maximize", max_trial_seconds: 90, max_trial_memory_mb: 900 },
      }),
    ];
    db.trials = [
      { number: 0, params: {}, value: null, state: "pruned", reason: "over the time budget" },
    ];
    renderPage();
    expect(await screen.findByText(/up to 90 s per trial · up to 900 MB per trial/)).toBeTruthy();
    expect(await screen.findByText("over the time budget")).toBeTruthy();
  });
});

describe("retrying a sweep", () => {
  const retryButton = () =>
    screen.findByRole("button", { name: "Retry sweep sweep" }) as Promise<HTMLButtonElement>;

  it("asks once", async () => {
    let answer: (value: object) => void = () => {};
    post.mockImplementation(() => new Promise((resolve) => (answer = resolve)));
    db.studies = [study({ status: "failed", best_params: null })];
    renderPage();
    const button = await retryButton();
    fireEvent.click(button);
    fireEvent.click(button);
    await waitFor(() => expect(post).toHaveBeenCalled());
    expect(button.disabled).toBe(true);
    expect(post.mock.calls).toEqual([
      ["/api/v1/hpo-studies/{study_id}/retry", { params: { path: { study_id: "s1" } } }],
    ]);
    await act(async () => answer({ data: {} }));
    await waitFor(() => expect(screen.getByRole("status").textContent).toBe("Retrying sweep."));
  });

  it("shows the refusal and is offered for failed sweeps only", async () => {
    post.mockResolvedValue({ error: { error: { message: "Every requested trial already ran." } } });
    db.studies = [
      study({ status: "failed", best_params: null }),
      study({ id: "s2", name: "done" }),
      study({ id: "s3", name: "going", status: "running" }),
    ];
    renderPage();
    fireEvent.click(await retryButton());
    expect((await screen.findByRole("alert")).textContent).toBe(
      "Every requested trial already ran.",
    );
    expect(screen.getAllByRole("button", { name: /^Retry sweep/ })).toHaveLength(1);
  });
});
