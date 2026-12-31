// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import fixtures from "@/lib/ir.fixtures.json";

const version = (id: string, n: number, name: string) => ({
  id,
  version: n,
  ir: { ...fixtures.valid.mlp.ir, name },
  shape_report: null,
});
let versions = [version("v1", 1, "First")];
const model = (id: string, name: string) => ({ id, name, task: "tabular_classification" });

vi.mock("@/lib/api/client", () => ({
  api: {
    GET: async (path: string) => {
      if (path.endsWith("/models")) return { data: [model("m1", "Alpha"), model("m2", "Beta")] };
      if (path.endsWith("/versions")) return { data: versions };
      if (path.endsWith("/files")) return { data: { files: {} } };
      return { data: [] };
    },
    PUT: async (_: string, { body }: { body: { ir: { name: string } } }) => {
      versions = [version("v2", 2, body.ir.name), ...versions];
      return { data: {} };
    },
  },
  errorMessage: (e: unknown) => String(e),
  errorDetails: () => null,
}));
vi.mock("next/navigation", () => ({
  useParams: () => ({ projectId: "p1" }),
  useSearchParams: () => new URLSearchParams(),
}));
vi.mock("@/lib/ws", () => ({ studioSocket: { subscribe: () => () => {}, setViewing: () => {} } }));
vi.mock("@monaco-editor/react", () => ({ default: () => null }));

import ModelsPage from "./page";

const confirm = vi.fn();
let client: QueryClient;

beforeEach(() => {
  versions = [version("v1", 1, "First")];
  window.confirm = confirm;
  confirm.mockReturnValue(false);
});
afterEach(() => {
  cleanup();
  confirm.mockReset();
});

const button = (name: string | RegExp) => screen.getByRole("button", { name });
const className = () => screen.getByRole("textbox", { name: "Class name" }) as HTMLInputElement;

async function editDraft() {
  client = new QueryClient();
  render(
    <QueryClientProvider client={client}>
      <ModelsPage />
    </QueryClientProvider>,
  );
  fireEvent.click(await screen.findByRole("button", { name: "builder" }));
  fireEvent.change(await screen.findByRole("textbox", { name: "Class name" }), { target: { value: "Draft" } });
}

const teammateSaves = async () => {
  versions = [version("v2", 2, "Theirs"), ...versions];
  await act(() => client.invalidateQueries({ queryKey: ["model-versions"] }));
};

describe("unsaved builder edits", () => {
  it("survive a newer version, which is offered instead", async () => {
    await editDraft();
    await teammateSaves();
    await screen.findByRole("button", { name: "v2" });
    expect(className().value).toBe("Draft");
    confirm.mockReturnValue(true);
    fireEvent.click(button(/Load v2/));
    expect(className().value).toBe("Theirs");
  });

  it("are not dropped by switching tab, version or model without asking", async () => {
    await editDraft();
    await teammateSaves();
    await screen.findByRole("button", { name: "v2" });
    for (const name of ["code", "v2", /^Beta/]) fireEvent.click(button(name));
    expect(confirm).toHaveBeenCalledTimes(3);
    expect(className().value).toBe("Draft");
    confirm.mockReturnValue(true);
    fireEvent.click(button("structure"));
    fireEvent.click(button("builder"));
    expect(className().value).toBe("Theirs");
  });

  it("are done with once you save them: the new version loads", async () => {
    await editDraft();
    fireEvent.click(button("Save as new version"));
    await screen.findByRole("button", { name: "v2" });
    expect(className().value).toBe("Draft");
    fireEvent.click(button("code"));
    expect(confirm).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: /Load v/ })).toBeNull();
  });

  it("do not raise a question when there are none", async () => {
    await editDraft();
    fireEvent.click(button("Undo"));
    fireEvent.click(button("code"));
    expect(confirm).not.toHaveBeenCalled();
  });
});
