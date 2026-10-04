// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const get = vi.fn();
vi.mock("@/lib/api/client", () => ({
  api: { GET: (...a: unknown[]) => get(...a) },
}));

import { LayerExplainer } from "@/components/layer-explainer";

afterEach(() => {
  cleanup();
  get.mockReset();
});

function explainer(overrides: Record<string, unknown> = {}) {
  return {
    layer_type: "Linear",
    purpose: "A fully-connected layer.",
    operation: "y = x @ Wᵀ + b",
    operation_latex: String.raw`y = xW^\top + b`,
    computational_cost: "O(in x out)",
    alternatives: ["Conv1d"],
    best_practices: ["Flatten first."],
    docs_url: "https://pytorch.org/docs/stable/generated/torch.nn.Linear.html",
    source: "curated",
    ...overrides,
  };
}

function renderExplainer() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <LayerExplainer layerType="Linear" />
    </QueryClientProvider>,
  );
}

describe("LayerExplainer formula", () => {
  it("typesets the LaTeX with KaTeX", async () => {
    get.mockResolvedValue({ data: explainer() });
    const { container } = renderExplainer();
    await screen.findByText("A fully-connected layer.");
    expect(container.querySelector(".katex")).not.toBeNull();
    // MathML is included so screen readers can read the formula.
    expect(container.querySelector("math")).not.toBeNull();
  });

  it("falls back to the plain source when the LaTeX is malformed", async () => {
    get.mockResolvedValue({ data: explainer({ operation_latex: String.raw`\frac{1}{` }) });
    const { container } = renderExplainer();
    await screen.findByText("A fully-connected layer.");
    expect(container.querySelector(".katex")).toBeNull();
    expect(screen.getByText(String.raw`\frac{1}{`)).toBeTruthy();
  });

  it("does not turn AI-supplied link commands into links", async () => {
    get.mockResolvedValue({
      data: explainer({ source: "ai", operation_latex: String.raw`\href{javascript:alert(1)}{x}` }),
    });
    const { container } = renderExplainer();
    await screen.findByText("A fully-connected layer.");
    expect(container.querySelector(".katex")).toBeNull();
    expect(container.querySelector('a[href^="javascript"]')).toBeNull();
    expect(screen.getByText("AI-generated")).toBeTruthy();
  });

  it("omits the formula block when there is no LaTeX", async () => {
    get.mockResolvedValue({ data: explainer({ operation_latex: null }) });
    const { container } = renderExplainer();
    await screen.findByText("A fully-connected layer.");
    expect(container.querySelector(".katex")).toBeNull();
  });
});
