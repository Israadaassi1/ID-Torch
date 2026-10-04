// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const downloadText = vi.fn();
const printHtml = vi.fn();
vi.mock("@/lib/doc-export", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/lib/doc-export")>();
  return {
    ...original,
    downloadText: (...a: unknown[]) => downloadText(...a),
    printHtml: (...a: unknown[]) => printHtml(...a),
  };
});

const post = vi.fn();
vi.mock("@/lib/api/client", () => ({
  api: { POST: (...a: unknown[]) => post(...a) },
  errorMessage: (e: unknown) => String(e),
}));

import { childrenText, DocViewer, type PreviousDoc, type ViewedDoc } from "@/components/doc-viewer";

afterEach(() => {
  cleanup();
  downloadText.mockReset();
  printHtml.mockReset();
  post.mockReset();
});

const doc: ViewedDoc = {
  id: "d2",
  title: "Model Card",
  version: 2,
  content_md: "# Model Card\n\nAccuracy 0.93\n\nNotes",
  pinned_sections: [],
};
const previous: PreviousDoc = { version: 1, content_md: "# Model Card\n\nAccuracy 0.80\n\nNotes" };

function renderDoc(document: ViewedDoc, previousDoc: PreviousDoc | null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <DocViewer doc={document} previous={previousDoc} />
    </QueryClientProvider>,
  );
}

describe("DocViewer", () => {
  it("renders the document and offers no diff without a previous version", () => {
    renderDoc(doc, null);
    expect(screen.getByRole("heading", { name: "Model Card", level: 1 })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /changes vs/i })).toBeNull();
  });

  it("shows the change counts on the button and toggles a line diff", () => {
    renderDoc(doc, previous);
    const toggle = screen.getByRole("button", { name: /changes vs v1/i });
    expect(toggle.textContent).toContain("+1");
    expect(toggle.textContent).toContain("−1");

    fireEvent.click(toggle);
    const diff = screen.getByRole("group", { name: "Changes since v1" });
    expect(within(diff).getByText("Accuracy 0.80").parentElement?.textContent).toContain("Removed:");
    expect(within(diff).getByText("Accuracy 0.93").parentElement?.textContent).toContain("Added:");
    expect(screen.getByRole("button", { name: /show document/i })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /show document/i }));
    expect(screen.queryByRole("group", { name: "Changes since v1" })).toBeNull();
  });

  it("says so when regeneration produced identical text", () => {
    renderDoc(doc, { version: 1, content_md: doc.content_md });
    fireEvent.click(screen.getByRole("button", { name: /changes vs v1/i }));
    expect(screen.getByText(/No differences/)).toBeTruthy();
  });

  it("downloads the Markdown under a slugged, versioned filename", () => {
    renderDoc(doc, null);
    fireEvent.click(screen.getByRole("button", { name: "Download .md" }));
    expect(downloadText).toHaveBeenCalledWith("model-card-v2.md", doc.content_md);
  });

  it("prints the rendered document, even while the diff is showing", () => {
    renderDoc(doc, previous);
    fireEvent.click(screen.getByRole("button", { name: /changes vs v1/i }));
    fireEvent.click(screen.getByRole("button", { name: /print/i }));
    expect(printHtml).toHaveBeenCalledTimes(1);
    const html = String(printHtml.mock.calls[0][0]);
    expect(html).toContain("<h1>Model Card</h1>");
    expect(html).toContain("Accuracy 0.93");
    expect(html).not.toContain("Accuracy 0.80");
  });

  it("copies the Markdown to the clipboard and confirms", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    renderDoc(doc, null);
    fireEvent.click(screen.getByRole("button", { name: "Copy Markdown" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Copied" })).toBeTruthy());
    expect(writeText).toHaveBeenCalledWith(doc.content_md);
  });

  it("offers a pin toggle per H2 section and posts heading + pinned state", async () => {
    post.mockResolvedValue({ error: undefined });
    const withSection: ViewedDoc = {
      id: "d3",
      title: "Report",
      version: 1,
      content_md: "# Report\n\n## Notes\n\nSome notes.\n",
      pinned_sections: [],
    };
    renderDoc(withSection, null);
    const pinBtn = screen.getByRole("button", { name: /pin.*notes/i });
    expect(pinBtn.getAttribute("aria-pressed")).toBe("false");

    fireEvent.click(pinBtn);
    await waitFor(() =>
      expect(post).toHaveBeenCalledWith(
        "/api/v1/documents/{document_id}/pin",
        expect.objectContaining({
          params: { path: { document_id: "d3" } },
          body: { heading: "Notes", pinned: true },
        }),
      ),
    );
  });

  it("shows a pinned section as already pinned and toggles it off", async () => {
    post.mockResolvedValue({ error: undefined });
    const pinnedDoc: ViewedDoc = {
      id: "d3",
      title: "Report",
      version: 1,
      content_md: "# Report\n\n## Notes\n\nSome notes.\n",
      pinned_sections: ["Notes"],
    };
    renderDoc(pinnedDoc, null);
    const pinBtn = screen.getByRole("button", { name: /unpin.*notes/i });
    expect(pinBtn.getAttribute("aria-pressed")).toBe("true");

    fireEvent.click(pinBtn);
    await waitFor(() =>
      expect(post).toHaveBeenCalledWith(
        "/api/v1/documents/{document_id}/pin",
        expect.objectContaining({ body: { heading: "Notes", pinned: false } }),
      ),
    );
  });
});

describe("childrenText", () => {
  it("passes a plain string through", () => {
    expect(childrenText("Notes")).toBe("Notes");
  });

  it("flattens an array of mixed strings and elements", () => {
    expect(childrenText(["Set", "up", " ", "steps"])).toBe("Setup steps");
  });

  it("recurses into an element's own children (e.g. a bolded heading)", () => {
    const bold = { props: { children: "Datasets" } } as unknown as ReactElement;
    expect(childrenText(bold)).toBe("Datasets");
  });

  it("is empty for null/undefined", () => {
    expect(childrenText(null)).toBe("");
    expect(childrenText(undefined)).toBe("");
  });
});
