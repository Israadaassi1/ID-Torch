import { describe, expect, it } from "vitest";

import { buildPrintHtml, exportFilename } from "./doc-export";

describe("exportFilename", () => {
  it("slugifies the title and appends the version and extension", () => {
    expect(exportFilename("Model Card", 3, "md")).toBe("model-card-v3.md");
    expect(exportFilename("README", 1, ".md")).toBe("readme-v1.md");
  });

  it("removes accents and punctuation", () => {
    expect(exportFilename("Résumé: v2 (draft)!", 2, "md")).toBe("resume-v2-draft-v2.md");
  });

  it("is safe for every filesystem and never empty", () => {
    expect(exportFilename('a/b\\c:d*e?f"g<h>i|j', 1, "md")).toBe("a-b-c-d-e-f-g-h-i-j-v1.md");
    expect(exportFilename("!!!", 1, "md")).toBe("document-v1.md");
    expect(exportFilename("", 4, "md")).toBe("document-v4.md");
  });

  it("caps very long titles without leaving a trailing dash", () => {
    const name = exportFilename(`${"word ".repeat(40)}`, 1, "md");
    expect(name.length).toBeLessThanOrEqual(60 + "-v1.md".length);
    expect(name).not.toMatch(/-+-v1\.md$/);
  });
});

describe("buildPrintHtml", () => {
  it("wraps the body in a standalone printable page", () => {
    const html = buildPrintHtml("My doc", "<h1>Hi</h1><p>text</p>");
    expect(html.startsWith("<!doctype html>")).toBe(true);
    expect(html).toContain("<article><h1>Hi</h1><p>text</p></article>");
    expect(html).toContain("@page");
  });

  it("escapes the title so it cannot inject markup", () => {
    const html = buildPrintHtml('</title><script>alert(1)</script>"', "<p>x</p>");
    expect(html).toContain("<title>&lt;/title&gt;&lt;script&gt;alert(1)&lt;/script&gt;&quot;</title>");
    expect(html).not.toContain("<script>alert(1)</script>");
  });
});
