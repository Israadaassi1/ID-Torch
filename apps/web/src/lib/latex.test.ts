import { describe, expect, it } from "vitest";

import { renderLatex } from "./latex";

describe("renderLatex", () => {
  it("renders the formulas the curated explainers use", () => {
    for (const src of [
      String.raw`y = xW^\top + b`,
      String.raw`y_{c} = b_c + \sum_{k} W_{c,k} \star x_k`,
      String.raw`y = \gamma \frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}} + \beta`,
    ]) {
      const html = renderLatex(src);
      expect(html).not.toBeNull();
      expect(html).toContain('class="katex');
    }
  });

  it("includes MathML so screen readers get the formula", () => {
    expect(renderLatex("x^2")).toContain("<math");
  });

  it("returns null for blank or malformed input instead of throwing", () => {
    expect(renderLatex("")).toBeNull();
    expect(renderLatex("   ")).toBeNull();
    expect(renderLatex(String.raw`\frac{1}{`)).toBeNull();
    expect(renderLatex(String.raw`\notacommand{x}`)).toBeNull();
  });

  it("rejects links and images from untrusted source", () => {
    for (const src of [
      String.raw`\href{javascript:alert(1)}{click}`,
      String.raw`\url{https://evil.example}`,
      String.raw`\includegraphics{https://evil.example/x.png}`,
    ]) {
      expect(renderLatex(src)).toBeNull();
    }
  });

  it("stops runaway macro expansion", () => {
    expect(renderLatex(String.raw`\def\a{\a\a}\a`)).toBeNull();
  });
});
