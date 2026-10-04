// @vitest-environment jsdom
import { describe, expect, it } from "vitest";

import { chartExportFilename, serializeSvgElement } from "./chart-export";

describe("chartExportFilename", () => {
  it("slugifies the title and appends .png", () => {
    expect(chartExportFilename("val/accuracy")).toBe("val-accuracy.png");
    expect(chartExportFilename("Loss")).toBe("loss.png");
  });

  it("removes accents and punctuation", () => {
    expect(chartExportFilename("Résumé: score (draft)!")).toBe("resume-score-draft.png");
  });

  it("is safe for every filesystem and never empty", () => {
    expect(chartExportFilename('a/b\\c:d*e?f"g<h>i|j')).toBe("a-b-c-d-e-f-g-h-i-j.png");
    expect(chartExportFilename("!!!")).toBe("chart.png");
    expect(chartExportFilename("")).toBe("chart.png");
  });

  it("caps very long titles without leaving a trailing dash", () => {
    const name = chartExportFilename("word ".repeat(40));
    expect(name.length).toBeLessThanOrEqual(60 + ".png".length);
    expect(name).not.toMatch(/-\.png$/);
  });
});

describe("serializeSvgElement", () => {
  it("adds an explicit namespace and pixel size, without mutating the original", () => {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 560 180");
    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("r", "2.5");
    svg.appendChild(circle);

    const markup = serializeSvgElement(svg, 560, 180);
    expect(markup).toContain('xmlns="http://www.w3.org/2000/svg"');
    expect(markup).toContain('width="560"');
    expect(markup).toContain('height="180"');
    expect(markup).toContain("<circle");
    // The live element in the DOM is untouched — only the serialized clone changed.
    expect(svg.getAttribute("width")).toBeNull();
  });
});
