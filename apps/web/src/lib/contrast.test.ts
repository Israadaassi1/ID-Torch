import { readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import {
  AA_LARGE_TEXT_OR_UI,
  AA_NORMAL_TEXT,
  contrastRatio,
  parseCssColorTokens,
  parseHex,
  relativeLuminance,
} from "./contrast";

describe("contrast maths", () => {
  it("matches the WCAG reference extremes", () => {
    expect(contrastRatio("#000000", "#ffffff")).toBeCloseTo(21, 2);
    expect(contrastRatio("#ffffff", "#ffffff")).toBeCloseTo(1, 5);
    expect(relativeLuminance("#000000")).toBe(0);
    expect(relativeLuminance("#ffffff")).toBeCloseTo(1, 5);
  });
  it("is order-independent, as WCAG defines it", () => {
    expect(contrastRatio("#7f8896", "#11141b")).toBeCloseTo(
      contrastRatio("#11141b", "#7f8896"),
      10,
    );
  });
  it("expands shorthand hex and rejects nonsense", () => {
    expect(parseHex("#fff")).toEqual([255, 255, 255]);
    expect(parseHex("0a0c10")).toEqual([10, 12, 16]);
    expect(() => parseHex("#xyzxyz")).toThrow(/hex colour/);
  });
});

// Parsed from the real stylesheet, not copied: a hard-coded duplicate would
// keep passing after someone edited the palette, which is the one failure this
// test exists to prevent.
const CSS = readFileSync(join(__dirname, "..", "app", "globals.css"), "utf8");
const TOKENS = parseCssColorTokens(CSS);

const BACKGROUNDS = ["bg-base", "bg-surface", "bg-elevated"] as const;

describe("design tokens meet WCAG AA (NFR-5)", () => {
  it("finds the tokens it means to check", () => {
    for (const name of [...BACKGROUNDS, "text-primary", "text-secondary", "text-muted"]) {
      expect(TOKENS[name], `--${name} missing from globals.css`).toBeDefined();
    }
  });

  // Foregrounds that carry real body text. Each must clear 4.5:1 on every
  // surface it can appear on — the surfaces differ by only a few points of
  // lightness, so the lightest one (elevated) is always the binding case.
  it.each(["text-primary", "text-secondary", "text-muted"])(
    "--%s passes normal-text contrast on every surface",
    (fg) => {
      for (const bg of BACKGROUNDS) {
        const ratio = contrastRatio(TOKENS[fg], TOKENS[bg]);
        expect(
          ratio,
          `--${fg} on --${bg} is ${ratio.toFixed(2)}:1, below AA's ${AA_NORMAL_TEXT}:1`,
        ).toBeGreaterThanOrEqual(AA_NORMAL_TEXT);
      }
    },
  );

  // Status colours are used for text (badges, findings, alert copy).
  it.each(["success", "warning", "danger", "accent"])(
    "--%s passes normal-text contrast on every surface",
    (fg) => {
      for (const bg of BACKGROUNDS) {
        const ratio = contrastRatio(TOKENS[fg], TOKENS[bg]);
        expect(
          ratio,
          `--${fg} on --${bg} is ${ratio.toFixed(2)}:1, below AA's ${AA_NORMAL_TEXT}:1`,
        ).toBeGreaterThanOrEqual(AA_NORMAL_TEXT);
      }
    },
  );

  /** `--primary` is a documented exception, not an oversight.
   *
   *  It is used both ways, and the two uses pull in opposite directions:
   *  as text on a surface it measures 4.50/4.24/3.96 (needs to get *lighter*
   *  to reach 4.5), while as a button fill under --text-primary it measures
   *  3.95 (needs to get *darker*). Lightening it to pass as text drops the
   *  fill case to 3.47, so no single value satisfies both; even pure white on
   *  today's purple is only 4.35.
   *
   *  Resolving it properly means splitting the token — a darker `--primary`
   *  for fills and a lighter one for text/links — which changes the brand's
   *  appearance across ~69 call sites and is a design decision rather than a
   *  contrast fix. Until that is made, this test pins the status quo at the
   *  3:1 UI/large-text threshold so the situation cannot quietly get worse. */
  it("--primary meets the 3:1 UI threshold, the known exception", () => {
    for (const bg of BACKGROUNDS) {
      const ratio = contrastRatio(TOKENS["primary"], TOKENS[bg]);
      expect(ratio).toBeGreaterThanOrEqual(AA_LARGE_TEXT_OR_UI);
    }
    // Pinned so a change in either direction is deliberate and visible here.
    expect(contrastRatio(TOKENS["primary"], TOKENS["bg-elevated"])).toBeLessThan(
      AA_NORMAL_TEXT,
    );
    expect(contrastRatio(TOKENS["text-primary"], TOKENS["primary"])).toBeLessThan(
      AA_NORMAL_TEXT,
    );
  });
});
