/** WCAG 2.1 contrast ratios (NFR-5, R8.1).
 *
 *  Contrast is arithmetic, not taste: the ratio between two colours follows
 *  from their sRGB relative luminance, so a palette either passes AA or it
 *  does not, and the only way to know is to compute it. These helpers exist
 *  so `contrast.test.ts` can assert the *real* design tokens — parsed out of
 *  globals.css rather than copied here, which would let the copy drift from
 *  the palette it claims to check. */

/** AA minimum for normal-size body text. */
export const AA_NORMAL_TEXT = 4.5;
/** AA minimum for large text (>=18.66px bold or >=24px) and UI boundaries. */
export const AA_LARGE_TEXT_OR_UI = 3;

/** One sRGB channel (0-255) to its linear-light value. */
function channelToLinear(value: number): number {
  const c = value / 255;
  return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/** Parses #rgb or #rrggbb into 0-255 channels. */
export function parseHex(hex: string): [number, number, number] {
  const h = hex.trim().replace(/^#/, "");
  const full =
    h.length === 3
      ? h
          .split("")
          .map((c) => c + c)
          .join("")
      : h;
  if (!/^[0-9a-fA-F]{6}$/.test(full)) throw new Error(`not a hex colour: ${hex}`);
  return [
    parseInt(full.slice(0, 2), 16),
    parseInt(full.slice(2, 4), 16),
    parseInt(full.slice(4, 6), 16),
  ];
}

/** WCAG relative luminance. The green coefficient dominates because human
 *  vision is most sensitive to it — which is why two colours can look equally
 *  "bright" and still contrast very differently. */
export function relativeLuminance(hex: string): number {
  const [r, g, b] = parseHex(hex);
  return (
    0.2126 * channelToLinear(r) + 0.7152 * channelToLinear(g) + 0.0722 * channelToLinear(b)
  );
}

/** Contrast ratio between two colours, 1 (identical) to 21 (black on white).
 *  Order-independent, as WCAG defines it. */
export function contrastRatio(a: string, b: string): number {
  const la = relativeLuminance(a);
  const lb = relativeLuminance(b);
  const lighter = Math.max(la, lb);
  const darker = Math.min(la, lb);
  return (lighter + 0.05) / (darker + 0.05);
}

/** The `--name: #value;` custom properties declared in a CSS source. */
export function parseCssColorTokens(css: string): Record<string, string> {
  const tokens: Record<string, string> = {};
  for (const match of css.matchAll(/--([\w-]+)\s*:\s*(#[0-9a-fA-F]{3,6})\s*;/g)) {
    tokens[match[1]] = match[2];
  }
  return tokens;
}
