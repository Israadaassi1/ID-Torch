import katex from "katex";

/** Render a LaTeX formula to HTML for the layer explainers (FR-17.1).
 *
 * The source can be AI-generated (FR-17.2 fallback explainers), so it is treated
 * as untrusted: `trust: false` blocks \href, \url, \includegraphics and friends,
 * and size/expansion limits stop pathological macros. On any parse error this
 * returns null so the caller can show the plain source instead of an error. */
// KaTeX does not throw for commands blocked by `trust: false` (href, url, ...);
// it paints them in the error color instead. A sentinel color lets us spot that.
const ERROR_COLOR = "#cc0001";

export function renderLatex(source: string): string | null {
  const latex = source.trim();
  if (!latex) return null;
  try {
    const html = katex.renderToString(latex, {
      displayMode: true,
      throwOnError: true,
      errorColor: ERROR_COLOR,
      trust: false,
      strict: "ignore",
      maxSize: 20,
      maxExpand: 200,
      output: "htmlAndMathml",
    });
    return html.includes(ERROR_COLOR) ? null : html;
  } catch {
    return null;
  }
}
