/** Exporting a generated document (FR-15.2): Markdown download and print / PDF. */

/** `model-card-v3.md` — lowercase, safe on every filesystem, never empty. */
export function exportFilename(title: string, version: number, ext: string): string {
  const slug =
    title
      .normalize("NFKD")
      .replace(/[̀-ͯ]/g, "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 60)
      .replace(/-+$/, "") || "document";
  return `${slug}-v${version}.${ext.replace(/^\./, "")}`;
}

const escapeHtml = (s: string) =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

const PRINT_CSS = `
  @page { margin: 18mm; }
  * { box-sizing: border-box; }
  body { font: 11pt/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; color: #111; background: #fff; margin: 0; }
  article { max-width: 720px; margin: 0 auto; }
  h1, h2, h3, h4 { line-height: 1.25; margin: 1.4em 0 0.5em; page-break-after: avoid; }
  h1 { font-size: 20pt; } h2 { font-size: 15pt; border-bottom: 1px solid #ddd; padding-bottom: 0.2em; } h3 { font-size: 12.5pt; }
  p, ul, ol { margin: 0.6em 0; }
  a { color: #1a4fd8; text-decoration: none; }
  code { font: 9.5pt ui-monospace, Consolas, monospace; background: #f3f3f5; padding: 0.1em 0.3em; border-radius: 3px; }
  pre { background: #f3f3f5; padding: 10px 12px; border-radius: 6px; overflow-wrap: anywhere; white-space: pre-wrap; page-break-inside: avoid; }
  pre code { background: none; padding: 0; }
  table { border-collapse: collapse; width: 100%; margin: 0.8em 0; page-break-inside: avoid; }
  th, td { border: 1px solid #ccc; padding: 4px 8px; text-align: left; }
  th { background: #f3f3f5; }
  blockquote { border-left: 3px solid #ccc; margin: 0.8em 0; padding: 0 0 0 12px; color: #444; }
  img { max-width: 100%; }
  [data-doc-ui] { display: none; }
`;

/** A standalone HTML page for printing. `bodyHtml` must already be safe HTML
 * (the app's own rendered Markdown); the title is escaped here. */
export function buildPrintHtml(title: string, bodyHtml: string): string {
  return `<!doctype html><html><head><meta charset="utf-8"><title>${escapeHtml(title)}</title><style>${PRINT_CSS}</style></head><body><article>${bodyHtml}</article></body></html>`;
}

/** Save text as a file via a temporary link. */
export function downloadText(filename: string, text: string, mime = "text/markdown;charset=utf-8"): void {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  // Revoke after the click has been processed so the download can start.
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

/** Open the browser's print dialog for `html` (choose "Save as PDF" there).
 * A hidden iframe keeps the app's own layout and scroll containers out of it. */
export function printHtml(html: string): void {
  const frame = document.createElement("iframe");
  frame.setAttribute("aria-hidden", "true");
  frame.style.cssText = "position:fixed;width:0;height:0;border:0;visibility:hidden;";
  const cleanup = () => frame.remove();
  frame.onload = () => {
    const win = frame.contentWindow;
    if (!win) return cleanup();
    win.addEventListener("afterprint", cleanup);
    win.focus();
    win.print();
    // Some browsers never fire afterprint; don't leak the frame.
    setTimeout(cleanup, 60_000);
  };
  frame.srcdoc = html;
  document.body.appendChild(frame);
}
