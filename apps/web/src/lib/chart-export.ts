/** PNG export for the SVG line charts (R4.5, FR-4.1): give a chart's title a
 * filesystem-safe filename, then rasterize its serialized SVG markup onto an
 * offscreen canvas. The rasterizer needs a real DOM (Image decoding, canvas),
 * so only the filename logic is unit-testable — the rest is exercised by the
 * browser harness (docs/09-testing-strategy.md's non-unit tier). */

/** "val/accuracy.png" — lowercase, safe on every filesystem, never empty. */
export function chartExportFilename(title: string): string {
  const slug =
    title
      .normalize("NFKD")
      .replace(/[̀-ͯ]/g, "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 60)
      .replace(/-+$/, "") || "chart";
  return `${slug}.png`;
}

/** Serialized SVG markup → a PNG data URL, drawn at `scale`x for a crisp
 * export on high-DPI screens. `background` fills the canvas first since SVG
 * itself is transparent and the app's charts assume the dark surface. */
export async function svgMarkupToPngDataUrl(
  svgMarkup: string,
  width: number,
  height: number,
  { scale = 2, background = "#11141B" }: { scale?: number; background?: string } = {},
): Promise<string> {
  const svgUrl = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svgMarkup)}`;
  const image = await new Promise<HTMLImageElement>((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not rasterize the chart."));
    img.src = svgUrl;
  });
  const canvas = document.createElement("canvas");
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas is not supported in this browser.");
  ctx.fillStyle = background;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/png");
}

/** An `<svg>` element (as currently laid out in the DOM) → standalone XML
 * markup with an explicit namespace and pixel size, which is required for it
 * to rasterize correctly outside the page's own stylesheet context. */
export function serializeSvgElement(svg: SVGSVGElement, width: number, height: number): string {
  const clone = svg.cloneNode(true) as SVGSVGElement;
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  clone.setAttribute("width", String(width));
  clone.setAttribute("height", String(height));
  return new XMLSerializer().serializeToString(clone);
}

/** Save a data URL as a file via a temporary link — works for `data:` URLs
 * directly, no Blob/object-URL conversion needed. */
export function downloadDataUrl(filename: string, dataUrl: string): void {
  const link = document.createElement("a");
  link.href = dataUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
}
