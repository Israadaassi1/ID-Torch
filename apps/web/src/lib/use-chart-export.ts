import { useRef, useState } from "react";

import {
  chartExportFilename,
  downloadDataUrl,
  serializeSvgElement,
  svgMarkupToPngDataUrl,
} from "@/lib/chart-export";

/** Wires an `<svg>` ref to PNG export (R4.5, FR-4.1).
 *
 *  Extracted when the PCA projection scatter became the second chart to
 *  need this: serialize → rasterize → download, plus the error state, was
 *  otherwise about to exist twice verbatim. Rasterization is the part most
 *  likely to need fixing (DPI scale, background fill, namespace handling),
 *  so a second copy would have been the kind that silently drifts.
 *
 *  Returns an error rather than throwing: a failed export must leave the
 *  chart on screen and readable, not take the page down with it. */
export function useSvgPngExport(title: string, width: number, height: number) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [exportError, setExportError] = useState<string | null>(null);

  async function exportPng(): Promise<void> {
    const svg = svgRef.current;
    if (svg === null) return;
    setExportError(null);
    try {
      const markup = serializeSvgElement(svg, width, height);
      const dataUrl = await svgMarkupToPngDataUrl(markup, width, height);
      downloadDataUrl(chartExportFilename(title), dataUrl);
    } catch (e) {
      setExportError(e instanceof Error ? e.message : "Could not export the chart.");
    }
  }

  return { svgRef, exportError, exportPng };
}
