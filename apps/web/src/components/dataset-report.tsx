"use client";

import { useRef } from "react";
import ReactMarkdown from "react-markdown";

import { ChartBody, useDatasetCharts, type ChartManifest } from "@/components/dataset-charts";
import { Button, Card } from "@/components/ui";
import { buildPrintHtml, printHtml } from "@/lib/doc-export";

const MAX_REPORT_HISTOGRAMS = 4;

/** Which stored charts the report carries: all of them, except that a wide
 * table's histograms are capped, columns named by a finding first. Decided here
 * from the manifest, never by the report's text. */
export function reportCharts(
  manifest: ChartManifest | null,
  findings: Record<string, unknown>[],
): ChartManifest["charts"] {
  const charts = manifest?.charts ?? [];
  const flagged = new Set(
    findings.map((f) => `hist_${(f.evidence as { column?: string } | undefined)?.column}`),
  );
  const histograms = charts.filter((c) => c.type === "histogram");
  const kept = new Set(
    [
      ...histograms.filter((c) => flagged.has(c.key)),
      ...histograms.filter((c) => !flagged.has(c.key)),
    ]
      .slice(0, MAX_REPORT_HISTOGRAMS)
      .map((c) => c.key),
  );
  return charts.filter((c) => c.type !== "histogram" || kept.has(c.key));
}

/** The AI dataset report with its charts (FR-3.5, FR-4.3). */
export function DatasetReport({
  versionId,
  title,
  markdown,
  manifest,
  findings,
}: {
  versionId: string;
  title: string;
  markdown: string;
  manifest: ChartManifest | null;
  findings: Record<string, unknown>[];
}) {
  const bodyRef = useRef<HTMLDivElement>(null);
  const charts = useDatasetCharts(versionId, manifest);
  const wanted = reportCharts(manifest, findings);
  const figures = wanted.flatMap(
    (entry) => charts.charts.find((c) => c.key === entry.key) ?? [],
  );
  const missing = wanted.filter((entry) => charts.missing.includes(entry.key));

  return (
    <Card className="p-5">
      <div className="mb-3 flex items-center justify-between gap-2">
        <h3 className="text-sm font-medium text-primary">AI analysis</h3>
        <Button
          variant="ghost"
          className="px-3 py-1 text-xs"
          title="Opens the print dialog; choose “Save as PDF”"
          disabled={charts.isLoading}
          onClick={() => printHtml(buildPrintHtml(title, bodyRef.current?.innerHTML ?? ""))}
        >
          Print / PDF
        </Button>
      </div>
      <div ref={bodyRef}>
        <div className="markdown-body max-w-none overflow-x-auto break-words">
          {/* No images from the model: the only figures are the stored charts. */}
          <ReactMarkdown disallowedElements={["img"]}>{markdown}</ReactMarkdown>
        </div>
        {figures.map((chart) => (
          <figure key={chart.key} className="mt-5">
            <figcaption className="mb-3 text-sm font-medium text-fg-secondary">
              {chart.title}
            </figcaption>
            <ChartBody chart={chart} />
          </figure>
        ))}
        {missing.map((entry) => (
          <p key={entry.key} className="mt-3 text-xs text-fg-muted">
            The chart “{entry.title}” could not be loaded.
          </p>
        ))}
      </div>
    </Card>
  );
}
