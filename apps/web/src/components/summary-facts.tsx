"use client";

import { Card } from "@/components/ui";
import { summaryFacts } from "@/lib/dataset-summary";

/** Headline numbers from the automatic analysis (FR-3.3). Renders nothing when
 * the analysis produced no recognised summary. */
export function SummaryFacts({ summary }: { summary: Record<string, unknown> | null | undefined }) {
  const facts = summaryFacts(summary);
  if (facts.length === 0) return null;
  return (
    <Card className="p-4">
      <h3 className="mb-3 text-sm font-medium text-fg-secondary">Summary</h3>
      <dl className="grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-3">
        {facts.map((f) => (
          <div key={f.label}>
            <dt className="text-xs text-fg-muted">{f.label}</dt>
            <dd className={`font-mono text-sm ${f.warn ? "text-warning" : "text-fg"}`}>{f.value}</dd>
          </div>
        ))}
      </dl>
    </Card>
  );
}
