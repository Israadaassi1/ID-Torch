"use client";

import { useQuery } from "@tanstack/react-query";
import ReactMarkdown from "react-markdown";

import { Badge, Card } from "@/components/ui";
import { api } from "@/lib/api/client";

type Fix = { title: string; detail?: string };

/** Normalise the loosely-typed `fixes` JSON: tolerate bare strings from older rows. */
export function normalizeFixes(raw: unknown): Fix[] {
  if (!Array.isArray(raw)) return [];
  return raw.flatMap((f): Fix[] => {
    if (typeof f === "string") return [{ title: f }];
    if (f && typeof f === "object" && typeof (f as Fix).title === "string") {
      const { title, detail } = f as Fix;
      return [{ title, detail: typeof detail === "string" && detail ? detail : undefined }];
    }
    return [];
  });
}

/** AI Debugger card (FR-9.2): root cause, explanation and ranked fixes for a
 * failed run. The diagnosis is written asynchronously after the failure, so
 * a 404 means "still analysing" and we keep polling. */
export function DiagnosisCard({ runId }: { runId: string }) {
  const diagnosis = useQuery({
    queryKey: ["run-diagnosis", runId],
    queryFn: async () => {
      const { data, response } = await api.GET("/api/v1/runs/{run_id}/diagnosis", {
        params: { path: { run_id: runId } },
      });
      if (response.status === 404) return null;
      if (!data) throw new Error(`Diagnosis request failed (${response.status})`);
      return data;
    },
    refetchInterval: (q) => (q.state.data === null ? 3000 : false),
  });

  if (diagnosis.isLoading) return null;

  if (!diagnosis.data) {
    return (
      <Card className="flex items-center gap-2 p-4 text-sm text-fg-secondary">
        <span className="size-1.5 animate-pulse rounded-full bg-primary" />
        AI Debugger is analysing this failure…
      </Card>
    );
  }

  const fixes = normalizeFixes(diagnosis.data.fixes);
  return (
    <Card className="border-primary/30 p-5">
      <div className="mb-3 flex items-center gap-2">
        <h3 className="text-sm font-medium text-primary">✦ AI Debugger</h3>
        <Badge tone="danger">{diagnosis.data.error_class.replaceAll("_", " ")}</Badge>
      </div>
      <p className="mb-2 text-sm font-medium text-fg">{diagnosis.data.root_cause}</p>
      <div className="markdown-body max-w-none text-sm">
        <ReactMarkdown>{diagnosis.data.explanation_md}</ReactMarkdown>
      </div>
      {fixes.length > 0 && (
        <div className="mt-4">
          <h4 className="mb-2 text-xs font-medium uppercase tracking-wide text-fg-muted">
            Suggested fixes
          </h4>
          <ol className="flex flex-col gap-2">
            {fixes.map((fix, i) => (
              <li key={i} className="flex gap-3 rounded-lg bg-elevated px-3 py-2">
                <span className="font-mono text-xs text-accent">{i + 1}</span>
                <div>
                  <p className="text-sm text-fg">{fix.title}</p>
                  {fix.detail && <p className="text-xs text-fg-secondary">{fix.detail}</p>}
                </div>
              </li>
            ))}
          </ol>
        </div>
      )}
    </Card>
  );
}
