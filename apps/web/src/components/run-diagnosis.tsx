"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import ReactMarkdown from "react-markdown";

import { Badge, Button, Card, ErrorText } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";

type Fix = { title: string; detail?: string; configPatch?: Record<string, number> };

/** Normalise the loosely-typed `fixes` JSON: tolerate bare strings from older
 * rows, and pick up `config_patch` (FR-9.1 "applyable plan") where present. */
export function normalizeFixes(raw: unknown): Fix[] {
  if (!Array.isArray(raw)) return [];
  return raw.flatMap((f): Fix[] => {
    if (typeof f === "string") return [{ title: f }];
    if (f && typeof f === "object" && typeof (f as Fix).title === "string") {
      const { title, detail } = f as Fix;
      const rawPatch = (f as Record<string, unknown>).config_patch;
      const configPatch =
        rawPatch && typeof rawPatch === "object" && !Array.isArray(rawPatch)
          ? (rawPatch as Record<string, number>)
          : undefined;
      return [
        {
          title,
          detail: typeof detail === "string" && detail ? detail : undefined,
          configPatch,
        },
      ];
    }
    return [];
  });
}

export function formatConfigPatch(patch: Record<string, number>): string {
  return Object.entries(patch)
    .map(([key, value]) => `${key}=${value}`)
    .join(", ");
}

export type CodeRef = { file: string; line: number | null; note?: string };

/** Normalise the loosely-typed `code_refs` JSON (FR-9.1): a `file` is
 * required, `line` and `note` are each optional so older/partial rows still
 * render something useful instead of being dropped. */
export function normalizeCodeRefs(raw: unknown): CodeRef[] {
  if (!Array.isArray(raw)) return [];
  return raw.flatMap((r): CodeRef[] => {
    if (!r || typeof r !== "object") return [];
    const { file, line, note } = r as Record<string, unknown>;
    if (typeof file !== "string" || !file) return [];
    return [
      {
        file,
        line: typeof line === "number" ? line : null,
        note: typeof note === "string" && note ? note : undefined,
      },
    ];
  });
}

/** AI Debugger card (FR-9.2): root cause, explanation and ranked fixes for a
 * failed run. The diagnosis is written asynchronously after the failure, so
 * a 404 means "still analysing" and we keep polling.
 *
 * `onApplied` fires with the new run's id once a fix with a `config_patch`
 * is applied (FR-9.1 "applyable plan") — mirrors the Reproduce button's
 * `onReproduced`, since both re-launch a new run the caller should switch to. */
export function DiagnosisCard({
  runId,
  onApplied,
}: {
  runId: string;
  onApplied?: (runId: string) => void;
}) {
  const queryClient = useQueryClient();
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

  const applyFix = useMutation({
    mutationFn: async (fixIndex: number) => {
      const { data, error } = await api.POST("/api/v1/runs/{run_id}/apply-fix", {
        params: { path: { run_id: runId } },
        body: { fix_index: fixIndex },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (run) => {
      onApplied?.(run.id);
      void queryClient.invalidateQueries({ queryKey: ["runs"] });
    },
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
  const codeRefs = normalizeCodeRefs(diagnosis.data.code_refs);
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
                  {fix.configPatch && (
                    <Button
                      variant="ghost"
                      className="mt-1.5 px-2 py-0.5 text-xs"
                      disabled={applyFix.isPending}
                      onClick={() => applyFix.mutate(i)}
                    >
                      {applyFix.isPending && applyFix.variables === i
                        ? "Applying…"
                        : `Apply fix (${formatConfigPatch(fix.configPatch)}) & re-run`}
                    </Button>
                  )}
                </div>
              </li>
            ))}
          </ol>
          <ErrorText>{applyFix.error ? errorMessage(applyFix.error) : null}</ErrorText>
        </div>
      )}
      {codeRefs.length > 0 && (
        <div className="mt-4">
          <h4 className="mb-2 text-xs font-medium uppercase tracking-wide text-fg-muted">
            Where to look
          </h4>
          <ul className="flex flex-col gap-1.5">
            {codeRefs.map((ref, i) => (
              <li key={i} className="flex flex-wrap items-baseline gap-x-2 text-xs">
                <span className="font-mono text-accent">
                  {ref.file}
                  {ref.line !== null && `:${ref.line}`}
                </span>
                {ref.note && <span className="text-fg-secondary">{ref.note}</span>}
              </li>
            ))}
          </ul>
        </div>
      )}
    </Card>
  );
}
