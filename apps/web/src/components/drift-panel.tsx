"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";

import { Badge, Button, ErrorText, type Tone } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import {
  MIN_RECENT_PREDICTIONS,
  PSI_CRITICAL,
  PSI_WARNING,
  featureDrift,
  psiBarPercent,
  psiLevel,
  windowCounts,
} from "@/lib/drift";

const SEVERITY_TONE: Record<string, Tone> = { ok: "success", warning: "warning", critical: "danger" };
const LEVEL_BAR = { ok: "bg-success/70", warning: "bg-warning/70", critical: "bg-danger/70" };

// The drift job is asynchronous; give it this long before saying "no report".
const CHECK_TIMEOUT_MS = 30_000;

/** Input-drift history for one endpoint (FR-14.3): run a check on demand and
 * read the per-feature PSI plus the AI's plain-language recommendation. */
export function DriftPanel({
  deploymentId,
  samplingRate,
}: {
  deploymentId: string;
  samplingRate: number;
}) {
  // `baselineId` is the newest report when the check started; the check is
  // done once a different report tops the list. Comparing ids (not clocks)
  // keeps this immune to client/server time skew.
  const [pending, setPending] = useState<{ baselineId: string | null } | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const reports = useQuery({
    queryKey: ["drift-reports", deploymentId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/deployments/{deployment_id}/drift-reports", {
        params: { path: { deployment_id: deploymentId } },
      });
      if (error) throw error;
      return data;
    },
    refetchInterval: (q) =>
      pending && (q.state.data?.[0]?.id ?? null) === pending.baselineId ? 2000 : false,
  });

  const [latest, ...older] = reports.data ?? [];
  const checking = pending !== null && (latest?.id ?? null) === pending.baselineId;

  useEffect(() => {
    if (!checking) return;
    const timer = setTimeout(() => {
      setPending(null);
      setNotice(
        `No new report. The check needs at least ${MIN_RECENT_PREDICTIONS} recent predictions with logged inputs.`,
      );
    }, CHECK_TIMEOUT_MS);
    return () => clearTimeout(timer);
  }, [checking]);

  const check = useMutation({
    mutationFn: async () => {
      const { error } = await api.POST("/api/v1/deployments/{deployment_id}/drift-check", {
        params: { path: { deployment_id: deploymentId } },
      });
      if (error) throw error;
    },
    onSuccess: () => {
      setError(null);
      setNotice(null);
      setPending({ baselineId: latest?.id ?? null });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  return (
    <div className="mt-3 flex flex-col gap-3 border-t border-white/8 pt-3">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-fg-secondary">Input drift</span>
        <Button
          variant="ghost"
          className="px-3 py-1 text-xs"
          disabled={check.isPending || checking}
          onClick={() => check.mutate()}
        >
          {checking ? "Checking…" : "Run check"}
        </Button>
      </div>
      <ErrorText>{error}</ErrorText>
      {samplingRate <= 0 && (
        <p className="text-xs text-warning">
          Sampling is off: successful requests are not logged, so the drift, missing-value and
          range checks cannot run.
        </p>
      )}
      {notice && <p className="text-xs text-fg-muted">{notice}</p>}
      {!latest && !checking && !notice && (
        <p className="text-xs text-fg-muted">
          No drift reports yet. Send some traffic, then run a check.
        </p>
      )}
      {latest && <ReportView report={latest} expanded />}
      {older.length > 0 && (
        <details className="text-xs text-fg-muted">
          <summary className="cursor-pointer select-none">
            {older.length} earlier report{older.length === 1 ? "" : "s"}
          </summary>
          <div className="mt-2 flex flex-col gap-2">
            {older.map((r) => (
              <ReportView key={r.id} report={r} />
            ))}
          </div>
        </details>
      )}
    </div>
  );
}

type Report = {
  id: string;
  window: Record<string, unknown>;
  input_drift: Record<string, unknown>;
  severity: string;
  narrative_md: string | null;
  created_at: string;
};

function ReportView({ report, expanded = false }: { report: Report; expanded?: boolean }) {
  const { max, features } = featureDrift(report.input_drift);
  const { recent, baseline } = windowCounts(report.window);
  return (
    <div className="flex flex-col gap-2 rounded-lg bg-elevated p-3">
      <div className="flex flex-wrap items-center gap-2">
        <Badge tone={SEVERITY_TONE[report.severity] ?? "default"}>{report.severity}</Badge>
        <span className="text-xs text-fg-secondary">
          max PSI <strong className="font-mono text-fg">{max.toFixed(3)}</strong>
        </span>
        {recent != null && baseline != null && (
          <span className="text-[11px] text-fg-muted">
            {recent} recent vs {baseline} baseline samples
          </span>
        )}
        <time className="ml-auto text-[11px] text-fg-muted">
          {new Date(report.created_at).toLocaleString()}
        </time>
      </div>
      {expanded && features.length > 0 && (
        <div className="flex flex-col gap-1">
          {features.map((f) => (
            <div key={f.name} className="flex items-center gap-2">
              <span className="w-20 shrink-0 truncate font-mono text-[11px] text-fg-secondary">
                {f.name}
              </span>
              <div className="relative h-2.5 flex-1 rounded bg-white/5">
                <div
                  className={`h-full rounded ${LEVEL_BAR[psiLevel(f.psi)]}`}
                  style={{ width: `${psiBarPercent(f.psi)}%` }}
                />
                {[PSI_WARNING, PSI_CRITICAL].map((t) => (
                  <div
                    key={t}
                    title={`PSI ${t}`}
                    className="absolute inset-y-0 w-px bg-white/30"
                    style={{ left: `${psiBarPercent(t)}%` }}
                  />
                ))}
              </div>
              <span className="w-12 shrink-0 text-right font-mono text-[11px] text-fg-muted">
                {f.psi.toFixed(3)}
              </span>
              {f.ksSignificant && (
                <span
                  title="Also flagged by an independent two-sample KS test (p < 0.05)"
                  className="shrink-0 rounded bg-warning/20 px-1 text-[10px] font-medium text-warning"
                >
                  KS
                </span>
              )}
            </div>
          ))}
          <p className="text-[10px] text-fg-muted">
            Markers: {PSI_WARNING} warning · {PSI_CRITICAL} critical · KS = also significant by a
            Kolmogorov-Smirnov test
          </p>
        </div>
      )}
      {expanded && report.narrative_md && (
        <div className="markdown-body max-w-none border-t border-white/8 pt-2 text-sm">
          <ReactMarkdown>{report.narrative_md}</ReactMarkdown>
        </div>
      )}
    </div>
  );
}
