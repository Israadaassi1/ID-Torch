"use client";

import { useQueries } from "@tanstack/react-query";

import { LineChart, SERIES_COLORS } from "@/components/line-chart";
import { Card } from "@/components/ui";
import { api } from "@/lib/api/client";
import {
  chartKeys,
  deltaVerdict,
  formatDelta,
  metricRows,
  overlaySeries,
  type MetricSeries,
  type MetricsByRun,
} from "@/lib/compare";

export type ConfigDiffRow = { key: string; values: Record<string, unknown> };
export type MetricDeltaRow = { key: string; finals: Record<string, number> };

/** The numbers behind a run comparison (FR-8.2): overlaid learning curves, the
 * config keys that differ, and final metrics with the best run marked and
 * deltas against the first run. Column and line colors follow run order. */
export function CompareResults({
  runIds,
  runNames,
  configDiff,
  metricDeltas,
}: {
  runIds: string[];
  runNames: Record<string, string>;
  configDiff: ConfigDiffRow[];
  metricDeltas: MetricDeltaRow[];
}) {
  const metrics = useQueries({
    queries: runIds.map((id) => ({
      queryKey: ["run-metrics", id],
      queryFn: async () => {
        const { data, error } = await api.GET("/api/v1/runs/{run_id}/metrics", {
          params: { path: { run_id: id } },
        });
        if (error) throw error;
        return data as MetricSeries[];
      },
    })),
  });

  const byRun: MetricsByRun = {};
  runIds.forEach((id, i) => {
    byRun[id] = metrics[i]?.data ?? [];
  });
  const loading = metrics.some((m) => m.isLoading);
  const keys = chartKeys(byRun);
  const rows = metricRows(metricDeltas, runIds);
  const nameOf = (id: string) => runNames[id] ?? id.slice(0, 8);

  const header = (
    <thead>
      <tr className="text-fg-muted">
        <th className="pb-2 pr-3 font-medium" scope="col">
          <span className="sr-only">Setting</span>
        </th>
        {runIds.map((id, i) => (
          <th key={id} className="pb-2 pr-3 font-medium" scope="col">
            <span className="flex items-center gap-1.5">
              <span
                aria-hidden
                className="inline-block size-2 shrink-0 rounded-full"
                style={{ background: SERIES_COLORS[i % SERIES_COLORS.length] }}
              />
              <span className="truncate">{nameOf(id)}</span>
            </span>
          </th>
        ))}
      </tr>
    </thead>
  );

  return (
    <>
      {(keys.length > 0 || loading) && (
        <>
          <h3 className="mb-2 text-sm font-medium text-fg-secondary">Learning curves</h3>
          {loading && keys.length === 0 && <p className="mb-4 text-xs text-fg-muted">Loading curves…</p>}
          <div className="mb-4 flex flex-col gap-3">
            {keys.map((key) => (
              <Card key={key} className="p-3">
                <h4 className="mb-1 font-mono text-xs text-fg-secondary">{key}</h4>
                <LineChart series={overlaySeries(byRun, runNames, runIds, key)} title={`${key} by run`} height={140} />
              </Card>
            ))}
          </div>
        </>
      )}

      <h3 className="mb-2 text-sm font-medium text-fg-secondary">Config diff</h3>
      {configDiff.length === 0 ? (
        <p className="mb-4 text-xs text-fg-muted">Configs are identical.</p>
      ) : (
        <Card className="mb-4 overflow-x-auto p-3">
          <table className="w-full text-left text-xs">
            {header}
            <tbody>
              {configDiff.map((d) => (
                <tr key={d.key} className="border-t border-white/5">
                  <th scope="row" className="py-1 pr-3 text-left font-mono font-normal text-fg">
                    {d.key}
                  </th>
                  {runIds.map((id) => (
                    <td key={id} className="py-1 pr-3 text-fg-secondary">
                      {String(d.values[id] ?? "—")}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}

      <h3 className="mb-2 text-sm font-medium text-fg-secondary">Final metrics</h3>
      <Card className="overflow-x-auto p-3">
        <table className="w-full text-left text-xs">
          {header}
          <tbody>
            {rows.map((row) => (
              <tr key={row.key} className="border-t border-white/5 align-top">
                <th scope="row" className="py-1.5 pr-3 text-left font-mono font-normal text-fg">
                  {row.key}
                </th>
                {row.finals.map((value, i) => {
                  const delta = row.deltas[i];
                  const verdict = delta === null ? null : deltaVerdict(row.key, delta);
                  return (
                    <td key={runIds[i]} className="py-1.5 pr-3 font-mono">
                      <span className={row.bestIndex === i ? "font-semibold text-success" : "text-accent"}>
                        {value !== null ? value.toFixed(4) : "—"}
                      </span>
                      {row.bestIndex === i && <span className="sr-only"> (best)</span>}
                      {delta !== null && (
                        <span
                          className={`block text-[10px] ${
                            verdict === "better"
                              ? "text-success"
                              : verdict === "worse"
                                ? "text-danger"
                                : "text-fg-muted"
                          }`}
                          title={`Change from ${nameOf(runIds[0])}`}
                        >
                          {formatDelta(delta)}
                        </span>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-2 text-[10px] text-fg-muted">
          Green marks the best run for each metric. Small numbers show the change from{" "}
          {nameOf(runIds[0])}.
        </p>
      </Card>
    </>
  );
}
