"use client";

import { useQuery } from "@tanstack/react-query";

import { Badge, Card } from "@/components/ui";
import { api } from "@/lib/api/client";

/** Learning-mode explainer for one layer type (FR-17.2): what it does, its
 * cost, alternatives and best practices. Curated for the supported layer set;
 * anything else is AI-generated and labelled as such. */
export function LayerExplainer({ layerType }: { layerType: string }) {
  const explainer = useQuery({
    queryKey: ["layer-explainer", layerType],
    staleTime: Infinity, // curated content is static
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/layer-explainers/{layer_type}", {
        params: { path: { layer_type: layerType } },
      });
      if (error) throw error;
      return data;
    },
  });

  if (explainer.isLoading) {
    return <p className="text-xs text-fg-muted">Loading explainer…</p>;
  }
  if (!explainer.data) {
    return <p className="text-xs text-danger">No explainer available for {layerType}.</p>;
  }

  const e = explainer.data;
  return (
    <Card className="flex flex-col gap-3 border-accent/25 p-4">
      <div className="flex items-center gap-2">
        <h4 className="text-sm font-medium text-accent">{e.layer_type}</h4>
        {e.source === "ai" && <Badge tone="warning">AI-generated</Badge>}
      </div>
      <p className="text-sm text-fg">{e.purpose}</p>
      <div>
        <p className="text-xs font-medium uppercase tracking-wide text-fg-muted">Operation</p>
        <p className="font-mono text-sm text-fg-secondary">{e.operation}</p>
        {e.operation_latex && (
          <p className="mt-1 font-mono text-[11px] text-fg-muted">{e.operation_latex}</p>
        )}
      </div>
      <div>
        <p className="text-xs font-medium uppercase tracking-wide text-fg-muted">Cost</p>
        <p className="text-sm text-fg-secondary">{e.computational_cost}</p>
      </div>
      {e.best_practices.length > 0 && (
        <div>
          <p className="text-xs font-medium uppercase tracking-wide text-fg-muted">
            Best practices
          </p>
          <ul className="list-disc pl-4 text-sm text-fg-secondary">
            {e.best_practices.map((b) => (
              <li key={b}>{b}</li>
            ))}
          </ul>
        </div>
      )}
      {e.alternatives.length > 0 && (
        <div>
          <p className="text-xs font-medium uppercase tracking-wide text-fg-muted">
            Alternatives
          </p>
          <div className="mt-1 flex flex-wrap gap-1.5">
            {e.alternatives.map((a) => (
              <Badge key={a}>{a}</Badge>
            ))}
          </div>
        </div>
      )}
      {e.docs_url.startsWith("https://") && (
        <a
          href={e.docs_url}
          target="_blank"
          rel="noreferrer"
          className="text-xs text-accent hover:underline"
        >
          PyTorch docs ↗
        </a>
      )}
    </Card>
  );
}
