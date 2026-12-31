"use client";

import { useQuery } from "@tanstack/react-query";

import { Card } from "@/components/ui";
import { api } from "@/lib/api/client";
import { formatEnvironment, formatPackages, shortCodeHash } from "@/lib/provenance";

/** Run provenance (FR-8.1, R2.4): what data it trained on, what seed, the
 * python/torch/device environment the trainer recorded at run start, and the
 * hash of the exact code snapshot the run was pinned to. Older runs (before
 * each was captured) simply omit that line. */
export function RunProvenance({
  seed,
  datasetVersionId,
  environment,
  codeHash,
}: {
  seed: number;
  datasetVersionId: string | null;
  environment: Record<string, unknown> | null | undefined;
  codeHash?: string | null;
}) {
  const version = useQuery({
    queryKey: ["dataset-version", datasetVersionId],
    enabled: !!datasetVersionId,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/dataset-versions/{version_id}", {
        params: { path: { version_id: datasetVersionId! } },
      });
      if (error) throw error;
      return data;
    },
  });

  const dataset = useQuery({
    queryKey: ["dataset", version.data?.dataset_id],
    enabled: !!version.data?.dataset_id,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/datasets/{dataset_id}", {
        params: { path: { dataset_id: version.data!.dataset_id } },
      });
      if (error) throw error;
      return data;
    },
  });

  const envLines = formatEnvironment(environment);
  const packages = formatPackages(environment);
  const shortHash = shortCodeHash(codeHash);
  if (!datasetVersionId && envLines.length === 0 && !shortHash) return null;

  return (
    <Card className="flex flex-wrap gap-x-6 gap-y-1 p-3 text-xs text-fg-secondary">
      <span>
        seed <span className="font-mono text-fg">{seed}</span>
      </span>
      {datasetVersionId && (
        <span>
          data{" "}
          <span className="font-mono text-fg">
            {dataset.data ? `${dataset.data.name} v${version.data?.version ?? "?"}` : "…"}
          </span>
        </span>
      )}
      {envLines.map((line) => (
        <span key={line} className="font-mono text-fg">
          {line}
        </span>
      ))}
      {shortHash && (
        <span title={codeHash ?? undefined}>
          code <span className="font-mono text-fg">{shortHash}</span>
        </span>
      )}
      {packages.length > 0 && (
        <details className="w-full">
          <summary className="cursor-pointer">Installed packages ({packages.length})</summary>
          <ul className="mt-1 grid max-h-48 grid-cols-1 gap-x-4 overflow-y-auto font-mono text-fg sm:grid-cols-3">
            {packages.map((line) => (
              <li key={line} className="[overflow-wrap:anywhere]">
                {line}
              </li>
            ))}
          </ul>
        </details>
      )}
    </Card>
  );
}
