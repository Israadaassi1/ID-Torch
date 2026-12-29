"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { LiveRegion } from "@/components/live-region";
import { ErrorText } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";

/** Blue/green cutover for an existing endpoint (FR-13.4): pick another version
 * of the same registered model; the old build keeps serving until the new one
 * is healthy, and Rollback flips back. */
export function RedeployMenu({
  deploymentId,
  currentVersionId,
}: {
  deploymentId: string;
  currentVersionId: string;
}) {
  const queryClient = useQueryClient();
  const [error, setError] = useState<string | null>(null);
  const [announce, setAnnounce] = useState("");

  const current = useQuery({
    queryKey: ["registry-version", currentVersionId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/registry-versions/{version_id}", {
        params: { path: { version_id: currentVersionId } },
      });
      if (error) throw error;
      return data;
    },
  });
  const modelId = current.data?.registry_model_id ?? null;

  const versions = useQuery({
    queryKey: ["registry-versions", modelId],
    enabled: !!modelId,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/registry/{model_id}/versions", {
        params: { path: { model_id: modelId! } },
      });
      if (error) throw error;
      return data;
    },
  });

  const redeploy = useMutation({
    mutationFn: async (versionId: string) => {
      const { data, error } = await api.POST("/api/v1/deployments/{deployment_id}/redeploy", {
        params: { path: { deployment_id: deploymentId } },
        body: { registry_version_id: versionId },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (deployment, versionId) => {
      setError(null);
      const version = versions.data?.find((v) => v.id === versionId)?.version;
      // Only a serving endpoint stays up meanwhile; a stopped one reads "building".
      const meanwhile =
        deployment?.status === "deploying" ? " Serving continues until it is healthy." : "";
      setAnnounce(version ? `Redeploying v${version}.${meanwhile}` : "Redeploying.");
      void queryClient.invalidateQueries({ queryKey: ["deployments"] });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  const others = versions.data?.filter((v) => v.id !== currentVersionId) ?? [];
  if (others.length === 0) return null;

  return (
    <>
      <select
        className="rounded border border-white/10 bg-elevated px-1.5 py-0.5 text-xs text-fg-secondary disabled:opacity-40"
        defaultValue=""
        disabled={redeploy.isPending}
        aria-label="Redeploy another version"
        onChange={(e) => {
          if (e.target.value) redeploy.mutate(e.target.value);
          e.target.value = "";
        }}
      >
        <option value="" disabled>
          {redeploy.isPending ? "Deploying…" : "Redeploy…"}
        </option>
        {others.map((v) => (
          <option key={v.id} value={v.id}>
            v{v.version} ({v.stage})
          </option>
        ))}
      </select>
      <ErrorText>{error}</ErrorText>
      <LiveRegion message={announce} />
    </>
  );
}
