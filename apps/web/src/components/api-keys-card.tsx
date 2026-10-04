"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { Button, Card, ErrorText, Input } from "@/components/ui";
import { LiveRegion } from "@/components/live-region";
import { api, errorMessage } from "@/lib/api/client";
import { relativeTime } from "@/lib/activity";

/** Self-service, per-user, per-project API keys (FR-1.5) — every project
 * member can mint their own; a key only ever does what its owner already
 * can, so this needs no role gate of its own. */
export function ApiKeysCard({ projectId }: { projectId: string }) {
  const queryClient = useQueryClient();
  const [name, setName] = useState("");
  const [mintedKey, setMintedKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [announce, setAnnounce] = useState("");

  const keys = useQuery({
    queryKey: ["api-keys", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/api-keys", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
  });

  const create = useMutation({
    mutationFn: async () => {
      const { data, error } = await api.POST("/api/v1/projects/{project_id}/api-keys", {
        params: { path: { project_id: projectId } },
        body: { name: name.trim() || "API key" },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (data) => {
      setError(null);
      setName("");
      setMintedKey(data.key ?? null);
      setAnnounce(`Created API key ${data.name}. Copy it now — it won't be shown again.`);
      void queryClient.invalidateQueries({ queryKey: ["api-keys", projectId] });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  const revoke = useMutation({
    mutationFn: async (keyId: string) => {
      const { error } = await api.POST(
        "/api/v1/projects/{project_id}/api-keys/{key_id}/revoke",
        { params: { path: { project_id: projectId, key_id: keyId } } },
      );
      if (error) throw error;
    },
    onSuccess: (_data, keyId) => {
      setError(null);
      const name = keys.data?.find((k) => k.id === keyId)?.name;
      setAnnounce(`Revoked API key${name ? ` "${name}"` : ""}.`);
      void queryClient.invalidateQueries({ queryKey: ["api-keys", projectId] });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  return (
    <Card className="p-5">
      <LiveRegion message={announce} />
      <h2 className="mb-1 text-sm font-medium text-fg-secondary">API keys</h2>
      <p className="mb-3 text-xs text-fg-muted">
        Personal, scoped to this project — for scripts and CI, not for other people.
      </p>
      <form
        className="flex gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          if (!create.isPending) create.mutate();
        }}
      >
        <Input
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder='Name (e.g. "laptop", "ci")'
          maxLength={120}
        />
        <Button type="submit" disabled={create.isPending}>
          {create.isPending ? "Creating…" : "New key"}
        </Button>
      </form>

      {mintedKey && (
        <p className="mt-2 break-all rounded bg-elevated px-2 py-1 font-mono text-[11px] text-warning">
          {mintedKey}
          <span className="block text-fg-muted">Copy now — shown once.</span>
        </p>
      )}

      <ErrorText>{error}</ErrorText>

      {keys.data && keys.data.length > 0 && (
        <div className="mt-3 flex flex-col gap-1">
          {keys.data.map((k) => (
            <div
              key={k.id}
              className="flex items-center justify-between rounded bg-elevated px-2 py-1 text-[11px]"
            >
              <span className="text-fg-secondary">
                {k.name}
                {k.revoked_at ? (
                  <span className="ml-2 text-fg-muted">revoked</span>
                ) : (
                  <span className="ml-2 text-fg-muted">
                    {k.last_used_at
                      ? `used ${relativeTime(k.last_used_at)}`
                      : "never used"}
                  </span>
                )}
              </span>
              {!k.revoked_at && (
                <button
                  className="text-danger hover:underline disabled:opacity-40"
                  disabled={revoke.isPending}
                  onClick={() => revoke.mutate(k.id)}
                >
                  Revoke
                </button>
              )}
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}
