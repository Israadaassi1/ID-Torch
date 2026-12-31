"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useParams } from "next/navigation";
import { useState } from "react";

import { DocViewer } from "@/components/doc-viewer";
import { LiveRegion } from "@/components/live-region";
import { Badge, Button, Card, ErrorText } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";

const KINDS = [
  { kind: "readme", label: "README" },
  { kind: "model_card", label: "Model card" },
  { kind: "experiment_report", label: "Experiment report" },
  { kind: "deploy_guide", label: "Deploy guide" },
  { kind: "api_reference", label: "API reference" },
  { kind: "architecture_diagram", label: "Architecture diagram" },
] as const;

const LABEL_BY_KIND = Object.fromEntries(KINDS.map((k) => [k.kind, k.label])) as Record<
  (typeof KINDS)[number]["kind"],
  string
>;

export default function DocsPage() {
  const { projectId } = useParams<{ projectId: string }>();
  const queryClient = useQueryClient();
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [announce, setAnnounce] = useState("");

  const fetchDocument = async (id: string) => {
    const { data, error } = await api.GET("/api/v1/documents/{document_id}", {
      params: { path: { document_id: id } },
    });
    if (error) throw error;
    return data;
  };

  const documents = useQuery({
    queryKey: ["documents", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/documents", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
  });

  const generate = useMutation({
    // `target_id` keeps a regeneration on the same document, not a new one.
    mutationFn: async (body: { kind: (typeof KINDS)[number]["kind"]; target_id?: string | null }) => {
      const { data, error } = await api.POST(
        "/api/v1/projects/{project_id}/documents/generate",
        { params: { path: { project_id: projectId } }, body },
      );
      if (error) throw error;
      return data;
    },
    onSuccess: (doc) => {
      setError(null);
      setSelected(doc.id);
      const kindLabel = LABEL_BY_KIND[doc.kind as (typeof KINDS)[number]["kind"]] ?? doc.kind;
      setAnnounce(`Generated ${kindLabel}.`);
      void queryClient.invalidateQueries({ queryKey: ["documents", projectId] });
      void queryClient.invalidateQueries({
        queryKey: ["document-history", projectId, doc.kind, doc.target_id ?? null],
      });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  const selectedDoc = useQuery({
    queryKey: ["document", selected],
    enabled: !!selected,
    queryFn: () => fetchDocument(selected!),
  });

  // Persisted version history (R6.6): every version a kind+target ever had,
  // newest first — replaces the old session-only "diff vs what this just
  // replaced" with a real, reload-surviving history you can browse.
  const history = useQuery({
    queryKey: [
      "document-history",
      projectId,
      selectedDoc.data?.kind,
      selectedDoc.data?.target_id ?? null,
    ],
    enabled: !!selectedDoc.data,
    queryFn: async () => {
      const { data, error } = await api.GET(
        "/api/v1/projects/{project_id}/documents/{kind}/history",
        {
          params: {
            path: { project_id: projectId, kind: selectedDoc.data!.kind },
            query: { target_id: selectedDoc.data!.target_id ?? undefined },
          },
        },
      );
      if (error) throw error;
      return data;
    },
  });

  const olderVersionId = (() => {
    const versions = history.data;
    if (!versions || !selected) return null;
    const index = versions.findIndex((v) => v.id === selected);
    return index === -1 ? null : (versions[index + 1]?.id ?? null);
  })();

  // Only the latest version of a document is listed, so only it can be flagged.
  const freshness = documents.data?.find((d) => d.id === selected)?.out_of_date;
  const stale = freshness === true;

  const previousDoc = useQuery({
    queryKey: ["document", olderVersionId],
    enabled: !!olderVersionId,
    queryFn: () => fetchDocument(olderVersionId!),
  });

  return (
    <div className="@container">
      <div className="mx-auto flex max-w-5xl flex-col gap-6 lg:@2xl:flex-row">
        <LiveRegion message={announce} />
        <aside className="lg:@2xl:w-56 lg:@2xl:shrink-0">
          <h1 className="mb-3 text-sm font-semibold text-fg">Documentation</h1>
          <div className="mb-4 flex gap-1.5 flex-row flex-wrap lg:@2xl:flex-col lg:@2xl:flex-nowrap">
            {KINDS.map((k) => (
              <Button
                key={k.kind}
                variant="ghost"
                className="justify-start"
                onClick={() => generate.mutate({ kind: k.kind })}
                disabled={generate.isPending}
              >
                ✦ {k.label}
              </Button>
            ))}
          </div>
          <ErrorText>{error}</ErrorText>
          <ul className="flex flex-col gap-1 max-h-48 overflow-y-auto lg:@2xl:max-h-none lg:@2xl:overflow-visible">
            {documents.data?.map((d) => (
              <li key={d.id}>
                <button
                  onClick={() => setSelected(d.id)}
                  className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-sm transition-colors ${
                    d.id === selected
                      ? "bg-primary/15 text-primary"
                      : "text-fg-secondary hover:bg-white/5 hover:text-fg"
                  }`}
                >
                  <span className="truncate">{d.title}</span>
                  <span className="flex shrink-0 items-center gap-1">
                    {d.out_of_date && <Badge tone="warning">Out of date</Badge>}
                    {d.out_of_date === null && <Badge>Not tracked</Badge>}
                    <Badge>v{d.version}</Badge>
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </aside>
        {/* A `div`, not `main`: the app shell (`layout.tsx`) already owns the
            page's one `<main>` landmark. */}
        <div className="min-w-0 lg:@2xl:flex-1 overflow-x-auto break-words">
          {selectedDoc.data ? (
            <div className="flex flex-col gap-3">
              {history.data && history.data.length > 1 && (
                <div className="flex flex-wrap items-center gap-1.5 text-xs text-fg-muted">
                  <span>History:</span>
                  {history.data.map((v) => (
                    <button
                      key={v.id}
                      onClick={() => setSelected(v.id)}
                      className={`rounded-full border px-2 py-0.5 font-mono transition-colors ${
                        v.id === selected
                          ? "border-primary/50 bg-primary/10 text-primary"
                          : "border-white/10 text-fg-secondary hover:bg-white/5"
                      }`}
                    >
                      v{v.version}
                    </button>
                  ))}
                </div>
              )}
              {stale && (
                <div className="flex flex-wrap items-center gap-2 rounded-lg border border-warning/30 p-3 text-xs text-warning">
                  <span className="mr-auto">
                    What this document describes has changed since it was generated. Pinned
                    sections are kept.
                  </span>
                  <Button
                    variant="ghost"
                    className="px-3 py-1 text-xs"
                    disabled={generate.isPending}
                    onClick={() =>
                      generate.mutate({
                        kind: selectedDoc.data.kind,
                        target_id: selectedDoc.data.target_id,
                      })
                    }
                  >
                    Regenerate
                  </Button>
                </div>
              )}
              {freshness === null && (
                <p className="text-xs text-fg-muted">
                  Whether this is still current is not tracked for this version. Regenerate it to
                  start tracking.
                </p>
              )}
              <DocViewer
                key={selectedDoc.data.id}
                doc={selectedDoc.data}
                previous={
                  previousDoc.data
                    ? { version: previousDoc.data.version, content_md: previousDoc.data.content_md }
                    : null
                }
              />
            </div>
          ) : (
            <Card className="p-10 text-center text-sm text-fg-secondary">
              Generate a document — the AI writes it from your project&apos;s real
              datasets, models, and runs.
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
