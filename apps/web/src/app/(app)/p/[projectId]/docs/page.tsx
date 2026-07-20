"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useParams } from "next/navigation";
import { useState } from "react";
import ReactMarkdown from "react-markdown";

import { Badge, Button, Card, ErrorText } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";

const KINDS = [
  { kind: "readme", label: "README" },
  { kind: "model_card", label: "Model card" },
  { kind: "experiment_report", label: "Experiment report" },
  { kind: "deploy_guide", label: "Deploy guide" },
] as const;

export default function DocsPage() {
  const { projectId } = useParams<{ projectId: string }>();
  const queryClient = useQueryClient();
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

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
    mutationFn: async (kind: (typeof KINDS)[number]["kind"]) => {
      const { data, error } = await api.POST(
        "/api/v1/projects/{project_id}/documents/generate",
        { params: { path: { project_id: projectId } }, body: { kind } },
      );
      if (error) throw error;
      return data;
    },
    onSuccess: (data) => {
      setError(null);
      setSelected(data.id);
      void queryClient.invalidateQueries({ queryKey: ["documents", projectId] });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  const selectedDoc = useQuery({
    queryKey: ["document", selected],
    enabled: !!selected,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/documents/{document_id}", {
        params: { path: { document_id: selected! } },
      });
      if (error) throw error;
      return data;
    },
  });

  return (
    <div className="mx-auto flex max-w-5xl gap-6">
      <aside className="w-56 shrink-0">
        <h1 className="mb-3 text-sm font-semibold text-fg">Documentation</h1>
        <div className="mb-4 flex flex-col gap-1.5">
          {KINDS.map((k) => (
            <Button
              key={k.kind}
              variant="ghost"
              className="justify-start"
              onClick={() => generate.mutate(k.kind)}
              disabled={generate.isPending}
            >
              ✦ {k.label}
            </Button>
          ))}
        </div>
        <ErrorText>{error}</ErrorText>
        <ul className="flex flex-col gap-1">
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
                <Badge>v{d.version}</Badge>
              </button>
            </li>
          ))}
        </ul>
      </aside>
      <main className="min-w-0 flex-1">
        {selectedDoc.data ? (
          <Card className="p-6">
            <div className="markdown-body max-w-none">
              <ReactMarkdown>{selectedDoc.data.content_md}</ReactMarkdown>
            </div>
          </Card>
        ) : (
          <Card className="p-10 text-center text-sm text-fg-secondary">
            Generate a document — the AI writes it from your project&apos;s real
            datasets, models, and runs.
          </Card>
        )}
      </main>
    </div>
  );
}
