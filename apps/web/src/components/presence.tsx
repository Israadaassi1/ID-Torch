"use client";

import { useQuery } from "@tanstack/react-query";
import { useEffect } from "react";

import { api } from "@/lib/api/client";
import { studioSocket } from "@/lib/ws";

type Present = { id: string; name: string; section?: string | null };

function presenceLabel(p: Present): string {
  return p.section ? `${p.name} — ${p.section}` : p.name;
}

const DOT_COLORS = [
  "bg-primary",
  "bg-success",
  "bg-warning",
  "bg-accent",
  "bg-danger",
];

function initials(name: string): string {
  const parts = name.trim().split(/\s+/);
  return ((parts[0]?.[0] ?? "") + (parts[1]?.[0] ?? "")).toUpperCase() || "?";
}

/** Live roster of teammates active in the project (FR-16.6). */
export function PresenceDots({ projectId }: { projectId: string }) {
  // Subscribing keeps our own socket alive → the server marks us present.
  useEffect(() => studioSocket.subscribe(`project:${projectId}`, () => {}), [projectId]);

  const presence = useQuery({
    queryKey: ["presence", projectId],
    refetchInterval: 10_000,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/presence", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data as Present[];
    },
  });

  const people = presence.data ?? [];
  if (people.length === 0) return null;

  const shown = people.slice(0, 5);
  const overflow = people.length - shown.length;

  return (
    <div
      className="flex items-center -space-x-2"
      title={people.map(presenceLabel).join(", ")}
    >
      {shown.map((p, i) => (
        <span
          key={p.id}
          className={`flex size-6 items-center justify-center rounded-full border border-surface text-[10px] font-semibold text-white ${
            DOT_COLORS[i % DOT_COLORS.length]
          }`}
          title={presenceLabel(p)}
        >
          {initials(p.name)}
        </span>
      ))}
      {overflow > 0 && (
        <span className="flex size-6 items-center justify-center rounded-full border border-surface bg-white/10 text-[10px] font-semibold text-fg-secondary">
          +{overflow}
        </span>
      )}
    </div>
  );
}
