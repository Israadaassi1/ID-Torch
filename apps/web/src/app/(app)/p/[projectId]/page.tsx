"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { motion } from "motion/react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";

import { Badge, Card } from "@/components/ui";
import { api } from "@/lib/api/client";
import { studioSocket } from "@/lib/ws";

const EVENT_LABELS: Record<string, string> = {
  "project.created": "created the project",
  "project.updated": "updated the project",
  "member.added": "joined the project",
  "job.status_changed": "job status changed",
};

export default function ProjectPage() {
  const { projectId } = useParams<{ projectId: string }>();
  const queryClient = useQueryClient();
  const [live, setLive] = useState(false);

  const project = useQuery({
    queryKey: ["project", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
  });

  const members = useQuery({
    queryKey: ["members", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/members", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
  });

  const activity = useQuery({
    queryKey: ["activity", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/activity", {
        params: { path: { project_id: projectId }, query: { limit: 30 } },
      });
      if (error) throw error;
      return data;
    },
  });

  // Realtime: any domain event on this project refreshes the affected queries.
  useEffect(() => {
    const unsubscribe = studioSocket.subscribe(`project:${projectId}`, (envelope) => {
      setLive(true);
      void queryClient.invalidateQueries({ queryKey: ["activity", projectId] });
      if (envelope.event.startsWith("member.")) {
        void queryClient.invalidateQueries({ queryKey: ["members", projectId] });
      }
      if (envelope.event.startsWith("project.")) {
        void queryClient.invalidateQueries({ queryKey: ["project", projectId] });
      }
    });
    return unsubscribe;
  }, [projectId, queryClient]);

  if (project.isLoading) {
    return <p className="text-sm text-fg-muted">Loading…</p>;
  }
  if (!project.data) {
    return <p className="text-sm text-danger">Project not found.</p>;
  }

  return (
    <div className="mx-auto max-w-4xl">
      <div className="mb-6 flex items-center gap-3">
        <h1 className="text-xl font-semibold text-fg">{project.data.name}</h1>
        <Badge tone="primary">{project.data.role}</Badge>
        <Link
          href={`/p/${projectId}/data`}
          className="text-sm text-accent hover:underline"
        >
          Dataset Studio →
        </Link>
        {live && (
          <span
            className="ml-auto flex items-center gap-1.5 text-xs text-fg-muted"
            title="Receiving realtime events"
          >
            <span className="size-1.5 animate-pulse rounded-full bg-success" />
            live
          </span>
        )}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <Card className="p-5 lg:col-span-2">
          <h2 className="mb-4 text-sm font-medium text-fg-secondary">Activity</h2>
          <ul className="flex flex-col gap-1">
            {activity.data?.items.length === 0 && (
              <li className="text-sm text-fg-muted">No activity yet.</li>
            )}
            {activity.data?.items.map((item) => (
              <motion.li
                key={item.id}
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="flex items-baseline justify-between gap-4 rounded-lg px-3 py-2 hover:bg-white/4"
              >
                <span className="text-sm text-fg">
                  <span className="font-mono text-xs text-accent">
                    {item.event}
                  </span>{" "}
                  <span className="text-fg-secondary">
                    {EVENT_LABELS[item.event] ?? ""}
                    {item.event === "job.status_changed" &&
                      ` → ${String(item.payload.status ?? "")}`}
                  </span>
                </span>
                <time className="shrink-0 text-xs text-fg-muted">
                  {new Date(item.created_at).toLocaleTimeString()}
                </time>
              </motion.li>
            ))}
          </ul>
        </Card>

        <Card className="p-5">
          <h2 className="mb-4 text-sm font-medium text-fg-secondary">Members</h2>
          <ul className="flex flex-col gap-3">
            {members.data?.map((member) => (
              <li key={member.user_id} className="flex items-center justify-between">
                <div>
                  <p className="text-sm text-fg">{member.name}</p>
                  <p className="text-xs text-fg-muted">{member.email}</p>
                </div>
                <Badge tone={member.role === "owner" ? "primary" : "default"}>
                  {member.role}
                </Badge>
              </li>
            ))}
          </ul>
        </Card>
      </div>
    </div>
  );
}
