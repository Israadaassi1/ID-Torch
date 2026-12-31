"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { motion } from "motion/react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";

import { ApiKeysCard } from "@/components/api-keys-card";
import { OverviewCards } from "@/components/overview-cards";
import { ProjectSettings } from "@/components/project-settings";
import { TeamCard } from "@/components/team-card";
import { Badge, Card } from "@/components/ui";
import { activityTone, actorLabel, describeEvent, relativeTime } from "@/lib/activity";
import { api } from "@/lib/api/client";
import { studioSocket } from "@/lib/ws";

const TONE_DOT = {
  default: "bg-white/25",
  success: "bg-success",
  warning: "bg-warning",
  danger: "bg-danger",
} as const;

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

  // Same key and shape as TeamCard's query, so the cache is shared.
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
  const memberName = (userId: string) => members.data?.find((m) => m.user_id === userId)?.name;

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
      // Once a second while a run trains, and nothing here changes with it.
      if (envelope.event === "run.progress") return;
      void queryClient.invalidateQueries({ queryKey: ["activity", projectId] });
      // The summary cards: what background jobs change.
      const { event } = envelope;
      const changed =
        event === "run.status" || event === "run.created"
          ? "runs"
          : event.startsWith("dataset.")
            ? "datasets"
            : event.startsWith("model.")
              ? "models"
              : event.startsWith("registry.")
                ? "registry"
                : event.startsWith("deployment.")
                  ? "deployments"
                  : null;
      if (changed) void queryClient.invalidateQueries({ queryKey: [changed, projectId] });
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

      <OverviewCards projectId={projectId} />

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
                <span className="flex min-w-0 items-baseline gap-2 text-sm">
                  <span
                    aria-hidden
                    className={`size-1.5 shrink-0 translate-y-[-1px] rounded-full ${
                      TONE_DOT[activityTone(item.event, item.payload)]
                    }`}
                  />
                  <span className="min-w-0 text-fg-secondary">
                    <span className="font-medium text-fg">{actorLabel(item, memberName)}</span>{" "}
                    {describeEvent(item.event, item.payload, { memberName, actorId: item.actor_id })}
                  </span>
                </span>
                <time
                  dateTime={item.created_at}
                  title={new Date(item.created_at).toLocaleString()}
                  className="shrink-0 text-xs text-fg-muted"
                >
                  {relativeTime(item.created_at)}
                </time>
              </motion.li>
            ))}
          </ul>
        </Card>

        <div className="flex flex-col gap-6">
          <TeamCard projectId={projectId} myRole={project.data.role} />
          <ApiKeysCard projectId={projectId} />
          <ProjectSettings project={project.data} role={project.data.role} />
        </div>
      </div>
    </div>
  );
}
