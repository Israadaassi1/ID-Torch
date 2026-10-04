"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { motion } from "motion/react";
import Link from "next/link";
import { useState } from "react";

import { Badge, Button, Card, ErrorText, Input } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { splitProjects } from "@/lib/projects";

export default function ProjectsPage() {
  const queryClient = useQueryClient();
  const [creating, setCreating] = useState(false);
  const [showArchived, setShowArchived] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const projects = useQuery({
    queryKey: ["projects"],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects");
      if (error) throw error;
      return data;
    },
  });

  const create = useMutation({
    mutationFn: async (name: string) => {
      const { data, error } = await api.POST("/api/v1/projects", {
        body: { name, description: null },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: () => {
      setCreating(false);
      setError(null);
      void queryClient.invalidateQueries({ queryKey: ["projects"] });
    },
    onError: (err) => setError(errorMessage(err)),
  });

  const { active, archived } = splitProjects(projects.data ?? []);
  const visible = showArchived ? [...active, ...archived] : active;
  const archivedCount = archived.length;

  return (
    <div className="mx-auto max-w-4xl">
      <div className="mb-6 flex items-center justify-between">
        <h1 className="text-xl font-semibold text-fg">Projects</h1>
        <Button onClick={() => setCreating((v) => !v)}>
          {creating ? "Cancel" : "New project"}
        </Button>
      </div>

      {creating && (
        <Card className="mb-6 p-4">
          <form
            className="flex gap-3"
            onSubmit={(e) => {
              e.preventDefault();
              const name = String(new FormData(e.currentTarget).get("name"));
              create.mutate(name);
            }}
          >
            <Input name="name" placeholder="Project name" required autoFocus />
            <Button type="submit" disabled={create.isPending}>
              Create
            </Button>
          </form>
          <ErrorText>{error}</ErrorText>
        </Card>
      )}

      {projects.isLoading && (
        <p className="text-sm text-fg-muted">Loading projects…</p>
      )}

      {projects.data?.length === 0 && !creating && (
        <Card className="p-10 text-center">
          <p className="mb-2 text-fg">No projects yet.</p>
          <p className="mb-6 text-sm text-fg-secondary">
            Create one — soon you&apos;ll be able to describe a model in plain
            English and watch it train.
          </p>
          <Button onClick={() => setCreating(true)}>Create your first project</Button>
        </Card>
      )}

      {archivedCount > 0 && (
        <button
          onClick={() => setShowArchived((v) => !v)}
          className="mb-4 text-sm text-accent hover:underline"
        >
          {showArchived ? "Hide archived" : `Show archived (${archivedCount})`}
        </button>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {visible.map((project, i) => (
          <motion.div
            key={project.id}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.04, type: "spring", stiffness: 260, damping: 24 }}
          >
            <Link href={`/p/${project.id}`}>
              <Card className="p-5 transition-colors hover:border-primary/40">
                <div className="mb-2 flex items-center justify-between">
                  <h2 className="font-medium text-fg">{project.name}</h2>
                  <Badge tone={project.role === "owner" ? "primary" : "default"}>
                    {project.role}
                  </Badge>
                </div>
                <p className="text-sm text-fg-secondary">
                  {project.description ?? "No description"}
                </p>
                {project.archived_at && (
                  <div className="mt-2">
                    <Badge tone="warning">archived</Badge>
                  </div>
                )}
              </Card>
            </Link>
          </motion.div>
        ))}
      </div>
    </div>
  );
}
