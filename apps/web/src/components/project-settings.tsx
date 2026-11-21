"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { Button, Card, ErrorText, Input } from "@/components/ui";
import { LiveRegion } from "@/components/live-region";
import { relativeTime } from "@/lib/activity";
import { api, errorMessage } from "@/lib/api/client";
import {
  canDeleteProject,
  canEditProject,
  confirmMatches,
  projectChanges,
} from "@/lib/projects";
import { describeSettingsChange } from "@/lib/settings-history";
import type { Role } from "@/lib/team";

type ProjectSettings = {
  auto_approve_agent: boolean;
  require_prod_approval: boolean;
  // Optional, matching what the API actually returns: an unset quota is absent
  // from the JSONB settings blob rather than present-and-null, so the generated
  // schema types these as `?: number | null`. They were declared required here,
  // which only typechecked while `schema.d.ts` was stale — regenerating it for
  // the code-edit endpoint surfaced the drift (2026-11-18).
  quota_ai_tokens_per_day?: number | null;
  quota_storage_bytes?: number | null;
  quota_training_minutes_per_day?: number | null;
};

type Project = {
  id: string;
  name: string;
  description: string | null;
  archived_at: string | null;
  settings: ProjectSettings;
};

type SettingsUpdate = {
  auto_approve_agent?: boolean;
  require_prod_approval?: boolean;
  quota_ai_tokens_per_day?: number | null;
  quota_storage_bytes?: number | null;
  quota_training_minutes_per_day?: number | null;
};

/** Rename, archive and delete a project (FR-1.4). Renders nothing for roles
 * that can't change the project. Archiving is reversible; deleting is a soft
 * delete on the server and needs the project name typed to confirm. */
export function ProjectSettings({ project, role }: { project: Project; role: Role }) {
  if (!canEditProject(role)) return null;
  // Keyed by the saved values so the draft resets after a save or a live event.
  return (
    <SettingsForm
      key={`${project.name}|${project.description ?? ""}`}
      project={project}
      canDelete={canDeleteProject(role)}
    />
  );
}

function SettingsForm({ project, canDelete }: { project: Project; canDelete: boolean }) {
  const router = useRouter();
  const queryClient = useQueryClient();
  const [name, setName] = useState(project.name);
  const [description, setDescription] = useState(project.description ?? "");
  const [confirming, setConfirming] = useState(false);
  const [typed, setTyped] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [announce, setAnnounce] = useState("");

  const changes = projectChanges(project, { name, description });
  const dirty = changes !== null && Object.keys(changes).length > 0;
  const archived = project.archived_at !== null;

  const refresh = () => {
    void queryClient.invalidateQueries({ queryKey: ["project", project.id] });
    void queryClient.invalidateQueries({ queryKey: ["projects"] });
  };

  const update = useMutation({
    mutationFn: async (body: { name?: string; description?: string; archived?: boolean }) => {
      const { error } = await api.PATCH("/api/v1/projects/{project_id}", {
        params: { path: { project_id: project.id } },
        body,
      });
      if (error) throw error;
    },
    onSuccess: (_data, body) => {
      setError(null);
      refresh();
      setAnnounce(
        body.archived !== undefined
          ? body.archived
            ? "Project archived."
            : "Project unarchived."
          : "Project settings saved.",
      );
    },
    onError: (e) => setError(errorMessage(e)),
  });

  const updateSettings = useMutation({
    mutationFn: async (body: SettingsUpdate) => {
      const { error } = await api.PATCH("/api/v1/projects/{project_id}/settings", {
        params: { path: { project_id: project.id } },
        body,
      });
      if (error) throw error;
    },
    onSuccess: (_data, body) => {
      setError(null);
      refresh();
      void queryClient.invalidateQueries({ queryKey: ["project-settings-history", project.id] });
      void queryClient.invalidateQueries({ queryKey: ["project-usage", project.id] });
      const changed = Object.fromEntries(
        Object.entries(body).filter((e): e is [string, boolean | number | null] => e[1] !== undefined),
      );
      const description = describeSettingsChange(changed);
      setAnnounce(description.charAt(0).toUpperCase() + description.slice(1) + ".");
    },
    onError: (e) => setError(errorMessage(e)),
  });

  const usage = useQuery({
    queryKey: ["project-usage", project.id],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/usage", {
        params: { path: { project_id: project.id } },
      });
      if (error) throw error;
      return data;
    },
  });

  const [aiQuotaDraft, setAiQuotaDraft] = useState(
    project.settings.quota_ai_tokens_per_day?.toString() ?? "",
  );
  const [storageQuotaDraft, setStorageQuotaDraft] = useState(
    project.settings.quota_storage_bytes != null
      ? Math.round(project.settings.quota_storage_bytes / 1024 ** 3).toString()
      : "",
  );
  const [trainingQuotaDraft, setTrainingQuotaDraft] = useState(
    project.settings.quota_training_minutes_per_day?.toString() ?? "",
  );

  const saveQuotas = () => {
    const next = {
      quota_ai_tokens_per_day: aiQuotaDraft.trim() === "" ? null : Number(aiQuotaDraft),
      quota_storage_bytes:
        storageQuotaDraft.trim() === "" ? null : Number(storageQuotaDraft) * 1024 ** 3,
      quota_training_minutes_per_day:
        trainingQuotaDraft.trim() === "" ? null : Number(trainingQuotaDraft),
    };
    // Only send fields that actually changed — a batch "Save quotas" button
    // covering three independent fields shouldn't re-announce (or re-audit,
    // via settings history) the two the user didn't touch.
    const body: SettingsUpdate = {};
    if (next.quota_ai_tokens_per_day !== project.settings.quota_ai_tokens_per_day) {
      body.quota_ai_tokens_per_day = next.quota_ai_tokens_per_day;
    }
    if (next.quota_storage_bytes !== project.settings.quota_storage_bytes) {
      body.quota_storage_bytes = next.quota_storage_bytes;
    }
    if (next.quota_training_minutes_per_day !== project.settings.quota_training_minutes_per_day) {
      body.quota_training_minutes_per_day = next.quota_training_minutes_per_day;
    }
    if (Object.keys(body).length > 0) updateSettings.mutate(body);
  };

  const history = useQuery({
    queryKey: ["project-settings-history", project.id],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/settings/history", {
        params: { path: { project_id: project.id } },
      });
      if (error) throw error;
      return data;
    },
  });

  const remove = useMutation({
    mutationFn: async () => {
      const { error } = await api.DELETE("/api/v1/projects/{project_id}", {
        params: { path: { project_id: project.id } },
        body: { confirm_name: typed },
      });
      if (error) throw error;
    },
    onSuccess: () => {
      setAnnounce(`Deleted project ${project.name}.`);
      void queryClient.invalidateQueries({ queryKey: ["projects"] });
      router.push("/");
    },
    onError: (e) => setError(errorMessage(e)),
  });

  return (
    <Card className="p-5">
      <LiveRegion message={announce} />
      <h2 className="mb-4 text-sm font-medium text-fg-secondary">Project settings</h2>
      <form
        className="flex flex-col gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          if (dirty && changes) update.mutate(changes);
        }}
      >
        <label className="flex flex-col gap-1 text-xs text-fg-muted">
          Name
          <Input value={name} onChange={(e) => setName(e.target.value)} maxLength={120} />
        </label>
        <label className="flex flex-col gap-1 text-xs text-fg-muted">
          Description
          <textarea
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            maxLength={2000}
            rows={3}
            className="resize-y rounded-lg border border-white/10 bg-elevated px-3.5 py-2.5 text-sm text-fg placeholder:text-fg-muted focus:border-primary/60 focus:outline-none focus:ring-2 focus:ring-primary/25"
          />
        </label>
        <div className="flex items-center justify-between gap-2">
          <Button
            variant="ghost"
            type="button"
            disabled={update.isPending}
            onClick={() => update.mutate({ archived: !archived })}
            title={
              archived
                ? "Bring the project back to your project list"
                : "Hide from your project list; nothing is deleted"
            }
          >
            {archived ? "Unarchive" : "Archive"}
          </Button>
          <Button type="submit" disabled={!dirty || update.isPending}>
            {update.isPending ? "Saving…" : "Save"}
          </Button>
        </div>
      </form>

      <div className="mt-5 flex flex-col gap-3 border-t border-white/8 pt-4">
        <SettingToggle
          label="Auto-approve agent plans"
          description="Run the AI's plans immediately instead of waiting for a per-step approval."
          checked={project.settings.auto_approve_agent}
          disabled={updateSettings.isPending}
          onChange={(v) => updateSettings.mutate({ auto_approve_agent: v })}
        />
        <SettingToggle
          label="Require approval for production"
          description="An admin must approve before a registry version can be promoted to production."
          checked={project.settings.require_prod_approval}
          disabled={updateSettings.isPending}
          onChange={(v) => updateSettings.mutate({ require_prod_approval: v })}
        />
      </div>

      <div className="mt-5 flex flex-col gap-3 border-t border-white/8 pt-4">
        <h3 className="text-sm font-medium text-fg-secondary">Usage &amp; quotas</h3>
        <p className="text-xs text-fg-muted">
          Leave a field blank for unlimited. Daily quotas reset at midnight UTC.
        </p>
        <QuotaRow
          label="AI tokens / day"
          draft={aiQuotaDraft}
          onDraftChange={setAiQuotaDraft}
          used={
            usage.data?.ai_tokens_per_day ? Math.round(usage.data.ai_tokens_per_day.used) : null
          }
          usedLabel={(n) => n.toLocaleString()}
        />
        <QuotaRow
          label="Storage (GB)"
          draft={storageQuotaDraft}
          onDraftChange={setStorageQuotaDraft}
          used={usage.data?.storage_bytes ? usage.data.storage_bytes.used / 1024 ** 3 : null}
          usedLabel={(n) => `${n.toFixed(2)} GB`}
        />
        <QuotaRow
          label="Training minutes / day"
          draft={trainingQuotaDraft}
          onDraftChange={setTrainingQuotaDraft}
          used={
            usage.data?.training_minutes_per_day
              ? Math.round(usage.data.training_minutes_per_day.used)
              : null
          }
          usedLabel={(n) => n.toLocaleString()}
        />
        <Button
          variant="ghost"
          className="self-start"
          disabled={updateSettings.isPending}
          onClick={saveQuotas}
        >
          {updateSettings.isPending ? "Saving…" : "Save quotas"}
        </Button>
      </div>

      {history.data && history.data.length > 0 && (
        <details className="mt-3 border-t border-white/8 pt-3">
          <summary className="cursor-pointer select-none text-xs text-fg-muted">
            Settings history ({history.data.length})
          </summary>
          <ul className="mt-2 flex flex-col gap-1.5">
            {history.data.map((entry, i) => (
              <li key={`${entry.changed_at}-${i}`} className="text-xs text-fg-secondary">
                <span className="text-fg-muted">{relativeTime(entry.changed_at)}</span>
                {" — "}
                {entry.changed_by_name ?? "someone"} {describeSettingsChange(entry.changes)}
              </li>
            ))}
          </ul>
        </details>
      )}

      <ErrorText>{error}</ErrorText>

      {canDelete && (
        <div className="mt-5 border-t border-white/8 pt-4">
          <p className="mb-2 text-xs font-medium uppercase tracking-wide text-danger">Danger zone</p>
          {!confirming ? (
            <Button variant="danger" onClick={() => setConfirming(true)}>
              Delete project…
            </Button>
          ) : (
            <div className="flex flex-col gap-2">
              <p className="text-xs text-fg-secondary">
                The project disappears from every list immediately and is permanently deleted
                after 30 days. Type{" "}
                <strong className="font-mono text-fg">{project.name}</strong> to confirm.
              </p>
              <Input
                value={typed}
                onChange={(e) => setTyped(e.target.value)}
                placeholder={project.name}
                aria-label="Type the project name to confirm deletion"
                autoFocus
              />
              <div className="flex gap-2">
                <Button
                  variant="danger"
                  disabled={!confirmMatches(typed, project.name) || remove.isPending}
                  onClick={() => remove.mutate()}
                >
                  {remove.isPending ? "Deleting…" : "Delete this project"}
                </Button>
                <Button
                  variant="ghost"
                  onClick={() => {
                    setConfirming(false);
                    setTyped("");
                  }}
                >
                  Cancel
                </Button>
              </div>
            </div>
          )}
        </div>
      )}
    </Card>
  );
}

/** A labeled on/off row (R5.2) — `role="switch"` per the WAI-ARIA switch
 * pattern, since this toggles a setting immediately rather than submitting a form. */
function SettingToggle({
  label,
  description,
  checked,
  disabled,
  onChange,
}: {
  label: string;
  description: string;
  checked: boolean;
  disabled: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <div className="flex items-start justify-between gap-4">
      <div>
        <p className="text-sm text-fg">{label}</p>
        <p className="text-xs text-fg-muted">{description}</p>
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={label}
        disabled={disabled}
        onClick={() => onChange(!checked)}
        className={`relative h-5 w-9 shrink-0 rounded-full transition-colors disabled:opacity-50 ${
          checked ? "bg-primary" : "bg-white/15"
        }`}
      >
        <span
          className={`absolute top-0.5 left-0.5 size-4 rounded-full bg-white transition-transform ${
            checked ? "translate-x-4" : "translate-x-0"
          }`}
        />
      </button>
    </div>
  );
}

/** One quota dimension (NFR-7): today's usage (once loaded) alongside an
 * editable limit. Blank means unlimited — saved as `null`, not 0, so an
 * empty field can't be mistaken for "allow nothing". */
function QuotaRow({
  label,
  draft,
  onDraftChange,
  used,
  usedLabel,
}: {
  label: string;
  draft: string;
  onDraftChange: (value: string) => void;
  used: number | null;
  usedLabel: (used: number) => string;
}) {
  return (
    <div className="flex items-center justify-between gap-4">
      <div>
        <p className="text-sm text-fg">{label}</p>
        <p className="text-xs text-fg-muted">
          {used === null ? "Loading…" : `${usedLabel(used)} used today`}
        </p>
      </div>
      <div className="w-28">
        <Input
          type="number"
          min={0}
          inputMode="numeric"
          placeholder="Unlimited"
          value={draft}
          onChange={(e) => onDraftChange(e.target.value)}
          className="text-right"
        />
      </div>
    </div>
  );
}
