"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { Badge, Button, Card, ErrorText, Input } from "@/components/ui";
import { LiveRegion } from "@/components/live-region";
import { api, errorMessage } from "@/lib/api/client";
import { useAuth } from "@/lib/auth-store";
import { assignableRoles, canManageMember, inviteLink, type Role } from "@/lib/team";

/** Members, roles and invitations for a project (FR-1.3/1.4). Invitations have
 * no email delivery yet, so the inviter shares the generated link. */
export function TeamCard({ projectId, myRole }: { projectId: string; myRole: Role }) {
  const queryClient = useQueryClient();
  const router = useRouter();
  const myId = useAuth((s) => s.user?.id);
  const [error, setError] = useState<string | null>(null);
  const [link, setLink] = useState<{ email: string; url: string } | null>(null);
  const [copied, setCopied] = useState(false);
  const [announce, setAnnounce] = useState("");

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

  const refresh = () => queryClient.invalidateQueries({ queryKey: ["members", projectId] });
  const onError = (e: unknown) => setError(errorMessage(e));

  const invite = useMutation({
    mutationFn: async (args: { email: string; role: Role }) => {
      const { data, error } = await api.POST("/api/v1/projects/{project_id}/members", {
        params: { path: { project_id: projectId } },
        body: { email: args.email, role: args.role },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (inv) => {
      setError(null);
      setCopied(false);
      setLink(inv.token ? { email: inv.email, url: inviteLink(window.location.origin, inv.token) } : null);
      setAnnounce(`Invitation sent to ${inv.email}.`);
    },
    onError,
  });

  const changeRole = useMutation({
    mutationFn: async (args: { userId: string; role: Role }) => {
      const { error } = await api.PATCH("/api/v1/projects/{project_id}/members/{user_id}", {
        params: { path: { project_id: projectId, user_id: args.userId } },
        body: { role: args.role },
      });
      if (error) throw error;
    },
    onSuccess: (_data, args) => {
      setError(null);
      void refresh();
      const member = members.data?.find((m) => m.user_id === args.userId);
      setAnnounce(`${member?.name ?? "Member"} is now ${args.role}.`);
    },
    onError,
  });

  const remove = useMutation({
    mutationFn: async (userId: string) => {
      const { error } = await api.DELETE("/api/v1/projects/{project_id}/members/{user_id}", {
        params: { path: { project_id: projectId, user_id: userId } },
      });
      if (error) throw error;
    },
    onSuccess: (_data, userId) => {
      setError(null);
      if (userId === myId) {
        // Leaving revokes our own access, so there is nothing left to show here.
        router.push("/");
      } else {
        const member = members.data?.find((m) => m.user_id === userId);
        setAnnounce(`Removed ${member?.name ?? "member"}.`);
        void refresh();
      }
    },
    onError,
  });

  const grantable = assignableRoles(myRole);

  async function copy(url: string) {
    try {
      await navigator.clipboard.writeText(url);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  }

  return (
    <Card className="p-5">
      <LiveRegion message={announce} />
      <h2 className="mb-4 text-sm font-medium text-fg-secondary">Members</h2>
      <ul className="flex flex-col gap-3">
        {members.data?.map((member) => {
          const isMe = member.user_id === myId;
          const manageable = canManageMember(myRole, member.role);
          return (
            <li key={member.user_id} className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <p className="truncate text-sm text-fg">
                  {member.name}
                  {isMe && <span className="ml-1 text-xs text-fg-muted">(you)</span>}
                </p>
                <p className="truncate text-xs text-fg-muted">{member.email}</p>
              </div>
              <div className="flex shrink-0 items-center gap-1.5">
                {manageable && grantable.length > 0 ? (
                  <select
                    aria-label={`Role for ${member.name}`}
                    value={member.role}
                    disabled={changeRole.isPending}
                    onChange={(e) =>
                      changeRole.mutate({ userId: member.user_id, role: e.target.value as Role })
                    }
                    className="rounded border border-white/10 bg-elevated px-1.5 py-0.5 text-xs text-fg-secondary"
                  >
                    {/* Keep the current role selectable even if this actor couldn't grant it. */}
                    {[...new Set([member.role, ...grantable])].map((r) => (
                      <option key={r} value={r} disabled={!grantable.includes(r)}>
                        {r}
                      </option>
                    ))}
                  </select>
                ) : (
                  <Badge tone={member.role === "owner" ? "primary" : "default"}>{member.role}</Badge>
                )}
                {(manageable || (isMe && member.role !== "owner")) && (
                  <button
                    onClick={() => {
                      const what = isMe ? "leave this project" : `remove ${member.name}`;
                      if (window.confirm(`Are you sure you want to ${what}?`)) {
                        remove.mutate(member.user_id);
                      }
                    }}
                    className="rounded px-1.5 py-0.5 text-xs text-fg-muted hover:bg-white/5 hover:text-danger"
                    title={isMe ? "Leave project" : "Remove member"}
                    aria-label={isMe ? "Leave project" : `Remove ${member.name}`}
                  >
                    {isMe ? "Leave" : "×"}
                  </button>
                )}
              </div>
            </li>
          );
        })}
      </ul>

      <ErrorText>{error}</ErrorText>

      {grantable.length > 0 && (
        <form
          className="mt-4 flex flex-col gap-2 border-t border-white/8 pt-4"
          onSubmit={(e) => {
            e.preventDefault();
            const form = e.currentTarget;
            const data = new FormData(form);
            invite.mutate(
              { email: String(data.get("email")), role: String(data.get("role")) as Role },
              { onSuccess: () => form.reset() },
            );
          }}
        >
          <p className="text-xs font-medium uppercase tracking-wide text-fg-muted">Invite</p>
          <Input name="email" type="email" placeholder="teammate@example.com" required />
          <div className="flex gap-2">
            <select
              name="role"
              defaultValue="editor"
              className="flex-1 rounded-lg border border-white/10 bg-elevated px-3 py-2 text-sm text-fg"
            >
              {grantable.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
            <Button type="submit" disabled={invite.isPending}>
              {invite.isPending ? "Inviting…" : "Invite"}
            </Button>
          </div>
        </form>
      )}

      {link && (
        <div className="mt-3 rounded-lg bg-elevated p-3">
          <p className="mb-1 text-xs text-fg-secondary">
            Share this link with <strong className="text-fg">{link.email}</strong> — shown once,
            valid for their address only.
          </p>
          <p className="mb-2 break-all font-mono text-[11px] text-warning">{link.url}</p>
          <Button variant="ghost" className="px-3 py-1 text-xs" onClick={() => void copy(link.url)}>
            {copied ? "Copied" : "Copy link"}
          </Button>
        </div>
      )}
    </Card>
  );
}
