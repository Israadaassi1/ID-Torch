"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import ReactMarkdown from "react-markdown";

import { Button, ErrorText } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";

type TargetType = "run" | "registry_version" | "dataset" | "code_file";

export type CommentAnchor = { file: string; line: number };

type Comment = {
  id: string;
  author_name: string | null;
  body_md: string;
  parent_id: string | null;
  resolved_at: string | null;
  created_at: string;
  anchor?: Record<string, unknown> | null;
};

type Summary = { summary_md: string; action_items: string[] };

/** Shared with callers that only need the raw list (e.g. to compute which
 * code lines have comments) — same query key, so it's one cache entry. */
export function commentsQueryKey(projectId: string, targetType: TargetType, targetId: string) {
  return ["comments", projectId, targetType, targetId];
}

export async function fetchComments(
  projectId: string,
  targetType: TargetType,
  targetId: string,
): Promise<Comment[]> {
  const { data, error } = await api.GET("/api/v1/projects/{project_id}/comments", {
    params: {
      path: { project_id: projectId },
      query: { target_type: targetType, target_id: targetId },
    },
  });
  if (error) throw error;
  return data as Comment[];
}

/** Reusable threaded discussion for any commentable target (FR-16.2/16.5).
 * When `anchor` is given (line-anchored code comments, R7.6), only root
 * comments anchored to that exact file+line are shown, and new root
 * comments are posted with that anchor; replies never carry their own
 * anchor since they belong to the anchored root. Omitting `anchor` keeps
 * the original unfiltered behavior for run/dataset/registry_version. */
export function CommentsThread({
  projectId,
  targetType,
  targetId,
  anchor,
}: {
  projectId: string;
  targetType: TargetType;
  targetId: string;
  anchor?: CommentAnchor;
}) {
  const queryClient = useQueryClient();
  const key = commentsQueryKey(projectId, targetType, targetId);
  const [replyTo, setReplyTo] = useState<string | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [error, setError] = useState<string | null>(null);

  const comments = useQuery({
    queryKey: key,
    queryFn: () => fetchComments(projectId, targetType, targetId),
  });

  const post = useMutation({
    mutationFn: async (args: { body: string; parentId: string | null }) => {
      const { error } = await api.POST("/api/v1/projects/{project_id}/comments", {
        params: { path: { project_id: projectId } },
        body: {
          target_type: targetType,
          target_id: targetId,
          body_md: args.body,
          parent_id: args.parentId,
          anchor: args.parentId === null && anchor ? anchor : null,
        },
      });
      if (error) throw error;
    },
    onSuccess: () => {
      setReplyTo(null);
      setError(null);
      void queryClient.invalidateQueries({ queryKey: key });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  const resolve = useMutation({
    mutationFn: async (id: string) => {
      const { error } = await api.POST("/api/v1/comments/{comment_id}/resolve", {
        params: { path: { comment_id: id } },
      });
      if (error) throw error;
    },
    onSuccess: () => queryClient.invalidateQueries({ queryKey: key }),
    onError: (e) => setError(errorMessage(e)),
  });

  const summarize = useMutation({
    mutationFn: async () => {
      const { data, error } = await api.POST(
        "/api/v1/projects/{project_id}/comments/summarize",
        {
          params: {
            path: { project_id: projectId },
            query: { target_type: targetType, target_id: targetId },
          },
        },
      );
      if (error) throw error;
      return data as Summary;
    },
    onSuccess: (data) => {
      setError(null);
      setSummary(data);
    },
    onError: (e) => setError(errorMessage(e)),
  });

  const all = comments.data ?? [];
  const isInScope = (c: Comment): boolean => {
    if (!anchor) return true;
    const root = c.parent_id === null ? c : all.find((r) => r.id === c.parent_id);
    return root != null && root.anchor?.file === anchor.file && root.anchor?.line === anchor.line;
  };
  const scoped = all.filter(isInScope);
  const roots = scoped.filter((c) => c.parent_id === null);
  const repliesOf = (id: string) => scoped.filter((c) => c.parent_id === id);

  return (
    <div className="mt-2 border-t border-white/8 pt-2">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-xs text-fg-muted">
          {anchor ? `Line ${anchor.line}` : "Discussion"} ({scoped.length})
        </span>
        {!anchor && all.length > 0 && (
          <button
            className="rounded px-2 py-0.5 text-xs text-primary hover:bg-white/5 disabled:opacity-40"
            disabled={summarize.isPending}
            onClick={() => summarize.mutate()}
          >
            {summarize.isPending ? "Summarizing…" : "✦ Summarize"}
          </button>
        )}
      </div>

      <ErrorText>{error}</ErrorText>

      {summary && (
        <div className="markdown-body mb-2 rounded-lg border border-primary/20 bg-primary/5 p-3 text-xs">
          <ReactMarkdown>{summary.summary_md}</ReactMarkdown>
          {summary.action_items.length > 0 && (
            <ul className="mt-1 list-disc pl-4 text-fg-secondary">
              {summary.action_items.map((a, i) => (
                <li key={i}>{a}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      <div className="flex flex-col gap-2">
        {roots.map((c) => (
          <CommentItem
            key={c.id}
            comment={c}
            replies={repliesOf(c.id)}
            onReply={() => setReplyTo(c.id)}
            onResolve={() => resolve.mutate(c.id)}
            replying={replyTo === c.id}
            onSubmitReply={(body) => post.mutate({ body, parentId: c.id })}
            onCancelReply={() => setReplyTo(null)}
          />
        ))}
      </div>

      {replyTo === null && (
        <CommentForm
          placeholder="Add a comment…"
          pending={post.isPending}
          onSubmit={(body) => post.mutate({ body, parentId: null })}
        />
      )}
    </div>
  );
}

function CommentItem({
  comment,
  replies,
  onReply,
  onResolve,
  replying,
  onSubmitReply,
  onCancelReply,
}: {
  comment: Comment;
  replies: Comment[];
  onReply: () => void;
  onResolve: () => void;
  replying: boolean;
  onSubmitReply: (body: string) => void;
  onCancelReply: () => void;
}) {
  return (
    <div className="rounded-lg bg-elevated px-3 py-2">
      <CommentBody comment={comment} onReply={onReply} onResolve={onResolve} />
      {replies.length > 0 && (
        <div className="mt-2 flex flex-col gap-2 border-l border-white/8 pl-3">
          {replies.map((r) => (
            <CommentBody key={r.id} comment={r} />
          ))}
        </div>
      )}
      {replying && (
        <div className="mt-2 pl-3">
          <CommentForm
            placeholder="Reply…"
            pending={false}
            autoFocus
            onSubmit={onSubmitReply}
            onCancel={onCancelReply}
          />
        </div>
      )}
    </div>
  );
}

function CommentBody({
  comment,
  onReply,
  onResolve,
}: {
  comment: Comment;
  onReply?: () => void;
  onResolve?: () => void;
}) {
  return (
    <div>
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-fg-secondary">
          {comment.author_name ?? "unknown"}
          {comment.resolved_at && (
            <span className="ml-2 text-success">✓ resolved</span>
          )}
        </span>
        <div className="flex gap-1">
          {onReply && (
            <button
              className="rounded px-1.5 py-0.5 text-[11px] text-fg-muted hover:bg-white/5"
              onClick={onReply}
            >
              Reply
            </button>
          )}
          {onResolve && !comment.resolved_at && (
            <button
              className="rounded px-1.5 py-0.5 text-[11px] text-success hover:bg-white/5"
              onClick={onResolve}
            >
              Resolve
            </button>
          )}
        </div>
      </div>
      <div className="markdown-body text-sm text-fg">
        <ReactMarkdown>{comment.body_md}</ReactMarkdown>
      </div>
    </div>
  );
}

function CommentForm({
  placeholder,
  pending,
  autoFocus,
  onSubmit,
  onCancel,
}: {
  placeholder: string;
  pending: boolean;
  autoFocus?: boolean;
  onSubmit: (body: string) => void;
  onCancel?: () => void;
}) {
  const [value, setValue] = useState("");
  return (
    <form
      className="mt-2 flex gap-2"
      onSubmit={(e) => {
        e.preventDefault();
        const body = value.trim();
        if (body) {
          onSubmit(body);
          setValue("");
        }
      }}
    >
      <input
        autoFocus={autoFocus}
        value={value}
        onChange={(e) => setValue(e.target.value)}
        placeholder={placeholder}
        className="w-full rounded-lg border border-white/10 bg-elevated px-3 py-2 text-sm text-fg placeholder:text-fg-muted focus:border-primary/60 focus:outline-none"
      />
      <Button type="submit" disabled={pending || !value.trim()}>
        {pending ? "…" : "Send"}
      </Button>
      {onCancel && (
        <Button type="button" variant="ghost" onClick={onCancel}>
          Cancel
        </Button>
      )}
    </form>
  );
}
