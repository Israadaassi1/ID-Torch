"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { motion } from "motion/react";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";

import { LiveRegion } from "@/components/live-region";
import { PlanStepArgs } from "@/components/plan-step-args";
import { Badge, Button, type Tone } from "@/components/ui";
import { useAgentInbox } from "@/lib/agent-inbox";
import { api, errorMessage } from "@/lib/api/client";
import {
  conversationLabel,
  isBlank,
  loadSelectedConversation,
  pickConversation,
  saveSelectedConversation,
} from "@/lib/conversations";
import { planToShow } from "@/lib/plan";
import { refLinks } from "@/lib/refs";
import { studioSocket, type WsEnvelope } from "@/lib/ws";

type Block = {
  type?: unknown;
  text?: unknown;
  name?: unknown;
  content?: unknown;
};
type Message = { id: string; role: string; content: Block[] };
type Step = {
  id: string;
  ordinal: number;
  title: string;
  tool_name: string;
  tool_args: Record<string, unknown>;
  mutating: boolean;
  status: string;
  result_summary: string | null;
  result_refs?: Record<string, unknown> | null;
  error?: string | null;
};
type Plan = {
  id: string;
  status: string;
  title: string;
  steps: Step[];
};

const STEP_TONE: Record<string, Tone> = {
  pending: "default",
  running: "primary",
  succeeded: "success",
  failed: "danger",
  skipped: "warning",
  rejected: "warning",
};

export function AgentPanel({
  projectId,
  visible = true,
}: {
  projectId: string;
  /** False while the shell keeps the panel mounted but hidden. */
  visible?: boolean;
}) {
  const queryClient = useQueryClient();
  const [streamingText, setStreamingText] = useState("");
  const [toolActivity, setToolActivity] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [announcement, setAnnouncement] = useState("");
  const messageList = useRef<HTMLDivElement>(null);
  // The plan this tab is working with (kept so its card can show results
  // after approval); anything else pending comes from the server below.
  const [activePlan, setActivePlan] = useState<{
    conversationId: string;
    planId: string;
  } | null>(null);
  const setPendingPlan = (conversationId: string, planId: string | null) => {
    setActivePlan(planId === null ? null : { conversationId, planId });
    void queryClient.invalidateQueries({ queryKey: ["pending-plans", conversationId] });
  };

  // All conversations for the project, newest first. A project always has at
  // least one, so an empty list creates the first in the same query rather
  // than via a setState-in-effect.
  const conversations = useQuery({
    queryKey: ["conversations", projectId],
    queryFn: async () => {
      const list = await api.GET("/api/v1/projects/{project_id}/conversations", {
        params: { path: { project_id: projectId } },
      });
      if (list.error) throw list.error;
      if (list.data.length > 0) return list.data;
      const created = await api.POST("/api/v1/projects/{project_id}/conversations", {
        params: { path: { project_id: projectId } },
      });
      if (created.error) throw created.error;
      return [created.data];
    },
  });
  // The chosen conversation is remembered per tab; `convTick` forces a re-read.
  const [, setConvTick] = useState(0);
  const allConversations = conversations.data ?? [];
  const current = pickConversation(allConversations, loadSelectedConversation(projectId));
  const conversationId = current?.id ?? null;
  const selectConversation = (id: string) => {
    saveSelectedConversation(projectId, id);
    setStreamingText("");
    setToolActivity(null);
    setConvTick((n) => n + 1);
  };
  const startConversation = useMutation({
    mutationFn: async () => {
      const { data, error } = await api.POST("/api/v1/projects/{project_id}/conversations", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: async (created) => {
      await queryClient.invalidateQueries({ queryKey: ["conversations", projectId] });
      selectConversation(created.id);
    },
  });
  const pendingPlans = useQuery({
    queryKey: ["pending-plans", conversationId],
    enabled: !!conversationId,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/conversations/{conversation_id}/plans", {
        params: {
          path: { conversation_id: conversationId! },
          query: { status: "awaiting_approval" },
        },
      });
      if (error) throw error;
      return data.map((plan) => plan.id);
    },
  });
  const pendingPlanId = planToShow(activePlan, conversationId, pendingPlans.data);

  const messages = useQuery({
    queryKey: ["messages", conversationId],
    enabled: !!conversationId,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/conversations/{conversation_id}/messages", {
        params: { path: { conversation_id: conversationId! } },
      });
      if (error) throw error;
      return data as Message[];
    },
  });

  // Stream assistant text + tool chips over the conversation channel.
  useEffect(() => {
    if (!conversationId) return;
    const handler = (envelope: WsEnvelope) => {
      const data = envelope.data as Record<string, unknown>;
      if (envelope.event === "message.delta") {
        setStreamingText((prev) => prev + String(data.text ?? ""));
      } else if (envelope.event === "message.tool_use") {
        setToolActivity(String(data.tool ?? ""));
      } else if (envelope.event === "message.done") {
        setToolActivity(null);
      } else if (envelope.event === "plan.step_update") {
        void queryClient.invalidateQueries({ queryKey: ["plan"] });
      } else if (envelope.event === "plan.created" && data.auto_approved === false) {
        // Also reaches collaborators in the same conversation.
        setActivePlan({ conversationId, planId: String(data.plan_id) });
        void queryClient.invalidateQueries({ queryKey: ["pending-plans", conversationId] });
      } else if (envelope.event === "message.created") {
        // A message posted outside a live turn — e.g. a run diagnosis (R5.5).
        void queryClient.invalidateQueries({ queryKey: ["messages", conversationId] });
      }
    };
    return studioSocket.subscribe(`conv:${conversationId}`, handler);
  }, [conversationId, queryClient]);

  useEffect(() => {
    // Also on reopen: a hidden element cannot scroll. Not scrollIntoView, which
    // scrolls every ancestor too, the window included.
    const list = messageList.current;
    if (visible && list) list.scrollTop = list.scrollHeight;
  }, [messages.data, streamingText, toolActivity, visible]);

  const send = useMutation({
    mutationFn: async (text: string) => {
      const { data, error } = await api.POST("/api/v1/conversations/{conversation_id}/messages", {
        params: { path: { conversation_id: conversationId! } },
        body: { content: text },
      });
      if (error) throw error;
      return data;
    },
    onMutate: () => {
      setBusy(true);
      setStreamingText("");
      setAnnouncement("The assistant is working.");
    },
    onSettled: () => {
      setBusy(false);
      // onSend overrides this when the turn ends in a plan or an error.
      setAnnouncement("The assistant finished responding.");
      setStreamingText("");
      setToolActivity(null);
      void queryClient.invalidateQueries({ queryKey: ["messages", conversationId] });
      // The server titles a conversation from its first message.
      void queryClient.invalidateQueries({ queryKey: ["conversations", projectId] });
    },
  });

  const [error, setError] = useState<string | null>(null);

  async function onSend(text: string) {
    setError(null);
    if (conversationId) setPendingPlan(conversationId, null);
    try {
      const result = await send.mutateAsync(text);
      if (result.status === "awaiting_approval" && result.plan && conversationId) {
        setPendingPlan(conversationId, result.plan.id);
        setAnnouncement("The assistant proposed a plan and is waiting for your approval.");
      }
    } catch (err) {
      setError(errorMessage(err));
      setAnnouncement("The assistant could not respond.");
    }
  }

  // A prompt handed over from the command palette: send it once the
  // conversation is ready and the panel is idle.
  const inbox = useAgentInbox((s) => s.prompt);
  useEffect(() => {
    if (!inbox || !conversationId || busy) return;
    const timer = setTimeout(() => {
      useAgentInbox.getState().clear();
      void onSend(inbox);
    }, 0);
    return () => clearTimeout(timer);
  });

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-2 border-b border-white/8 px-4 py-2.5">
        <span className="text-primary">✦</span>
        <span className="shrink-0 text-sm font-medium text-fg">AI Engineer</span>
        {allConversations.length > 0 && (
          <select
            aria-label="Conversation"
            value={conversationId ?? ""}
            disabled={busy}
            onChange={(e) => selectConversation(e.target.value)}
            className="ml-auto min-w-0 flex-1 truncate rounded-md border border-white/10 bg-elevated px-2 py-1 text-xs text-fg-secondary disabled:opacity-50"
          >
            {allConversations.map((c) => (
              <option key={c.id} value={c.id}>
                {conversationLabel(c)}
              </option>
            ))}
          </select>
        )}
        <button
          onClick={() => startConversation.mutate()}
          disabled={busy || startConversation.isPending || !current || isBlank(current)}
          title={
            current && isBlank(current)
              ? "This conversation is still empty"
              : "Start a new conversation"
          }
          aria-label="New conversation"
          className="shrink-0 rounded-md px-2 py-1 text-sm text-fg-muted transition-colors hover:bg-white/5 hover:text-fg disabled:opacity-40"
        >
          +
        </button>
      </div>

      <div ref={messageList} className="flex-1 overflow-y-auto scroll-smooth px-4 py-4">
        <div className="flex flex-col gap-4">
          {messages.data?.map((m) => (
            <MessageBubble key={m.id} message={m} />
          ))}
          {busy && streamingText && (
            <div className="rounded-lg bg-elevated px-3 py-2 text-sm text-fg">
              <div className="markdown-body">
                <ReactMarkdown>{streamingText}</ReactMarkdown>
              </div>
              <span className="ml-0.5 inline-block h-3.5 w-1.5 animate-pulse bg-primary align-middle" />
            </div>
          )}
          {toolActivity && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="flex items-center gap-2 text-xs text-fg-secondary"
            >
              <span className="size-1.5 animate-pulse rounded-full bg-accent" />
              running <span className="font-mono text-accent">{toolActivity}</span>…
            </motion.div>
          )}
          {pendingPlanId && (
            <PlanCard
              planId={pendingPlanId}
              projectId={projectId}
              onExecuted={() =>
                void queryClient.invalidateQueries({ queryKey: ["messages", conversationId] })
              }
              onResolved={() => {
                if (conversationId) setPendingPlan(conversationId, null);
                void queryClient.invalidateQueries({ queryKey: ["messages", conversationId] });
              }}
            />
          )}
        </div>
      </div>

      <LiveRegion message={announcement} />
      <Composer disabled={busy || !conversationId} error={error} onSend={onSend} />
    </div>
  );
}

function MessageBubble({ message }: { message: Message }) {
  const text = message.content
    .filter((b) => b.type === "text" && typeof b.text === "string")
    .map((b) => b.text as string)
    .join("\n");
  const toolUses = message.content.filter((b) => b.type === "tool_use");

  // Tool-result-only messages (user role) are internal — don't render.
  if (message.role === "user" && message.content.some((b) => b.type === "tool_result")) {
    return null;
  }
  if (!text && toolUses.length === 0) return null;

  const isUser = message.role === "user";
  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      className={isUser ? "flex justify-end" : ""}
    >
      <div
        className={`max-w-[90%] rounded-lg px-3 py-2 text-sm ${
          isUser ? "bg-primary/15 text-fg" : "bg-elevated text-fg"
        }`}
      >
        {text && (
          <div className="markdown-body">
            <ReactMarkdown>{text}</ReactMarkdown>
          </div>
        )}
        {toolUses.map((t, i) => (
          <div key={i} className="mt-1 flex items-center gap-1.5 text-xs text-fg-muted">
            <span className="font-mono text-accent">{String(t.name ?? "")}</span>
          </div>
        ))}
      </div>
    </motion.div>
  );
}

export function PlanCard({
  planId,
  projectId,
  onResolved,
  onExecuted,
}: {
  planId: string;
  /** Enables links to the entities a finished step created or changed. */
  projectId?: string;
  /** The plan was rejected or dismissed: remove the card. */
  onResolved: () => void;
  /** The plan was approved and its steps have run; the card stays to show results. */
  onExecuted?: () => void;
}) {
  const queryClient = useQueryClient();
  const [selected, setSelected] = useState<Set<string> | null>(null);

  const plan = useQuery({
    queryKey: ["plan", planId],
    refetchInterval: (query) => {
      const status = (query.state.data as Plan | undefined)?.status;
      return status === "executing" ? 500 : false;
    },
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/plans/{plan_id}", {
        params: { path: { plan_id: planId } },
      });
      if (error) throw error;
      return data as Plan;
    },
  });

  const approve = useMutation({
    mutationFn: async (stepIds: string[] | null) => {
      const { error } = await api.POST("/api/v1/plans/{plan_id}/approve", {
        params: { path: { plan_id: planId } },
        body: { step_ids: stepIds },
      });
      if (error) throw error;
    },
    onSuccess: () => {
      // The approve request runs the steps before it returns, so results are
      // ready. Keep the card up to show them; Dismiss removes it.
      void queryClient.invalidateQueries({ queryKey: ["plan", planId] });
      onExecuted?.();
    },
  });

  const reject = useMutation({
    mutationFn: async () => {
      const { error } = await api.POST("/api/v1/plans/{plan_id}/reject", {
        params: { path: { plan_id: planId } },
      });
      if (error) throw error;
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["plan", planId] });
      onResolved();
    },
  });

  if (!plan.data) return null;
  const awaiting = plan.data.status === "awaiting_approval";
  const mutatingSteps = plan.data.steps.filter((s) => s.mutating);

  function toggle(id: string) {
    setSelected((prev) => {
      const next = new Set(prev ?? mutatingSteps.map((s) => s.id));
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="rounded-xl border border-primary/30 bg-surface p-4"
    >
      <div className="mb-3 flex items-center gap-2">
        <Badge tone="primary">plan</Badge>
        <span className="text-sm font-medium text-fg">Proposed actions</span>
      </div>
      <ol className="mb-3 flex flex-col gap-2">
        {plan.data.steps.map((step) => {
          const isSelected = selected === null || selected.has(step.id);
          return (
            <li
              key={step.id}
              className="flex items-start gap-2 rounded-lg bg-elevated px-3 py-2"
            >
              {awaiting && step.mutating && (
                <input
                  type="checkbox"
                  checked={isSelected}
                  onChange={() => toggle(step.id)}
                  className="mt-1 accent-primary"
                />
              )}
              <div className="flex-1">
                <div className="flex items-center justify-between">
                  <span className="text-sm text-fg">{step.title}</span>
                  <Badge tone={STEP_TONE[step.status] ?? "default"}>{step.status}</Badge>
                </div>
                <code className="text-xs text-fg-muted">{step.tool_name}</code>
                <PlanStepArgs
                  planId={planId}
                  stepId={step.id}
                  args={step.tool_args}
                  editable={awaiting && step.mutating}
                />
                {step.result_summary && (
                  <p className="mt-1 text-xs text-success">{step.result_summary}</p>
                )}
                {step.status === "failed" && step.error && (
                  <p className="mt-1 text-xs text-danger">{step.error}</p>
                )}
                {projectId && step.status === "succeeded" && (
                  <StepRefs projectId={projectId} refs={step.result_refs} />
                )}
              </div>
            </li>
          );
        })}
      </ol>
      {awaiting && (
        <div className="flex gap-2">
          <Button
            onClick={() =>
              approve.mutate(
                selected === null ? null : mutatingSteps.filter((s) => selected.has(s.id)).map((s) => s.id),
              )
            }
            disabled={approve.isPending}
          >
            {approve.isPending ? "Running…" : "Approve"}
          </Button>
          <Button variant="danger" onClick={() => reject.mutate()} disabled={reject.isPending}>
            Reject
          </Button>
        </div>
      )}
      {!awaiting && plan.data.status !== "executing" && (
        <Button variant="ghost" className="px-3 py-1 text-xs" onClick={onResolved}>
          Dismiss
        </Button>
      )}
    </motion.div>
  );
}

function Composer({
  disabled,
  error,
  onSend,
}: {
  disabled: boolean;
  error: string | null;
  onSend: (text: string) => void;
}) {
  const [value, setValue] = useState("");
  return (
    <div className="border-t border-white/8 p-3">
      {error && (
        <p role="alert" className="mb-2 text-xs text-danger">
          {error}
        </p>
      )}
      <form
        className="flex gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          if (value.trim()) {
            onSend(value.trim());
            setValue("");
          }
        }}
      >
        <textarea
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              if (value.trim() && !disabled) {
                onSend(value.trim());
                setValue("");
              }
            }
          }}
          placeholder="Ask the AI to build, train, or explain…"
          rows={2}
          className="flex-1 resize-none rounded-lg border border-white/10 bg-elevated px-3 py-2 text-sm text-fg placeholder:text-fg-muted focus:border-primary/60 focus:outline-none"
        />
        <Button type="submit" disabled={disabled || !value.trim()}>
          Send
        </Button>
      </form>
    </div>
  );
}

/** "Changed: Run · Model" — links to where the step's results live (FR-2.6). */
function StepRefs({
  projectId,
  refs,
}: {
  projectId: string;
  refs: Record<string, unknown> | null | undefined;
}) {
  const links = refLinks(projectId, refs);
  if (links.length === 0) return null;
  return (
    <p className="mt-1 flex flex-wrap items-center gap-x-2 text-xs text-fg-muted">
      <span>Changed:</span>
      {links.map((l) => (
        <Link key={l.label} href={l.href} className="text-accent hover:underline">
          {l.label}
        </Link>
      ))}
    </p>
  );
}
