"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { motion } from "motion/react";
import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";

import { PlanStepArgs } from "@/components/plan-step-args";
import { Badge, Button, type Tone } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { loadPendingPlan, savePendingPlan } from "@/lib/plan";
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

export function AgentPanel({ projectId }: { projectId: string }) {
  const queryClient = useQueryClient();
  const [streamingText, setStreamingText] = useState("");
  const [toolActivity, setToolActivity] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const scrollEnd = useRef<HTMLDivElement>(null);
  // The pending plan is remembered in sessionStorage so it survives a reload;
  // `planTick` just forces a re-read when it changes.
  const [, setPlanTick] = useState(0);
  const setPendingPlan = (conversationId: string, planId: string | null) => {
    savePendingPlan(conversationId, planId);
    setPlanTick((n) => n + 1);
  };

  // Ensure a conversation exists for this project — get-or-create in one
  // query so there is no setState-in-effect dance.
  const conversation = useQuery({
    queryKey: ["conversation", projectId],
    queryFn: async () => {
      const list = await api.GET("/api/v1/projects/{project_id}/conversations", {
        params: { path: { project_id: projectId } },
      });
      if (list.error) throw list.error;
      if (list.data.length > 0) return list.data[0];
      const created = await api.POST("/api/v1/projects/{project_id}/conversations", {
        params: { path: { project_id: projectId } },
      });
      if (created.error) throw created.error;
      return created.data;
    },
  });
  const conversationId = conversation.data?.id ?? null;
  const pendingPlanId = conversationId ? loadPendingPlan(conversationId) : null;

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
        setPendingPlan(conversationId, String(data.plan_id));
      }
    };
    return studioSocket.subscribe(`conv:${conversationId}`, handler);
  }, [conversationId, queryClient]);

  useEffect(() => {
    scrollEnd.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.data, streamingText, toolActivity]);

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
    },
    onSettled: () => {
      setBusy(false);
      setStreamingText("");
      setToolActivity(null);
      void queryClient.invalidateQueries({ queryKey: ["messages", conversationId] });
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
      }
    } catch (err) {
      setError(errorMessage(err));
    }
  }

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-2 border-b border-white/8 px-4 py-2.5">
        <span className="text-primary">✦</span>
        <span className="text-sm font-medium text-fg">AI Engineer</span>
      </div>

      <div className="flex-1 overflow-y-auto px-4 py-4">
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
              onResolved={() => {
                if (conversationId) setPendingPlan(conversationId, null);
                void queryClient.invalidateQueries({ queryKey: ["messages", conversationId] });
              }}
            />
          )}
          <div ref={scrollEnd} />
        </div>
      </div>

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

export function PlanCard({ planId, onResolved }: { planId: string; onResolved: () => void }) {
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
      void queryClient.invalidateQueries({ queryKey: ["plan", planId] });
      onResolved();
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
      {error && <p className="mb-2 text-xs text-danger">{error}</p>}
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
