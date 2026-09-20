"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { Button, ErrorText } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { argsPreview, parseToolArgs } from "@/lib/plan";

/** Shows what a plan step will run with, and lets the user change it before
 * approving (FR-2.3). Editing is only offered while the plan awaits approval. */
export function PlanStepArgs({
  planId,
  stepId,
  args,
  editable,
}: {
  planId: string;
  stepId: string;
  args: Record<string, unknown>;
  editable: boolean;
}) {
  const queryClient = useQueryClient();
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState("");
  const [problem, setProblem] = useState<string | null>(null);

  const save = useMutation({
    mutationFn: async (toolArgs: Record<string, unknown>) => {
      const { error } = await api.PATCH("/api/v1/plans/{plan_id}/steps/{step_id}", {
        params: { path: { plan_id: planId, step_id: stepId } },
        body: { tool_args: toolArgs },
      });
      if (error) throw error;
    },
    onSuccess: () => {
      setEditing(false);
      setProblem(null);
      void queryClient.invalidateQueries({ queryKey: ["plan", planId] });
    },
    onError: (e) => setProblem(errorMessage(e)),
  });

  if (!editing) {
    return (
      <div className="mt-1 flex items-start justify-between gap-2">
        <code className="min-w-0 break-all text-[11px] text-fg-muted" title={JSON.stringify(args)}>
          {argsPreview(args)}
        </code>
        {editable && (
          <button
            onClick={() => {
              setText(JSON.stringify(args, null, 2));
              setProblem(null);
              setEditing(true);
            }}
            className="shrink-0 text-[11px] text-accent hover:underline"
          >
            Edit args
          </button>
        )}
      </div>
    );
  }

  return (
    <div className="mt-2 flex flex-col gap-2">
      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        rows={Math.min(12, text.split("\n").length + 1)}
        spellCheck={false}
        aria-label="Step arguments (JSON)"
        className="w-full resize-y rounded-lg border border-white/10 bg-base px-2 py-1.5 font-mono text-xs text-fg focus:border-primary/60 focus:outline-none"
      />
      <ErrorText>{problem}</ErrorText>
      <div className="flex gap-2">
        <Button
          className="px-3 py-1 text-xs"
          disabled={save.isPending}
          onClick={() => {
            const parsed = parseToolArgs(text);
            if (!parsed.ok) return setProblem(parsed.message);
            save.mutate(parsed.value);
          }}
        >
          {save.isPending ? "Saving…" : "Save"}
        </Button>
        <Button variant="ghost" className="px-3 py-1 text-xs" onClick={() => setEditing(false)}>
          Cancel
        </Button>
      </div>
    </div>
  );
}
