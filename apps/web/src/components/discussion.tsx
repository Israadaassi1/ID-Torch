"use client";

import { useState } from "react";

import { CommentsThread } from "@/components/comments";
import { Card } from "@/components/ui";

/** Collapsible discussion for a run or dataset (FR-16.2). Collapsed by default
 * so the thread's queries only fire for people who open it. */
export function Discussion({
  projectId,
  targetType,
  targetId,
}: {
  projectId: string;
  targetType: "run" | "dataset";
  targetId: string;
}) {
  const [open, setOpen] = useState(false);
  return (
    <Card className="p-4">
      <button
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full items-center justify-between text-sm font-medium text-fg-secondary hover:text-fg"
      >
        <span>Discussion</span>
        <span aria-hidden>{open ? "−" : "+"}</span>
      </button>
      {open && (
        <div className="mt-3">
          <CommentsThread projectId={projectId} targetType={targetType} targetId={targetId} />
        </div>
      )}
    </Card>
  );
}
