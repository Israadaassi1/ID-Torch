"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import type { ReactNode } from "react";

import { Badge, Button, Card, ErrorText } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { collapseUnchanged, diffStats, lineDiff, type DiffOp } from "@/lib/diff";
import { buildPrintHtml, downloadText, exportFilename, printHtml } from "@/lib/doc-export";

export type ViewedDoc = {
  id: string;
  title: string;
  version: number;
  content_md: string;
  pinned_sections: string[];
};
export type PreviousDoc = { version: number; content_md: string };

/** Flattens a react-markdown heading's children back to plain text, so a
 * pin toggle (R6.6) can key off the same heading string the backend splits
 * sections on — `## **Bold** heading` renders `children` as an element
 * array, not a single string. */
export function childrenText(children: ReactNode): string {
  if (typeof children === "string") return children;
  if (typeof children === "number") return String(children);
  if (Array.isArray(children)) return children.map(childrenText).join("");
  if (children && typeof children === "object" && "props" in children) {
    const props = (children as { props?: { children?: ReactNode } }).props;
    return childrenText(props?.children);
  }
  return "";
}

/** A generated document with export actions (FR-15.2), section pinning
 * (R6.6) and, when the previous version is known, a line diff of what
 * regeneration changed (FR-15.3). */
export function DocViewer({ doc, previous }: { doc: ViewedDoc; previous: PreviousDoc | null }) {
  const queryClient = useQueryClient();
  const [view, setView] = useState<"document" | "changes">("document");
  const [copied, setCopied] = useState(false);
  const bodyRef = useRef<HTMLDivElement>(null);

  const togglePin = useMutation({
    mutationFn: async ({ heading, pinned }: { heading: string; pinned: boolean }) => {
      const { error } = await api.POST("/api/v1/documents/{document_id}/pin", {
        params: { path: { document_id: doc.id } },
        body: { heading, pinned },
      });
      if (error) throw error;
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["document", doc.id] });
    },
  });

  const ops = previous ? lineDiff(previous.content_md, doc.content_md) : null;
  const stats = ops ? diffStats(ops) : null;
  const showing = previous && view === "changes" ? "changes" : "document";

  async function copy() {
    try {
      await navigator.clipboard.writeText(doc.content_md);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  }

  return (
    <Card className="p-6">
      <div className="mb-4 flex flex-wrap items-center gap-2 border-b border-white/8 pb-3">
        <h2 className="mr-auto text-sm font-medium text-fg-secondary">
          {doc.title} <Badge>v{doc.version}</Badge>
        </h2>
        {previous && stats && (
          <Button
            variant="ghost"
            className="px-3 py-1 text-xs"
            aria-pressed={showing === "changes"}
            onClick={() => setView(showing === "changes" ? "document" : "changes")}
          >
            {showing === "changes" ? "Show document" : `Changes vs v${previous.version}`}
            {showing !== "changes" && (
              <span className="font-mono">
                <span className="text-success"> +{stats.added}</span>
                <span className="text-danger"> −{stats.removed}</span>
              </span>
            )}
          </Button>
        )}
        <Button variant="ghost" className="px-3 py-1 text-xs" onClick={() => void copy()}>
          {copied ? "Copied" : "Copy Markdown"}
        </Button>
        <Button
          variant="ghost"
          className="px-3 py-1 text-xs"
          onClick={() => downloadText(exportFilename(doc.title, doc.version, "md"), doc.content_md)}
        >
          Download .md
        </Button>
        <Button
          variant="ghost"
          className="px-3 py-1 text-xs"
          title="Opens the print dialog; choose “Save as PDF”"
          onClick={() => printHtml(buildPrintHtml(doc.title, bodyRef.current?.innerHTML ?? ""))}
        >
          Print / PDF
        </Button>
      </div>

      {/* Kept mounted (just hidden) in diff view so printing can read its HTML. */}
      <div ref={bodyRef} hidden={showing !== "document"} className="markdown-body max-w-none">
        <ReactMarkdown
          components={{
            h2: ({ children }) => {
              const heading = childrenText(children);
              const isPinned = doc.pinned_sections.includes(heading);
              return (
                <h2 className="group flex items-center gap-2">
                  {children}
                  <button
                    type="button"
                    data-doc-ui
                    aria-pressed={isPinned}
                    aria-label={isPinned ? `Unpin “${heading}”` : `Pin “${heading}”`}
                    title={
                      isPinned
                        ? "Pinned: regeneration won't overwrite this section"
                        : "Pin so regeneration can't overwrite this section"
                    }
                    disabled={togglePin.isPending}
                    className={`text-sm no-underline transition-opacity ${
                      isPinned ? "opacity-100" : "opacity-30 hover:opacity-70"
                    }`}
                    onClick={() => togglePin.mutate({ heading, pinned: !isPinned })}
                  >
                    {isPinned ? "📌" : "📍"}
                  </button>
                </h2>
              );
            },
          }}
        >
          {doc.content_md}
        </ReactMarkdown>
        <ErrorText>{togglePin.error ? errorMessage(togglePin.error) : null}</ErrorText>
      </div>
      {showing === "changes" && ops && previous && (
        <DiffView ops={ops} label={`Changes since v${previous.version}`} />
      )}
    </Card>
  );
}

function DiffView({ ops, label }: { ops: DiffOp[]; label: string }) {
  const segments = collapseUnchanged(ops);
  const { added, removed } = diffStats(ops);
  if (added === 0 && removed === 0) {
    return <p className="text-sm text-fg-muted">No differences — the regenerated text is identical.</p>;
  }
  return (
    <div role="group" aria-label={label} className="overflow-x-auto rounded-lg bg-base py-2 font-mono text-xs leading-relaxed">
      {segments.map((seg, i) =>
        seg.kind === "gap" ? (
          <div key={i} className="px-3 py-1 text-fg-muted">
            … {seg.count} unchanged line{seg.count === 1 ? "" : "s"}
          </div>
        ) : (
          seg.ops.map((op, j) => (
            <div
              key={`${i}-${j}`}
              className={`flex gap-2 px-3 whitespace-pre-wrap ${
                op.type === "add"
                  ? "bg-success/10 text-success"
                  : op.type === "del"
                    ? "bg-danger/10 text-danger"
                    : "text-fg-secondary"
              }`}
            >
              <span aria-hidden className="w-3 shrink-0 select-none">
                {op.type === "add" ? "+" : op.type === "del" ? "−" : " "}
              </span>
              <span className="sr-only">
                {op.type === "add" ? "Added: " : op.type === "del" ? "Removed: " : ""}
              </span>
              <span className="min-w-0 break-words">{op.text || " "}</span>
            </div>
          ))
        ),
      )}
    </div>
  );
}
