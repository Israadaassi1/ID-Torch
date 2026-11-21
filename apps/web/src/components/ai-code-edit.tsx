"use client";

import { DiffEditor } from "@monaco-editor/react";
import { useMutation } from "@tanstack/react-query";
import { useState } from "react";

import { LiveRegion } from "@/components/live-region";
import { Button, ErrorText, Input } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { selectionMatches, spliceLines } from "@/lib/code-edit";

/** Natural-language edits to the selected lines, with a diff preview (R4.9,
 *  FR-5.3).
 *
 *  The server proposes and never writes, so nothing here applies anything until
 *  the user accepts: the flow is instruct → preview the diff → apply into the
 *  buffer → save as a new version through the editor's existing Save button.
 *  That keeps AI-authored code behind the same review step as every other
 *  AI-authored change in this app. */
export function AiCodeEdit({
  modelId,
  path,
  source,
  selection,
  onApply,
}: {
  modelId: string;
  path: string;
  source: string;
  /** The editor's current selection, 1-based inclusive, or null if none. */
  selection: { startLine: number; endLine: number } | null;
  onApply: (nextSource: string) => void;
}) {
  const [instruction, setInstruction] = useState("");
  const [announce, setAnnounce] = useState("");
  const [driftError, setDriftError] = useState<string | null>(null);

  const propose = useMutation({
    mutationFn: async () => {
      if (!selection) throw new Error("Select the lines to edit first.");
      const { data, error } = await api.POST("/api/v1/models/{model_id}/code/edit", {
        params: { path: { model_id: modelId } },
        body: {
          path,
          start_line: selection.startLine,
          end_line: selection.endLine,
          instruction,
        },
      });
      if (error) throw error;
      // Captured with the proposal: the selection can move while the user
      // reads the diff, and applying it then would overwrite the wrong lines.
      return { ...data, startLine: selection.startLine, endLine: selection.endLine };
    },
    onSuccess: (result) => {
      setDriftError(null);
      setAnnounce(`Edit proposed for lines ${result.startLine}–${result.endLine}.`);
    },
    onError: () => setAnnounce("Could not propose an edit."),
  });

  const proposal = propose.data;

  function apply() {
    if (!proposal) return;
    // The server read the last saved version; the buffer may have moved on,
    // and the user may have typed while the request was in flight.
    if (!selectionMatches(source, proposal.startLine, proposal.endLine, proposal.original)) {
      setDriftError(
        `Lines ${proposal.startLine}–${proposal.endLine} have changed since this was ` +
          "proposed, so applying it would overwrite that edit. Re-run it on the new selection.",
      );
      setAnnounce("Proposal is out of date and was not applied.");
      return;
    }
    onApply(spliceLines(source, proposal.startLine, proposal.endLine, proposal.replacement));
    propose.reset();
    setInstruction("");
    setAnnounce("Proposed edit applied to the editor. Save to create a new version.");
  }

  return (
    <div className="border-t border-white/8 px-4 py-2">
      <LiveRegion message={announce} />
      <div className="flex flex-wrap items-center gap-2">
        <label className="text-xs text-fg-secondary" htmlFor="ai-edit-instruction">
          Edit with AI
        </label>
        <Input
          id="ai-edit-instruction"
          className="min-w-56 flex-1"
          placeholder={
            selection
              ? `e.g. "use 32 filters" (lines ${selection.startLine}–${selection.endLine})`
              : "Select the lines to edit first"
          }
          value={instruction}
          onChange={(e) => setInstruction(e.target.value)}
          disabled={!selection || propose.isPending}
        />
        <Button
          onClick={() => propose.mutate()}
          disabled={!selection || !instruction.trim() || propose.isPending}
        >
          {propose.isPending ? "Proposing…" : "Propose edit"}
        </Button>
      </div>

      <ErrorText>{propose.error ? errorMessage(propose.error) : null}</ErrorText>
      <ErrorText>{driftError}</ErrorText>

      {proposal && (
        <div className="mt-2 flex flex-col gap-2">
          <p className="text-xs text-fg-secondary">{proposal.explanation}</p>
          {/* Side-by-side rather than inline: these are small ranges, and the
              point of the preview is seeing precisely what would change. */}
          <div className="overflow-hidden rounded-lg border border-white/8">
            <DiffEditor
              height="200px"
              language="python"
              theme="vs-dark"
              original={proposal.original}
              modified={proposal.replacement}
              options={{
                readOnly: true,
                renderSideBySide: true,
                minimap: { enabled: false },
                fontSize: 12,
                scrollBeyondLastLine: false,
                fontFamily: "var(--font-jetbrains), monospace",
              }}
            />
          </div>
          <div className="flex gap-2">
            <Button onClick={apply}>Apply to editor</Button>
            <Button
              variant="ghost"
              onClick={() => {
                propose.reset();
                setDriftError(null);
                setAnnounce("Proposed edit discarded.");
              }}
            >
              Discard
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
