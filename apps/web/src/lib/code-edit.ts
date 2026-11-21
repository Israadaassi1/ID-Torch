/** Applying an AI code-edit proposal to the editor buffer (R4.9, FR-5.3).
 *
 *  The server proposes replacement text for a line range and writes nothing;
 *  these functions are what turn an accepted proposal back into a file. Pure,
 *  because the arithmetic is the part that can silently corrupt a file: the
 *  range handed to the server and the range spliced over must be the same one,
 *  and the server's own `selection_text` uses the identical 1-based inclusive
 *  convention (see `studio_api/mlmodels/code_edit.py`). */

/** The lines in [startLine, endLine], 1-based and inclusive — Monaco's own
 *  convention, and the mirror of the server's `selection_text`. */
export function selectionOf(source: string, startLine: number, endLine: number): string {
  return source.split("\n").slice(startLine - 1, endLine).join("\n");
}

/** `source` with [startLine, endLine] replaced by `replacement`.
 *
 *  Replacing a range with its own text must reproduce the file byte for byte;
 *  that round-trip property is what the tests pin, since it is the only thing
 *  standing between an off-by-one and a mangled model file. */
export function spliceLines(
  source: string,
  startLine: number,
  endLine: number,
  replacement: string,
): string {
  const lines = source.split("\n");
  return [
    ...lines.slice(0, startLine - 1),
    ...replacement.split("\n"),
    ...lines.slice(endLine),
  ].join("\n");
}

/** Whether the buffer still holds what the proposal was generated against.
 *
 *  The server reads the last *saved* version while the editor may hold unsaved
 *  edits, and the user can keep typing while the request is in flight. Applying
 *  a proposal to a range that has since changed would overwrite work with an
 *  edit that never saw it, so the caller refuses and says so rather than
 *  trusting the line numbers. */
export function selectionMatches(
  source: string,
  startLine: number,
  endLine: number,
  expectedOriginal: string,
): boolean {
  return selectionOf(source, startLine, endLine) === expectedOriginal;
}
