import { errorMessage } from "@/lib/api/client";

/** The run page's pause / resume / stop controls (R8.1, NFR-5).
 *
 *  Each control throws on a rejected call, so react-query holds the reason in
 *  its `.error` — but until this existed nothing rendered any of them, and a
 *  refused control was completely silent: no message, no announcement, the
 *  button simply did nothing. The common case is a 409, where the run's real
 *  status moved on (it finished, or another tab already stopped it) between
 *  the page's last poll and the click.
 *
 *  Which control failed matters as much as why, so the message names it: a
 *  bare "Conflict." leaves the user guessing whether they stopped the run.
 *  Kept here rather than inline so it can be unit-tested without the page. */

const CONTROL_VERBS = {
  stop: "stop",
  pause: "pause",
  resume: "resume",
} as const;

export type RunControl = keyof typeof CONTROL_VERBS;

/** The first control error present, as a sentence, or null when none failed.
 *
 *  First-wins is correct rather than lazy: the buttons are mutually exclusive
 *  on run status (a running run has no Resume, a paused one has no Pause), so
 *  at most one control is realistically in flight at a time. The order below
 *  is the order the controls appear in the UI. */
export function runControlError(errors: Partial<Record<RunControl, unknown>>): string | null {
  for (const control of ["resume", "pause", "stop"] as const) {
    const err = errors[control];
    if (err) return `Could not ${CONTROL_VERBS[control]} this run: ${errorMessage(err)}`;
  }
  return null;
}
