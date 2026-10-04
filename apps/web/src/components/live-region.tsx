"use client";

/** Visually hidden polite live region (NFR-5): screen readers announce the
 * message whenever its text changes, without stealing focus. Keep the element
 * mounted and change only its text, otherwise nothing is announced. */
export function LiveRegion({ message }: { message: string }) {
  return (
    <p role="status" aria-live="polite" aria-atomic="true" className="sr-only">
      {message}
    </p>
  );
}

const RUN_PHRASES: Record<string, string> = {
  queued: "is queued",
  starting: "is starting",
  running: "is running",
  paused: "is paused",
  succeeded: "finished successfully",
  failed: "failed",
  stopped: "was stopped",
};

/** "Run cnn-1 failed." — empty until the run has loaded, so nothing is read on mount. */
export function runStatusMessage(name: string | undefined, status: string | undefined): string {
  if (!name || !status) return "";
  return `Run ${name} ${RUN_PHRASES[status] ?? `is ${status}`}.`;
}

const DATASET_VERSION_PHRASES: Record<string, string> = {
  uploading: "is uploading",
  processing: "is being analyzed",
  ready: "is ready",
  failed: "failed to ingest",
};

/** "This version is ready." — empty until the version has loaded. */
export function datasetVersionMessage(status: string | undefined): string {
  if (!status) return "";
  return `This version ${DATASET_VERSION_PHRASES[status] ?? `is ${status}`}.`;
}
