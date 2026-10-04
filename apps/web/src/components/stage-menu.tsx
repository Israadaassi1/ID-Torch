"use client";

import { stageActions, type Stage, type StageVersion } from "@/lib/registry";

/** Stage changes for one registry version, including rollback. Actions that
 * demote another version or unlabel production ask for confirmation first. */
export function StageMenu({
  version,
  siblings,
  disabled,
  onStage,
}: {
  version: StageVersion;
  siblings: readonly StageVersion[];
  disabled?: boolean;
  onStage: (stage: Stage) => void;
}) {
  const actions = stageActions(version, siblings);
  return (
    <select
      aria-label={`Change stage of v${version.version}`}
      className="rounded border border-white/10 bg-elevated px-1.5 py-0.5 text-xs text-success disabled:opacity-40"
      value=""
      disabled={disabled}
      onChange={(e) => {
        const action = actions.find((a) => a.stage === e.target.value);
        if (!action) return;
        if (action.confirm && !window.confirm(action.confirm)) return;
        onStage(action.stage);
      }}
    >
      <option value="" disabled>
        Stage…
      </option>
      {actions.map((a) => (
        <option key={a.stage} value={a.stage}>
          {a.label}
        </option>
      ))}
    </select>
  );
}
