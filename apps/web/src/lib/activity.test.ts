import { describe, expect, it } from "vitest";

import { activityTone, actorLabel, describeEvent, relativeTime } from "./activity";

describe("describeEvent", () => {
  it("describes the events the backend emits", () => {
    expect(describeEvent("project.created", {})).toBe("created the project");
    expect(describeEvent("dataset.created", { name: "Cats" })).toBe("created dataset “Cats”");
    expect(describeEvent("model.created", { name: "CNN", task: "image_classification" })).toBe(
      "created model “CNN”",
    );
    expect(describeEvent("run.created", { name: "run-1" })).toBe("started run “run-1”");
    expect(describeEvent("run.created", { name: "run-1", reproduced_from: "x" })).toBe(
      "reproduced run “run-1”",
    );
    expect(describeEvent("registry.stage_changed", { version: 3, stage: "production" })).toBe(
      "moved v3 to production",
    );
    expect(describeEvent("deployment.created", { slug: "cat-model" })).toBe("created endpoint cat-model");
    expect(describeEvent("document.generated", { kind: "model_card" })).toBe("generated a model card");
    expect(describeEvent("comment.created", { target_type: "registry_version" })).toBe(
      "commented on a registry version",
    );
  });

  it("combines project updates", () => {
    expect(describeEvent("project.updated", { name: "New", archived: true })).toBe(
      "renamed the project to “New” and archived the project",
    );
    expect(describeEvent("project.updated", { archived: false })).toBe("unarchived the project");
    expect(describeEvent("project.updated", {})).toBe("updated the project");
  });

  it("does not repeat the name when the joiner is the actor", () => {
    const memberName = (id: string) => (id === "u2" ? "Bob" : undefined);
    expect(
      describeEvent("member.added", { user_id: "u2", role: "editor" }, { memberName, actorId: "u2" }),
    ).toBe("joined the project as editor");
  });

  it("names the member when someone else added them", () => {
    const memberName = (id: string) => (id === "u2" ? "Bob" : undefined);
    expect(
      describeEvent("member.added", { user_id: "u2", role: "editor" }, { memberName, actorId: "u1" }),
    ).toBe("added Bob as editor");
    expect(
      describeEvent("member.added", { user_id: "u9", role: "viewer" }, { memberName, actorId: "u1" }),
    ).toBe("added a member as viewer");
  });

  it("covers dataset, model version, deployment and tuning details", () => {
    expect(describeEvent("dataset.version_created", { version: 2, splits: true })).toBe(
      "created dataset version v2 with a train/val/test split",
    );
    expect(describeEvent("dataset.version_status", { status: "ready", findings: 4 })).toBe(
      "dataset ready (4 findings)",
    );
    expect(describeEvent("model.version_created", { version: 2, has_ir: false })).toBe(
      "saved model v2 (custom code)",
    );
    expect(describeEvent("deployment.status_changed", { status: "build_failed" })).toBe(
      "endpoint build failed",
    );
    expect(describeEvent("deployment.drift", { severity: "critical" })).toBe("drift check: critical");
    expect(describeEvent("hpo.completed", { best_value: 0.912345 })).toBe(
      "finished a tuning study (best 0.9123)",
    );
    expect(describeEvent("job.status_changed", { kind: "training.run", status: "failed" })).toBe(
      "training.run failed",
    );
  });

  it("falls back to the raw event name and tolerates missing fields", () => {
    expect(describeEvent("something.new", {})).toBe("something.new");
    expect(describeEvent("registry.stage_changed", {})).toBe("moved v? to a new stage");
    expect(describeEvent("dataset.created", {})).toBe("created dataset");
  });

  it("describes a promotion request and its rejection", () => {
    expect(describeEvent("registry.promotion_requested", { version: 3 })).toBe(
      "requested production promotion for v3",
    );
    expect(describeEvent("registry.promotion_rejected", { version: 3 })).toBe(
      "rejected the promotion request for v3",
    );
  });

  it("describes a project settings change, combining both toggles when both changed", () => {
    expect(describeEvent("project.settings_changed", { auto_approve_agent: true })).toBe(
      "turned auto-approve on",
    );
    expect(describeEvent("project.settings_changed", { require_prod_approval: false })).toBe(
      "turned production approval off",
    );
    expect(
      describeEvent("project.settings_changed", {
        auto_approve_agent: true,
        require_prod_approval: false,
      }),
    ).toBe("turned auto-approve on and turned production approval off");
    expect(describeEvent("project.settings_changed", {})).toBe("changed project settings");
  });
});

describe("activityTone", () => {
  it("flags failures and problems, marks successes", () => {
    expect(activityTone("job.status_changed", { status: "failed" })).toBe("danger");
    expect(activityTone("job.status_changed", { status: "succeeded" })).toBe("success");
    expect(activityTone("deployment.status_changed", { status: "build_failed" })).toBe("danger");
    expect(activityTone("deployment.drift", { severity: "warning" })).toBe("warning");
    expect(activityTone("registry.promotion_requested", { version: 3 })).toBe("warning");
    expect(activityTone("project.created", {})).toBe("default");
  });
});

describe("actorLabel", () => {
  const name = (id: string) => (id === "u1" ? "Ada" : undefined);
  it("names users, the AI and the system", () => {
    expect(actorLabel({ actor_type: "user", actor_id: "u1" }, name)).toBe("Ada");
    expect(actorLabel({ actor_type: "user", actor_id: "gone" }, name)).toBe("Someone");
    expect(actorLabel({ actor_type: "agent", actor_id: null }, name)).toBe("AI");
    expect(actorLabel({ actor_type: "system", actor_id: null }, name)).toBe("System");
  });
});

describe("relativeTime", () => {
  const now = Date.parse("2026-09-20T12:00:00Z");
  it("buckets by age", () => {
    expect(relativeTime("2026-09-20T11:59:50Z", now)).toBe("just now");
    expect(relativeTime("2026-09-20T11:55:00Z", now)).toBe("5m ago");
    expect(relativeTime("2026-09-20T09:00:00Z", now)).toBe("3h ago");
    expect(relativeTime("2026-09-18T12:00:00Z", now)).toBe("2d ago");
    expect(relativeTime("2026-08-01T12:00:00Z", now)).toMatch(/Aug/);
  });
  it("never goes negative and tolerates bad input", () => {
    expect(relativeTime("2026-09-20T12:05:00Z", now)).toBe("just now");
    expect(relativeTime("nope", now)).toBe("");
  });
});
