import { describe, expect, it } from "vitest";

import { refLinks } from "./refs";

describe("refLinks", () => {
  it("maps each entity to the section that owns it", () => {
    expect(refLinks("p1", { run_id: "r1" })).toEqual([{ label: "Run", href: "/p/p1/train?run=r1" }]);
    expect(refLinks("p1", { dataset_version_id: "d" })).toEqual([{ label: "Dataset version", href: "/p/p1/data" }]);
    expect(refLinks("p1", { study_id: "s" })).toEqual([{ label: "Tuning study", href: "/p/p1/tune" }]);
    expect(refLinks("p1", { deployment_id: "x" })).toEqual([{ label: "Endpoint", href: "/p/p1/deploy" }]);
    expect(refLinks("p1", { document_id: "x" })).toEqual([{ label: "Document", href: "/p/p1/docs" }]);
  });

  it("opens the exact model, and collapses a model and its new version into one link", () => {
    expect(refLinks("p1", { model_id: "m", model_version_id: "mv" })).toEqual([
      { label: "Model", href: "/p/p1/models?model=m" },
    ]);
    // Order does not matter: the record-level link still wins.
    expect(refLinks("p1", { model_version_id: "mv", model_id: "m" })).toEqual([
      { label: "Model", href: "/p/p1/models?model=m" },
    ]);
  });

  it("falls back to the section when only a version id is known", () => {
    expect(refLinks("p1", { model_version_id: "mv" })).toEqual([{ label: "Model", href: "/p/p1/models" }]);
  });

  it("encodes ids in the query string", () => {
    expect(refLinks("p1", { run_id: "a b&c" })[0].href).toBe("/p/p1/train?run=a%20b%26c");
  });

  it("keeps distinct kinds that share a section, in reported order", () => {
    const links = refLinks("p1", { registry_model_id: "a", registry_version_id: "b", deployment_id: "c" });
    expect(links.map((l) => l.label)).toEqual(["Registry entry", "Endpoint"]);
  });

  it("ignores unknown keys, blank or non-string values, and missing refs", () => {
    expect(refLinks("p1", { mystery_id: "x", run_id: "", model_id: 5 })).toEqual([]);
    expect(refLinks("p1", null)).toEqual([]);
    expect(refLinks("p1", undefined)).toEqual([]);
  });
});
