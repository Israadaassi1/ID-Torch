import { describe, expect, it } from "vitest";

import {
  METHOD_LABEL,
  attentionOpacity,
  barPercent,
  methodsFor,
  parseNumberList,
  safePngSrc,
  scalePoints,
  stripDataUriPrefix,
  toModality,
} from "./explain";

describe("methodsFor", () => {
  it("offers only methods the worker accepts per modality", () => {
    expect(methodsFor("tabular")).toEqual([
      "permutation_importance",
      "shap",
      "embedding_projection",
    ]);
    expect(methodsFor("image")).toContain("grad_cam");
    expect(methodsFor("image")).not.toContain("shap");
    expect(methodsFor("text")).toEqual(["attention", "embedding_projection"]);
  });
});

describe("toModality", () => {
  it("matches the worker: no modality yet is tabular", () => {
    expect(toModality("image")).toBe("image");
    expect(toModality("text")).toBe("text");
    expect(toModality("tabular")).toBe("tabular");
    expect(toModality(null)).toBe("tabular");
    expect(toModality(undefined)).toBe("tabular");
  });
  it("keeps audio (inspector only) and marks what the worker can't run at all", () => {
    expect(toModality("audio")).toBe("audio");
    expect(methodsFor("audio")).toEqual([]);
    for (const m of ["video", "mixed"]) expect(toModality(m)).toBe("unsupported");
  });
});

describe("safePngSrc", () => {
  it("accepts worker data URIs", () => {
    expect(safePngSrc("data:image/png;base64,iVBORw0KGgo=")).toBe(
      "data:image/png;base64,iVBORw0KGgo=",
    );
  });
  it("rejects anything else", () => {
    expect(safePngSrc("https://evil.example/x.png")).toBeNull();
    expect(safePngSrc("javascript:alert(1)")).toBeNull();
    expect(safePngSrc("data:image/svg+xml;base64,PHN2Zz4=")).toBeNull();
    expect(safePngSrc(42)).toBeNull();
  });
});

describe("barPercent", () => {
  it("scales by magnitude and floors at 2%", () => {
    expect(barPercent(5, 10)).toBe(50);
    expect(barPercent(-10, 10)).toBe(100);
    expect(barPercent(0, 10)).toBe(2);
    expect(barPercent(1, 0)).toBe(2);
  });
});

describe("attentionOpacity", () => {
  it("normalises to the strongest token", () => {
    expect(attentionOpacity([0.1, 0.2, 0.4])).toEqual([0.25, 0.5, 1]);
  });
  it("is all zero when there is no signal", () => {
    expect(attentionOpacity([0, 0])).toEqual([0, 0]);
    expect(attentionOpacity([])).toEqual([]);
  });
});

describe("scalePoints", () => {
  it("maps into the padded square and flips y", () => {
    const out = scalePoints(
      [
        { x: 0, y: 0, label: "a" },
        { x: 10, y: 10, label: "b" },
      ],
      100,
      10,
    );
    expect(out[0]).toEqual({ cx: 10, cy: 90, label: "a" });
    expect(out[1]).toEqual({ cx: 90, cy: 10, label: "b" });
  });
  it("centres a degenerate axis instead of dividing by zero", () => {
    const [p] = scalePoints([{ x: 3, y: 3, label: "a" }], 100);
    expect(p.cx).toBe(50);
    expect(p.cy).toBe(50);
    expect(scalePoints([], 100)).toEqual([]);
  });
});

describe("parseNumberList", () => {
  it("parses comma/space separated numbers and JSON arrays", () => {
    expect(parseNumberList("1.5, 2, -3")).toEqual([1.5, 2, -3]);
    expect(parseNumberList("[0.1 0.2]")).toEqual([0.1, 0.2]);
  });
  it("rejects empty and non-numeric input", () => {
    expect(parseNumberList("")).toBeNull();
    expect(parseNumberList("1, two")).toBeNull();
  });
});

describe("stripDataUriPrefix", () => {
  it("returns the raw base64 payload", () => {
    expect(stripDataUriPrefix("data:image/png;base64,QUJD")).toBe("QUJD");
    expect(stripDataUriPrefix("QUJD")).toBe("QUJD");
  });
});

describe("Grad-CAM++ (R5.8)", () => {
  it("is offered for images, next to plain Grad-CAM", () => {
    // Mirrors IMAGE_METHODS in studio_api/explain/worker.py: offering a
    // method the worker rejects would surface as a 422 on click.
    expect(methodsFor("image")).toContain("grad_cam_pp");
  });

  it("is not offered for tabular or text models", () => {
    expect(methodsFor("tabular")).not.toContain("grad_cam_pp");
    expect(methodsFor("text")).not.toContain("grad_cam_pp");
  });

  it("has a label distinct from Grad-CAM's", () => {
    expect(METHOD_LABEL.grad_cam_pp).toBe("Grad-CAM++");
    expect(METHOD_LABEL.grad_cam_pp).not.toBe(METHOD_LABEL.grad_cam);
  });
});
