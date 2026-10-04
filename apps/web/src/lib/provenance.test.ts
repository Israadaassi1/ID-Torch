import { describe, expect, it } from "vitest";

import { formatEnvironment, shortCodeHash } from "./provenance";

describe("formatEnvironment", () => {
  it("formats a full snapshot in a fixed, readable order", () => {
    expect(
      formatEnvironment({
        python_version: "3.11.9",
        torch_version: "2.4.1+cu121",
        cuda_available: true,
        device: "cuda",
        platform: "Linux-6.5-x86_64",
      }),
    ).toEqual(["Python 3.11.9", "PyTorch 2.4.1+cu121", "GPU (CUDA)", "Linux-6.5-x86_64"]);
  });

  it("degrades to just Python + platform + CPU when torch wasn't importable", () => {
    expect(
      formatEnvironment({
        python_version: "3.11.9",
        torch_version: null,
        cuda_available: false,
        device: "cpu",
        platform: "Linux-6.5-x86_64",
      }),
    ).toEqual(["Python 3.11.9", "CPU", "Linux-6.5-x86_64"]);
  });

  it("is empty for a run that predates provenance capture (null/undefined)", () => {
    expect(formatEnvironment(null)).toEqual([]);
    expect(formatEnvironment(undefined)).toEqual([]);
  });

  it("ignores unexpected value types instead of printing them", () => {
    expect(formatEnvironment({ python_version: 3.11, device: 7 })).toEqual([]);
  });

  it("passes an unrecognized device string through as-is", () => {
    expect(formatEnvironment({ device: "mps" })).toEqual(["mps"]);
  });
});

describe("shortCodeHash", () => {
  it("shortens a full sha256 hex digest to a git-style short form", () => {
    expect(shortCodeHash("a1b2c3d4e5f678901234567890abcdef1234567890abcdef1234567890abcd")).toBe(
      "a1b2c3d4e5f6",
    );
  });

  it("leaves a short hash unchanged", () => {
    expect(shortCodeHash("abc123")).toBe("abc123");
  });

  it("is null for a run that predates provenance capture", () => {
    expect(shortCodeHash(null)).toBeNull();
    expect(shortCodeHash(undefined)).toBeNull();
    expect(shortCodeHash("")).toBeNull();
  });
});
