import { describe, expect, it } from "vitest";

import { modalityForTask } from "./task-modality";

describe("modalityForTask", () => {
  it("routes each trainable task to the dataset modality its trainer reads", () => {
    expect(modalityForTask("image_classification")).toBe("image");
    expect(modalityForTask("segmentation")).toBe("image");
    expect(modalityForTask("object_detection")).toBe("image");
    expect(modalityForTask("audio_classification")).toBe("audio");
    expect(modalityForTask("text_classification")).toBe("text");
    expect(modalityForTask("seq2seq")).toBe("tabular");
    expect(modalityForTask("tabular_classification")).toBe("tabular");
    expect(modalityForTask("tabular_regression")).toBe("tabular");
    expect(modalityForTask(undefined)).toBe("tabular");
  });
});
