import { describe, expect, it } from "vitest";

import {
  extractModelSource,
  layerTypeAtLine,
  modelCodeDiagnostics,
  paramsFromArgs,
  splitArgs,
  type CodeDiagnostic,
} from "@/lib/code-diagnostics";

/** What a marker actually underlines — the real assertion for "is the
 * position right?", since a line number alone can be right by accident. */
function underlined(source: string, d: CodeDiagnostic): string {
  const line = source.split("\n")[d.startLineNumber - 1];
  expect(d.endLineNumber).toBe(d.startLineNumber);
  return line.slice(d.startColumn - 1, d.endColumn - 1);
}

/** The shape codegen produces, which is also the shape the parser accepts. */
const CNN = `import torch
from torch import nn


class Net(nn.Module):
    """Input shape: (3, 32, 32) (batch dimension excluded)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        self.flat = nn.Flatten(start_dim=1)
        self.fc1 = nn.Linear(in_features=2048, out_features=10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.flat(x)
        x = self.fc1(x)
        return x
`;

describe("extractModelSource", () => {
  it("reads the class, the docstring shape, the layers and the forward chain", () => {
    const e = extractModelSource(CNN);
    expect(e.klass?.name).toBe("Net");
    expect(e.inputShape?.dims).toEqual([3, 32, 32]);
    expect(e.layers.map((l) => [l.id, l.type])).toEqual([
      ["conv1", "Conv2d"],
      ["relu1", "ReLU"],
      ["pool1", "MaxPool2d"],
      ["flat", "Flatten"],
      ["fc1", "Linear"],
    ]);
    expect(e.forward.map((f) => f.id)).toEqual(["conv1", "relu1", "pool1", "flat", "fc1"]);
    expect(e.hasInit && e.hasForward).toBe(true);
    expect(e.opaque).toBeNull();
  });

  it("ignores imports, comments and other methods", () => {
    const e = extractModelSource(
      CNN.replace(
        "    def forward",
        "    def helper(self) -> int:\n        return 7\n\n    # a note\n    def forward",
      ),
    );
    expect(e.opaque).toBeNull();
    expect(e.layers).toHaveLength(5);
  });

  it("tolerates CRLF line endings", () => {
    const e = extractModelSource(CNN.replaceAll("\n", "\r\n"));
    expect(e.layers.map((l) => l.id)).toEqual(["conv1", "relu1", "pool1", "flat", "fc1"]);
    expect(e.inputShape?.dims).toEqual([3, 32, 32]);
  });
});

describe("modelCodeDiagnostics", () => {
  it("reports nothing for a consistent model", () => {
    expect(modelCodeDiagnostics(CNN)).toEqual([]);
  });

  it("reports nothing for an empty buffer", () => {
    expect(modelCodeDiagnostics("")).toEqual([]);
  });

  it("underlines the mismatched argument of a shape error", () => {
    const source = CNN.replace("in_features=2048", "in_features=64");
    const [problem, ...rest] = modelCodeDiagnostics(source);
    expect(rest).toEqual([]);
    expect(problem.severity).toBe("error");
    expect(problem.message).toContain("fc1: Linear in_features=64");
    expect(problem.startLineNumber).toBe(14);
    expect(underlined(source, problem)).toBe("in_features=64");
  });

  it("underlines the whole constructor when the message blames no argument", () => {
    // Flattening before the conv leaves Conv2d a 1-D input.
    const source = CNN.replace(
      "        self.conv1 = nn.Conv2d",
      "        self.flat0 = nn.Flatten(start_dim=1)\n        self.conv1 = nn.Conv2d",
    ).replace("        x = self.conv1(x)", "        x = self.flat0(x)\n        x = self.conv1(x)");
    const [problem] = modelCodeDiagnostics(source);
    expect(problem.message).toContain("conv1: Conv2d expects (C, H, W)");
    expect(underlined(source, problem)).toBe(
      "nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1)",
    );
  });

  it("flags a missing required parameter on the layer that misses it", () => {
    const source = CNN.replace("nn.Linear(in_features=2048, ", "nn.Linear(");
    const problems = modelCodeDiagnostics(source);
    expect(problems.map((p) => p.message)).toContain("fc1: in_features is required.");
    const problem = problems.find((p) => p.message.startsWith("fc1:"))!;
    expect(underlined(source, problem)).toBe("nn.Linear(out_features=10)");
  });

  it("flags a parameter the layer does not have, underlining just that argument", () => {
    const source = CNN.replace("kernel_size=2", "kernel_size=2, dilation=2");
    const [problem, ...rest] = modelCodeDiagnostics(source);
    expect(rest).toEqual([]);
    expect(problem.severity).toBe("error");
    expect(problem.message).toBe("`nn.MaxPool2d` has no `dilation` parameter.");
    expect(underlined(source, problem)).toBe("dilation=2");
  });

  it("treats nn.Add as unsupported: Add is a graph operation, not a module", () => {
    const source = CNN.replace("nn.ReLU()", "nn.Add()");
    expect(modelCodeDiagnostics(source).map((d) => d.message).join()).toContain(
      "`nn.Add` is outside the supported layer set",
    );
  });

  it("warns about a layer outside the supported set instead of erroring", () => {
    const source = CNN.replace("nn.ReLU()", "nn.Mish()");
    const [problem, ...rest] = modelCodeDiagnostics(source);
    expect(rest).toEqual([]);
    expect(problem.severity).toBe("warning");
    expect(problem.message).toContain("`nn.Mish` is outside the supported layer set");
    expect(underlined(source, problem)).toBe("nn.Mish()");
  });

  it("stays quiet about shapes when a line is outside the readable subset", () => {
    // A hand-written model: the extra attribute and the functional call in
    // forward both put the file outside the subset, so no shape claim is made.
    const source = CNN.replace(
      "        self.conv1 = nn.Conv2d",
      "        self.scale = 2.0\n        self.conv1 = nn.Conv2d",
    ).replace("in_features=2048", "in_features=64");
    const problems = modelCodeDiagnostics(source);
    expect(problems).toHaveLength(1);
    expect(problems[0].severity).toBe("info");
    expect(problems[0].startLineNumber).toBe(10);
    expect(underlined(source, problems[0]).trim()).toBe("self.scale = 2.0");
    expect(problems.some((p) => p.message.includes("in_features"))).toBe(false);
  });

  it("does not claim layers are unused when it cannot read the forward body", () => {
    const source = CNN.replace("        x = self.pool1(x)", "        x = self.pool1(x) * 1.0");
    const problems = modelCodeDiagnostics(source);
    expect(problems.every((p) => !p.message.includes("never used"))).toBe(true);
    expect(problems.filter((p) => p.severity === "info")).toHaveLength(1);
  });

  it("flags a layer that forward never uses, and a call to a layer that is not declared", () => {
    const source = CNN.replace("        x = self.relu1(x)", "        x = self.relu2(x)");
    const problems = modelCodeDiagnostics(source);
    const undeclared = problems.find((p) => p.message.includes("never assigned"))!;
    expect(undeclared.severity).toBe("error");
    expect(underlined(source, undeclared)).toBe("self.relu2(x)");
    const unused = problems.find((p) => p.message.includes("never used"))!;
    expect(unused.severity).toBe("warning");
    expect(underlined(source, unused)).toBe("relu1");
  });

  it("flags a duplicate layer id", () => {
    const source = CNN.replace("self.relu1 = nn.ReLU()", "self.conv1 = nn.ReLU()");
    const problem = modelCodeDiagnostics(source).find((p) => p.message.includes("Duplicate"))!;
    expect(problem.severity).toBe("error");
    expect(problem.startLineNumber).toBe(11);
    expect(underlined(source, problem)).toBe("conv1");
  });

  it("asks for the input-shape docstring when the shape cannot be known", () => {
    const source = CNN.replace(
      '    """Input shape: (3, 32, 32) (batch dimension excluded)."""\n\n',
      "",
    );
    const [problem, ...rest] = modelCodeDiagnostics(source);
    expect(rest).toEqual([]);
    expect(problem.severity).toBe("warning");
    expect(problem.message).toContain("Input shape");
    expect(underlined(source, problem)).toBe("Net");
  });

  it("reads the input shape from a leading Linear, as the server's parser does", () => {
    const mlp = `import torch
from torch import nn


class Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features=20, out_features=4)
        self.out = nn.Linear(in_features=5, out_features=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.out(x)
        return x
`;
    const [problem, ...rest] = modelCodeDiagnostics(mlp);
    expect(rest).toEqual([]);
    expect(problem.message).toContain("out: Linear in_features=5");
    expect(underlined(mlp, problem)).toBe("in_features=5");
  });

  it("explains, on line 1, a file with no nn.Module class", () => {
    const [problem, ...rest] = modelCodeDiagnostics("print('hello')\n");
    expect(rest).toEqual([]);
    expect(problem.severity).toBe("info");
    expect(problem.startLineNumber).toBe(1);
    expect(problem.message).toContain("custom code");
  });

  it("puts the API's own rejection on line 1, since it carries no position", () => {
    const [problem] = modelCodeDiagnostics(CNN, { saveError: "File 'model.py' exceeds 512 KiB." });
    expect(problem).toMatchObject({
      severity: "error",
      message: "File 'model.py' exceeds 512 KiB.",
      startLineNumber: 1,
      startColumn: 1,
    });
  });

  it("keeps positions right when the buffer uses CRLF", () => {
    const source = CNN.replace("in_features=2048", "in_features=64").replaceAll("\n", "\r\n");
    const [problem] = modelCodeDiagnostics(source);
    expect(problem.startLineNumber).toBe(14);
    const line = source.split("\r\n")[13];
    expect(line.slice(problem.startColumn - 1, problem.endColumn - 1)).toBe("in_features=64");
  });
});

describe("constructor arguments", () => {
  it("splits only on top-level commas", () => {
    expect(splitArgs("kernel_size=(3, 3), stride=2")).toEqual([
      "kernel_size=(3, 3)",
      " stride=2",
    ]);
    expect(splitArgs("")).toEqual([]);
  });

  it("maps positional arguments onto the layer's parameter order", () => {
    expect(paramsFromArgs("Linear", "64, 10")).toEqual({
      ok: true,
      params: { in_features: 64, out_features: 10 },
      unknown: [],
    });
  });

  it("reads tuples, floats and booleans", () => {
    expect(paramsFromArgs("Conv2d", "3, 8, kernel_size=(3, 5), bias=False")).toEqual({
      ok: true,
      params: { in_channels: 3, out_channels: 8, kernel_size: [3, 5], bias: false },
      unknown: [],
    });
    expect(paramsFromArgs("Dropout", "p=0.25")).toEqual({
      ok: true,
      params: { p: 0.25 },
      unknown: [],
    });
  });

  it("accepts the string params the IR catalog leaves out", () => {
    // `mode` is valid server-side; it simply has no editable kind here.
    expect(paramsFromArgs("Upsample", "scale_factor=2, mode='nearest'")).toEqual({
      ok: true,
      params: { scale_factor: 2 },
      unknown: [],
    });
  });

  it("keeps a string that is a choice", () => {
    expect(paramsFromArgs("PretrainedBackbone", "name='resnet18', trainable=False")).toEqual({
      ok: true,
      params: { name: "resnet18", trainable: false },
      unknown: [],
    });
  });

  it("gives up on a value it cannot read rather than guessing one", () => {
    expect(paramsFromArgs("Linear", "in_features=num_features, out_features=2")).toEqual({
      ok: false,
      reason: "a non-literal value for `in_features`",
    });
  });
});

describe("layerTypeAtLine", () => {
  const SOURCE = [
    "import torch.nn as nn",
    "",
    "",
    "class Net(nn.Module):",
    "    def __init__(self):",
    "        super().__init__()",
    "        self.conv = nn.Conv2d(3, 16, kernel_size=3)",
    "        self.head = nn.Linear(16, 2)",
    "",
    "    def forward(self, x):",
    "        x = self.conv(x)",
    "        x = self.head(x)",
    "        return x",
  ].join("\n");

  it("finds the layer declared on that line", () => {
    expect(layerTypeAtLine(SOURCE, 7)).toBe("Conv2d");
    expect(layerTypeAtLine(SOURCE, 8)).toBe("Linear");
  });

  it("offers nothing for lines that declare no layer", () => {
    // A cursor on a blank line, the class line, or inside forward must not
    // guess at the nearest layer above it.
    for (const line of [1, 2, 4, 5, 6, 9, 10, 11, 12, 13]) {
      expect(layerTypeAtLine(SOURCE, line), `line ${line}`).toBeNull();
    }
  });

  it("is out-of-range safe", () => {
    expect(layerTypeAtLine(SOURCE, 0)).toBeNull();
    expect(layerTypeAtLine(SOURCE, 999)).toBeNull();
    expect(layerTypeAtLine("", 1)).toBeNull();
  });
});

describe("Slice and the decoder layer", () => {
  it("treats nn.Slice as unsupported: Slice is a tensor op, not a module", () => {
    const source = CNN.replace("nn.ReLU()", "nn.Slice(0, 0, 1)");
    expect(modelCodeDiagnostics(source).map((d) => d.message).join()).toContain(
      "`nn.Slice` is outside the supported layer set",
    );
  });

  it("does not call nn.TransformerDecoderLayer unsupported, nor the file custom code", () => {
    const source = CNN.replace("nn.ReLU()", "nn.TransformerDecoderLayer(d_model=8, nhead=2)").replace(
      "x = self.conv1(x)",
      "x = x[:, 0:3]",
    );
    const messages = modelCodeDiagnostics(source).map((d) => d.message).join();
    expect(messages).not.toContain("outside the supported layer set");
    expect(messages).not.toContain("custom code.");
    expect(messages).toContain("takes two inputs");
  });
});

describe("a pretrained backbone", () => {
  // As studio_ir renders it: the class follows the model.
  const source = (shape: string, call = "PretrainedBackbone(name='resnet18', trainable=False)") => `import torch
from torch import nn
from torchvision import models


class Net(nn.Module):
    """Input shape: ${shape} (batch dimension excluded)."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = ${call}
        self.gap = nn.AdaptiveAvgPool2d(output_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.gap(x)
        return x


class PretrainedBackbone(nn.Module):
    def __init__(self, name: str, trainable: bool) -> None:
        super().__init__()
        self.name = name
`;

  it("is checked like any other layer", () => {
    expect(modelCodeDiagnostics(source("(3, 224, 224)"))).toEqual([]);
    const [problem] = modelCodeDiagnostics(source("(3, 32, 32)"));
    expect(problem.message).toBe("backbone: PretrainedBackbone needs images of at least 64 x 64, got 32 x 32.");
    expect(problem.severity).toBe("error");
  });

  it("is not a torch layer", () => {
    const found = modelCodeDiagnostics(source("(3, 224, 224)", "nn.PretrainedBackbone(name='resnet18', trainable=False)"));
    expect(found[0].message).toContain("Not checked here");
  });
});
