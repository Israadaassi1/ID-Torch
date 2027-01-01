/** Diagnostics for the model-code editor (R4.9, FR-5.1): the model's real
 * shape and parameter errors, placed on the line that causes them so Monaco
 * can draw them as markers.
 *
 * The errors themselves come from the same browser-side checker the visual
 * builder uses (`@/lib/ir`), so the code tab and the canvas always agree. To
 * put a shape error on a line, the file first has to be read back into an IR:
 * this module mirrors the subset `packages/ir/src/studio_ir/parse.py`
 * recognizes — an `nn.Module` subclass whose `__init__` is a list of
 * `self.<id> = nn.<Type>(...)` assignments and whose `forward` is an
 * `x = self.<id>(x)` chain — line by line, remembering where each layer was
 * declared.
 *
 * Deliberately strict: anything outside that subset produces one `info`
 * diagnostic on the line that broke recognition rather than guessed squiggles
 * elsewhere, because a marker on the wrong line is worse than no marker. The
 * server stays authoritative — it re-validates on save and treats code it
 * can't parse as "custom code", never as an error.
 */

import {
  inferShapes,
  layerDef,
  MERGE_LAYER_TYPES,
  rolesOf,
  structureProblems,
  type ModelIr,
  type ParamValue,
  type Params,
} from "@/lib/ir";

export type DiagnosticSeverity = "error" | "warning" | "info";

/** Monaco's marker geometry (1-based lines and columns, `endColumn`
 * exclusive), kept free of any monaco import so this stays unit-testable. */
export type CodeDiagnostic = {
  message: string;
  severity: DiagnosticSeverity;
  startLineNumber: number;
  startColumn: number;
  endLineNumber: number;
  endColumn: number;
};

type Span = { line: number; startColumn: number; endColumn: number };

type LayerDecl = {
  id: string;
  type: string;
  /** Text between the constructor's parentheses, for narrowing a span. */
  args: string;
  /** The `self.<id>` target — what a "this layer" problem underlines. */
  idSpan: Span;
  /** The `nn.<Type>(...)` call — what a parameter problem underlines. */
  callSpan: Span;
};

export type ModelSourceExtract = {
  klass: { name: string; span: Span } | null;
  inputShape: { dims: number[]; span: Span } | null;
  /** One entry per layer id, in `__init__` order. */
  layers: LayerDecl[];
  /** Second and later assignments to an id already used. */
  duplicates: LayerDecl[];
  forward: { id: string; span: Span }[];
  hasInit: boolean;
  hasForward: boolean;
  /** The first line that falls outside the recognized subset, if any. */
  opaque: (Span & { what: string }) | null;
};

const CLASS_RE = /^class\s+([A-Za-z_]\w*)\s*\(\s*nn\.Module\s*\)\s*:/;
const DEF_RE = /^\s*def\s+([A-Za-z_]\w*)\s*\(/;
/** `nn.<Type>(...)`, or the one class that generated code defines itself. */
const ASSIGN_RE = /^(\s*)self\.([A-Za-z_]\w*)(\s*=\s*)((?:nn\.(?!PretrainedBackbone\b)|(?=PretrainedBackbone\())([A-Za-z_]\w*)\((.*)\))\s*$/;
const FORWARD_CALL_RE = /^(\s*)x(\s*=\s*)(self\.([A-Za-z_]\w*)\(\s*x\s*\))\s*$/;
const RETURN_X_RE = /^\s*return\s+x\s*$/;
const SUPER_RE = /^\s*super\(\)\.__init__\(\)\s*$/;
const DOC_SHAPE_RE = /Input shape:\s*\(([\d,\s]+)\)/;

/** Params `@/lib/ir` deliberately leaves out of its layer catalog but the
 * server accepts, so they must not be reported as unknown: `mode` is a string
 * enum the param editor leaves out, and `batch_first` is this platform's
 * tensor convention (codegen always emits it, the Python parser drops it). */
const EXTRA_PARAMS: Record<string, string[]> = {
  Upsample: ["mode"],
  LSTM: ["batch_first"],
  GRU: ["batch_first"],
  MultiheadAttention: ["batch_first"],
  TransformerEncoderLayer: ["batch_first"],
};

const indentOf = (text: string) => text.length - text.trimStart().length;
const isBlankOrComment = (text: string) => text.trim() === "" || text.trim().startsWith("#");

/** Reads the file into the pieces the diagnostics below need, tracking the
 * position of everything so a problem can be pointed back at its line. */
export function extractModelSource(source: string): ModelSourceExtract {
  const lines = source.split(/\r?\n/);
  const out: ModelSourceExtract = {
    klass: null,
    inputShape: null,
    layers: [],
    duplicates: [],
    forward: [],
    hasInit: false,
    hasForward: false,
    opaque: null,
  };
  const seen = new Set<string>();
  const markOpaque = (line: number, text: string, what: string) => {
    if (!out.opaque) {
      out.opaque = { line, startColumn: indentOf(text) + 1, endColumn: text.length + 1, what };
    }
  };

  let classIndent = -1;
  // The method whose body the current line belongs to, or null between them.
  let method: string | null = null;
  let methodIndent = -1;

  for (let i = 0; i < lines.length; i++) {
    const text = lines[i];
    const line = i + 1;

    if (out.klass === null) {
      const match = CLASS_RE.exec(text);
      if (match) {
        const at = text.indexOf(match[1], "class".length);
        out.klass = {
          name: match[1],
          span: { line, startColumn: at + 1, endColumn: at + match[1].length + 1 },
        };
        classIndent = indentOf(text);
      }
      continue; // Imports and anything before the class are not ours to judge.
    }

    if (isBlankOrComment(text)) continue;
    const indent = indentOf(text);
    if (indent <= classIndent) break; // The class body ended.
    if (method !== null && indent <= methodIndent) method = null;

    // A docstring (or any triple-quoted block) is skipped whole; the class
    // one carries the input-shape contract the server's parser also reads.
    const quote = tripleQuote(text);
    if (quote) {
      const end = closingQuoteLine(lines, i, quote);
      if (out.inputShape === null) readInputShape(lines, i, end, out);
      i = end;
      continue;
    }

    const def = DEF_RE.exec(text);
    if (def) {
      method = def[1];
      methodIndent = indent;
      if (method === "__init__") out.hasInit = true;
      if (method === "forward") out.hasForward = true;
      continue;
    }

    if (method === "__init__") {
      if (SUPER_RE.test(text)) continue;
      const assign = ASSIGN_RE.exec(text);
      if (!assign) {
        markOpaque(line, text, "an `__init__` line that is not `self.<id> = nn.<Type>(...)`");
        continue;
      }
      const idStart = assign[1].length + "self.".length;
      const callStart = idStart + assign[2].length + assign[3].length;
      const decl: LayerDecl = {
        id: assign[2],
        type: assign[5],
        args: assign[6],
        idSpan: { line, startColumn: idStart + 1, endColumn: idStart + assign[2].length + 1 },
        callSpan: { line, startColumn: callStart + 1, endColumn: callStart + assign[4].length + 1 },
      };
      if (seen.has(decl.id)) out.duplicates.push(decl);
      else {
        seen.add(decl.id);
        out.layers.push(decl);
      }
      continue;
    }

    if (method === "forward") {
      if (RETURN_X_RE.test(text)) continue;
      const call = FORWARD_CALL_RE.exec(text);
      if (!call) {
        markOpaque(line, text, "a `forward` line that is not `x = self.<id>(x)`");
        continue;
      }
      const start = call[1].length + "x".length + call[2].length;
      out.forward.push({
        id: call[4],
        span: { line, startColumn: start + 1, endColumn: start + call[3].length + 1 },
      });
      continue;
    }
    // Any other method's body is ignored, exactly as the server's parser does.
  }
  return out;
}

function readInputShape(
  lines: string[],
  from: number,
  to: number,
  out: ModelSourceExtract,
): void {
  for (let j = from; j <= to; j++) {
    const shape = DOC_SHAPE_RE.exec(lines[j]);
    if (!shape) continue;
    const at = lines[j].indexOf(shape[0]);
    out.inputShape = {
      dims: shape[1]
        .split(",")
        .map((d) => Number(d.trim()))
        .filter((d) => Number.isFinite(d)),
      span: { line: j + 1, startColumn: at + 1, endColumn: at + shape[0].length + 1 },
    };
    return;
  }
}

function tripleQuote(text: string): string | null {
  const trimmed = text.trimStart();
  if (trimmed.startsWith('"""')) return '"""';
  if (trimmed.startsWith("'''")) return "'''";
  return null;
}

function closingQuoteLine(lines: string[], start: number, quote: string): number {
  const first = lines[start].trimStart();
  if (first.length > 3 && first.slice(3).includes(quote)) return start;
  for (let j = start + 1; j < lines.length; j++) {
    if (lines[j].includes(quote)) return j;
  }
  return lines.length - 1;
}

// ── Constructor arguments ──────────────────────────────────────────────────

type ArgResult =
  | { ok: true; params: Params; unknown: string[] }
  /** A value this checker doesn't model (a name, an expression, an f-string);
   * the file is then treated as opaque rather than checked against a guess. */
  | { ok: false; reason: string };

/** A marker for a string literal: valid Python, but not an IR param value. */
const STRING = Symbol("string");

export function paramsFromArgs(type: string, args: string): ArgResult {
  const def = layerDef(type);
  const positional = def?.params.map((p) => p.name) ?? [];
  const known = [...positional, ...(EXTRA_PARAMS[type] ?? [])];
  const params: Params = {};
  const unknown: string[] = [];
  let index = 0;
  for (const part of splitArgs(args)) {
    const kw = /^\s*([A-Za-z_]\w*)\s*=([^=].*|)$/.exec(part);
    const name = kw ? kw[1] : positional[index++];
    const raw = kw ? kw[2] : part;
    if (name === undefined) return { ok: false, reason: `too many arguments for \`nn.${type}\`` };
    const value = literal(raw);
    if (value === undefined) return { ok: false, reason: `a non-literal value for \`${name}\`` };
    if (!known.includes(name)) {
      unknown.push(name);
      continue;
    }
    // No shape rule reads a string (see EXTRA_PARAMS) unless it is a choice.
    if (value !== STRING) params[name] = value;
    else if (def?.params.some((p) => p.name === name && p.kind === "choice")) {
      params[name] = raw.trim().slice(1, -1);
    }
  }
  return { ok: true, params, unknown };
}

/** Split on commas that are not inside parens, brackets or quotes. */
export function splitArgs(args: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let quote: string | null = null;
  let current = "";
  for (const ch of args) {
    if (quote) {
      current += ch;
      if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'") quote = ch;
    else if (ch === "(" || ch === "[") depth++;
    else if (ch === ")" || ch === "]") depth--;
    else if (ch === "," && depth === 0) {
      parts.push(current);
      current = "";
      continue;
    }
    current += ch;
  }
  parts.push(current);
  return parts.filter((p) => p.trim() !== "");
}

function literal(raw: string): ParamValue | typeof STRING | undefined {
  const text = raw.trim();
  if (text === "True") return true;
  if (text === "False") return false;
  if (/^-?\d+$/.test(text)) return Number(text);
  if (/^-?\d*\.\d+$/.test(text)) return Number(text);
  if (/^(['"]).*\1$/.test(text)) return STRING;
  const tuple = /^[([](.*)[)\]]$/.exec(text);
  if (tuple) {
    const items = splitArgs(tuple[1]).map((p) => literal(p));
    if (items.length > 0 && items.every((v) => typeof v === "number")) return items as number[];
  }
  return undefined;
}

// ── Diagnostics ────────────────────────────────────────────────────────────

const diag = (span: Span, severity: DiagnosticSeverity, message: string): CodeDiagnostic => ({
  message,
  severity,
  startLineNumber: span.line,
  startColumn: span.startColumn,
  endLineNumber: span.line,
  endColumn: span.endColumn,
});

/** Where a problem with no position of its own goes: the first line, rather
 * than a guessed one. The problems list under the editor says as much. */
const FIRST_LINE: Span = { line: 1, startColumn: 1, endColumn: 2 };

export type DiagnosticsOptions = {
  /** The message the API rejected the last save with, if it did. The server
   * reports whole-file problems (unsafe path, size limit) without a position,
   * so they land on line 1. */
  saveError?: string | null;
};

export function modelCodeDiagnostics(
  source: string,
  options: DiagnosticsOptions = {},
): CodeDiagnostic[] {
  const found: CodeDiagnostic[] = [];
  if (options.saveError) found.push(diag(FIRST_LINE, "error", options.saveError));
  if (source.trim() === "") return found;

  const extract = extractModelSource(source);
  const klass = extract.klass;
  if (klass === null) {
    found.push(
      diag(
        FIRST_LINE,
        "info",
        "No `class …(nn.Module)` here, so this file saves as custom code: no graph, shape report or shape check.",
      ),
    );
    return found;
  }

  for (const dup of extract.duplicates) {
    found.push(
      diag(dup.idSpan, "error", `Duplicate layer \`self.${dup.id}\` — layer ids must be unique.`),
    );
  }

  const declared = new Map(extract.layers.map((l) => [l.id, l]));
  const used = new Set(extract.forward.map((f) => f.id));
  // Only trustworthy when every `forward` line was understood: a body this
  // checker can't read (an LSTM's tuple unpack, say) would otherwise make
  // every layer in it look unused.
  const forwardComplete = extract.hasForward && extract.opaque === null;
  if (forwardComplete) {
    for (const call of extract.forward) {
      if (!declared.has(call.id)) {
        found.push(
          diag(call.span, "error", `\`self.${call.id}\` is never assigned in \`__init__\`.`),
        );
      }
    }
    for (const layer of extract.layers) {
      if (!used.has(layer.id)) {
        found.push(
          diag(
            layer.idSpan,
            "warning",
            `\`self.${layer.id}\` is never used in \`forward\`, so this version saves as custom code.`,
          ),
        );
      }
    }
  }

  // Layer-level problems that stop an IR from being built at all are reported
  // per line; the shape walk below needs every layer to be understood.
  let modelled =
    extract.layers.length > 0 &&
    extract.duplicates.length === 0 &&
    extract.opaque === null &&
    extract.hasInit &&
    extract.hasForward &&
    extract.layers.every((l) => used.has(l.id)) &&
    extract.forward.every((f) => declared.has(f.id));
  const nodes: ModelIr["nodes"] = [];
  for (const layer of extract.layers) {
    // Add/Concat are graph operations, not `nn` modules.
    if (!layerDef(layer.type) || MERGE_LAYER_TYPES.has(layer.type) || layer.type === "Slice") {
      found.push(
        diag(
          layer.callSpan,
          "warning",
          `\`nn.${layer.type}\` is outside the supported layer set, so this version saves as custom code (no graph or shape report).`,
        ),
      );
      modelled = false;
      continue;
    }
    if (rolesOf(layer.type)) {
      // Takes two inputs; only chains are followed here.
      found.push(
        diag(layer.callSpan, "info", `Not checked here: \`nn.${layer.type}\` takes two inputs.`),
      );
      modelled = false;
      continue;
    }
    const parsed = paramsFromArgs(layer.type, layer.args);
    if (!parsed.ok) {
      found.push(
        diag(
          layer.callSpan,
          "info",
          `Not checked here: ${parsed.reason}. The server still validates it on save.`,
        ),
      );
      modelled = false;
      continue;
    }
    for (const name of parsed.unknown) {
      found.push(
        diag(
          kwargSpan(layer, name) ?? layer.callSpan,
          "error",
          `\`nn.${layer.type}\` has no \`${name}\` parameter.`,
        ),
      );
      modelled = false;
    }
    nodes.push({
      id: layer.id,
      type: layer.type,
      params: parsed.params,
      inputs: nodes.length === 0 ? [] : [nodes[nodes.length - 1].id],
    });
  }

  if (extract.opaque) {
    found.push(
      diag(
        extract.opaque,
        "info",
        // The server reads slices and decoder layers back into a graph.
        /\bx\[:|nn\.TransformerDecoderLayer\(/.test(source)
          ? `Not checked here: ${extract.opaque.what}. The server still checks it on save.`
          : `Not checked here: ${extract.opaque.what}. The code still saves and runs — the server keeps it as custom code.`,
      ),
    );
  } else if (!extract.hasInit || !extract.hasForward) {
    found.push(
      diag(
        klass.span,
        "info",
        "A checkable model needs both an `__init__` and a `forward`; without them this saves as custom code.",
      ),
    );
  }
  if (!modelled) return found;

  // The input contract: the class docstring, or — as in the server's parser —
  // a leading Linear, whose in_features pins it.
  const inputShape =
    extract.inputShape?.dims ??
    (nodes[0].type === "Linear" && typeof nodes[0].params.in_features === "number"
      ? [nodes[0].params.in_features]
      : null);
  if (inputShape === null) {
    found.push(
      diag(
        klass.span,
        "warning",
        'Shapes are not checked: add an `"""Input shape: (C, H, W)"""` docstring so the input contract is known (the server needs it too).',
      ),
    );
    return found;
  }

  const ir: ModelIr = {
    name: klass.name,
    input_shape: inputShape,
    nodes,
    output: nodes[nodes.length - 1].id,
  };
  for (const problem of structureProblems(ir)) {
    found.push(diag(locate(problem, extract, klass), "error", problem));
  }
  const shapes = inferShapes(ir);
  if (shapes.error) {
    const layer = declared.get(shapes.error.nodeId);
    const span = layer ? narrow(layer, shapes.error.message) ?? layer.callSpan : FIRST_LINE;
    found.push(diag(span, "error", shapes.error.message));
  }
  return found;
}

/** `structureProblems` returns prose, so its position is recovered from the
 * ids and phrases it names — falling back to the class line, never a guess. */
function locate(
  problem: string,
  extract: ModelSourceExtract,
  klass: NonNullable<ModelSourceExtract["klass"]>,
): Span {
  const quoted = /"([^"]+)"/.exec(problem);
  const prefixed = /^([A-Za-z_]\w*):/.exec(problem);
  const id = quoted?.[1] ?? prefixed?.[1];
  const layer = extract.layers.find((l) => l.id === id);
  if (layer) {
    return (prefixed ? narrow(layer, problem) : null) ?? (quoted ? layer.idSpan : layer.callSpan);
  }
  if (problem.startsWith("Input shape") && extract.inputShape) return extract.inputShape.span;
  return klass.span;
}

/** Underline the single argument a message blames, when it names one. */
function narrow(layer: LayerDecl, message: string): Span | null {
  const names = layerDef(layer.type)?.params.map((p) => p.name) ?? [];
  for (const match of message.matchAll(/\b([a-z_]\w*)\s*=/g)) {
    if (names.includes(match[1])) {
      const span = kwargSpan(layer, match[1]);
      if (span) return span;
    }
  }
  return null;
}

/** The `name=value` span inside a layer's constructor call, if it was written
 * as a keyword argument (a positional one has no name to point at). */
function kwargSpan(layer: LayerDecl, name: string): Span | null {
  const argsStart = layer.callSpan.startColumn - 1 + `nn.${layer.type}(`.length;
  let offset = 0;
  for (const part of splitArgs(layer.args)) {
    const at = layer.args.indexOf(part, offset);
    offset = at + part.length;
    const kw = new RegExp(`^(\\s*)${name}\\s*=`).exec(part);
    if (!kw) continue;
    const start = argsStart + at + kw[1].length;
    return {
      line: layer.callSpan.line,
      startColumn: start + 1,
      endColumn: start + part.trim().length + 1,
    };
  }
  return null;
}

/** The layer type declared on a given 1-based line, or null.
 *
 *  Powers the editor's "Explain <Type>" action (R4.9, FR-5.1), which reuses
 *  the curated layer explainers (`/layer-explainers/{layer_type}`, FR-17.1)
 *  the visual builder already shows rather than asking an LLM to describe a
 *  `Conv2d` afresh on every click — the content is static and server-cached,
 *  so this costs nothing per use and reads identically in both views.
 *
 *  Matches on the constructor's own line (`callSpan`), not the declaration's
 *  whole extent, so a cursor parked on a blank line or inside `forward`
 *  offers nothing rather than guessing at the nearest layer above. */
export function layerTypeAtLine(source: string, line: number): string | null {
  const { layers, duplicates } = extractModelSource(source);
  for (const layer of [...layers, ...duplicates]) {
    if (layer.callSpan.line === line) return layer.type;
  }
  return null;
}
