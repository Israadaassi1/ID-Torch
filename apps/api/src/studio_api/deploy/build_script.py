"""Export + parity-validation script, run as a worker subprocess (FR-13.2).

Loads the trained model (model.py + checkpoint), exports TorchScript and
ONNX, and checks all three agree on a random batch. Writes a JSON report
to stdout's last line. Runs in the same isolated-subprocess seam as the
trainer (docs/08-security.md §3)."""

EXPORT_SCRIPT = '''
import importlib.util
import json
import sys
from pathlib import Path

import torch

workspace = Path(sys.argv[1])
config = json.loads((workspace / "export_config.json").read_text())
input_shape = config["input_shape"]  # e.g. [4], [3, 32, 32], or [seq_len]
vocab_size = config.get("vocab_size")  # set only for token-input (text) models

# Load the model class from the snapshot (entrypoint "model.py:Model").
entry_file, entry_attr = config["entrypoint"].split(":")
spec = importlib.util.spec_from_file_location("usermodel", workspace / entry_file)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model = getattr(module, entry_attr)()

state = torch.load(workspace / "checkpoint.pt", map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()

if vocab_size:
    example = torch.randint(0, vocab_size, (2, *input_shape))
else:
    example = torch.randn(2, *input_shape)
with torch.no_grad():
    reference = model(example)

# TorchScript. check_trace=False: TransformerEncoderLayer's fused inference
# fastpath makes trace()'s own consistency re-run flag a false-positive
# mismatch even though the model is fully deterministic — the explicit
# parity check below (not this) is what actually gates correctness.
scripted = torch.jit.trace(model, example, check_trace=False)
scripted.save(str(workspace / "outputs" / "model.ts"))
with torch.no_grad():
    ts_out = torch.jit.load(str(workspace / "outputs" / "model.ts"))(example)
ts_parity = float(torch.max(torch.abs(ts_out - reference)))

# ONNX + onnxruntime parity. Serving (deploy/inference.py) only ever loads
# the TorchScript artifact — ONNX is solely for the self-host bundle and
# external runtimes (TorchServe, onnxruntime elsewhere) — so a broken ONNX
# export must never fail the whole deployment the way a broken TorchScript
# export does. Instead: verify it, and only ship the file if it passed.
# Previously nothing checked onnx_parity at all, so a file that exported
# but silently computed wrong outputs shipped anyway.
onnx_path = workspace / "outputs" / "model.onnx"
onnx_parity = None
onnx_exported = False
try:
    torch.onnx.export(
        model, example, str(onnx_path),
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        # The default dynamo-based exporter (torch>=2.x) needs the optional
        # `onnxscript` package, which this project does not depend on. The
        # legacy TorchScript-based exporter has been stable for years and
        # needs nothing beyond torch itself.
        dynamo=False,
    )
    onnx_exported = True
    import onnxruntime as ort  # noqa: PLC0415

    sess = ort.InferenceSession(str(onnx_path))
    onnx_out = sess.run(None, {"input": example.numpy()})[0]
    onnx_parity = float(abs(onnx_out - reference.numpy()).max())
except Exception as exc:  # noqa: BLE001
    onnx_parity = f"error: {type(exc).__name__}: {exc}"

onnx_verified = isinstance(onnx_parity, float) and onnx_parity < 1e-4
if onnx_exported and not onnx_verified:
    # A file that exported but didn't pass (or whose correctness couldn't
    # even be measured, e.g. onnxruntime itself failed to load it) must not
    # reach the exports bucket or the self-host bundle — build.py only
    # includes model.onnx when this file actually exists on disk.
    onnx_path.unlink(missing_ok=True)

report = {
    "torchscript_parity_max_abs": ts_parity,
    "onnx_parity_max_abs": onnx_parity,
    "onnx_included": onnx_path.exists(),
    "output_shape": list(reference.shape[1:]),
    "ok": ts_parity < 1e-4,
}
print("STUDIO_EXPORT_REPORT " + json.dumps(report))
'''
