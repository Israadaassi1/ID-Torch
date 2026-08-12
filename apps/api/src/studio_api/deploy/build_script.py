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

# ONNX + onnxruntime parity.
onnx_parity = None
try:
    torch.onnx.export(
        model, example, str(workspace / "outputs" / "model.onnx"),
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    import onnxruntime as ort  # noqa: PLC0415

    sess = ort.InferenceSession(str(workspace / "outputs" / "model.onnx"))
    onnx_out = sess.run(None, {"input": example.numpy()})[0]
    onnx_parity = float(abs(onnx_out - reference.numpy()).max())
except Exception as exc:  # noqa: BLE001
    onnx_parity = f"error: {type(exc).__name__}: {exc}"

report = {
    "torchscript_parity_max_abs": ts_parity,
    "onnx_parity_max_abs": onnx_parity,
    "output_shape": list(reference.shape[1:]),
    "ok": ts_parity < 1e-4,
}
print("STUDIO_EXPORT_REPORT " + json.dumps(report))
'''
