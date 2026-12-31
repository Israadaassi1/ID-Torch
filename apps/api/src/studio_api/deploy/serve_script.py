"""The process that holds one endpoint's model (`deploy/inference.py`), run in
the sandbox seam: model.ts was written by user code and is not to be trusted.

JSON lines: a ready line, then one reply per request on stdin. It imports
nothing from the platform."""

SERVE_SCRIPT = r'''
import faulthandler
import json
import math
import os
import queue
import sys
import threading

# Replies go to a private copy of stdout; whatever else prints goes to stderr.
replies = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
# Requests arrive on a private copy of stdin too. On Windows a DLL that loads
# (torch) hangs while a thread is blocked reading handle 0.
incoming = os.fdopen(os.dup(0), "rb")
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)

# Seconds. The API kills this process at its own limits; these end a model that
# loops after the API is gone. faulthandler needs neither signals nor the GIL.
load_limit, predict_limit = float(sys.argv[1]), float(sys.argv[2])
reply_limit = int(sys.argv[3])  # bytes: the API reads no longer a line than this
faulthandler.dump_traceback_later(load_limit, exit=True)

requests = queue.Queue(1)


def read():
    for line in incoming:
        requests.put(line)
    os._exit(0)  # the API is done with this server, or gone


threading.Thread(target=read, daemon=True).start()


def send(reply):
    line = json.dumps(reply).encode() + b"\n"
    if len(line) > reply_limit and "id" in reply:
        line = json.dumps({"id": reply["id"], "too_large": True}).encode() + b"\n"
    replies.write(line)
    replies.flush()


import torch

module = torch.jit.load("model.ts", map_location="cpu")
module.eval()
# The vocabulary size, for the token-id check: with several embeddings the
# largest, so that an id beyond it is certainly wrong.
sizes = [
    m.weight.shape[0]
    for m in module.modules()
    if getattr(m, "original_name", None) == "Embedding"
]
faulthandler.cancel_dump_traceback_later()
send({"ready": True, "vocab_size": max(sizes, default=None)})

while True:
    request = json.loads(requests.get())
    faulthandler.dump_traceback_later(predict_limit, exit=True)
    stage = "forward"
    try:
        dtype = torch.long if request["dtype"] == "long" else torch.float32
        # Ids are read as floats first: casting NaN to long gives garbage.
        tensor = torch.tensor(
            request["inputs"], dtype=torch.float64 if dtype == torch.long else dtype
        ).to(dtype)
        if tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)  # single sample -> batch of 1
        with torch.no_grad():
            output = module(tensor)
        stage = "output"
        if not torch.isfinite(output).all():
            reply = {"non_finite": True}
        # Checked before tolist(): each value takes 4 bytes or more, twice over.
        # The leading sizes count too, as an empty tensor still has its lists.
        elif max(output.numel(), math.prod(output.shape[:-1])) > reply_limit // 8:
            reply = {"too_large": True}
        elif output.dim() >= 4:
            # A mask or a detection grid: an argmax along the last axis would
            # run across the picture and mean nothing.
            reply = {"output": output.tolist(), "argmax": None, "probabilities": None}
        else:
            probs = torch.softmax(output, dim=-1) if output.dim() >= 2 else output
            reply = {
                "output": output.tolist(),
                "argmax": torch.argmax(output, dim=-1).tolist() if output.dim() >= 2 else None,
                "probabilities": probs.tolist(),
            }
        send({"id": request["id"], **reply})
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[-2000:]  # the cause is last
        send({"id": request["id"], "failed": stage, "error": error})
    faulthandler.cancel_dump_traceback_later()
'''
