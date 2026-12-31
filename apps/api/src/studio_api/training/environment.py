"""Run provenance (FR-8.1, R2.4): what the trainer actually ran under.

`collect_environment` describes the worker. In container and broker mode the
trainer runs in the sandbox image instead, so it also reports its own Python
version and installed packages (ENVIRONMENT_SOURCE, spliced into every trainer
script). That report comes from a process running user code: it is a claim,
read with a size limit and filtered by `parse_environment`."""

import json
import platform
import re
from typing import Any

ENVIRONMENT_FILE = "studio_environment.json"
MEMORY_FILE = "studio_memory.json"
ENVIRONMENT_MAX_BYTES = 256 * 1024
MAX_PACKAGES = 2000
# ASCII only: also keeps out NUL and lone surrogates, which JSONB refuses.
_PACKAGE_NAME = re.compile(r"[A-Za-z0-9_.-]{1,100}")
_VERSION = re.compile(r"[A-Za-z0-9_.+!-]{1,64}")

# Trainer side; imports nothing from studio_api. Folder names are enough (name
# and version) and far quicker than parsing every package's metadata. The
# workspace (the script's own directory) is left out.
ENVIRONMENT_SOURCE = r'''
def record_environment():
    import os
    import re
    import sys

    installed = re.compile(r"([^-]+)-([^-]+)(-py[^-]*)*\.(dist|egg)-info")
    workspace = os.getcwd()
    packages = {}
    for path in sys.path:
        if not path or os.path.abspath(path) == workspace:
            continue
        try:
            names = os.listdir(path)
        except OSError:
            continue
        for found in filter(None, map(installed.fullmatch, names)):
            packages.setdefault(found[1], found[2])  # the first on the path wins
    try:
        with open("studio_environment.json", "w") as fh:
            json.dump({"python_version": "%d.%d.%d" % sys.version_info[:3],
                       "packages": packages}, fh)
    except OSError:
        pass


if globals().get("CONFIG", {}).get("record_environment"):
    record_environment()


def peak_memory_mb():
    import sys

    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in "abcdefgh"]  # a: peak working set

        counters = Counters(size=ctypes.sizeof(Counters))
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        kernel.K32GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.size)
        return counters.a / 2 ** 20
    try:  # not ru_maxrss, which on Linux carries over from the parent
        with open("/proc/self/status") as fh:
            return next(int(line.split()[1]) / 1024 for line in fh if line.startswith("VmHWM:"))
    except OSError:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20  # macOS: bytes


def report_memory():
    # For a sweep's memory budget.
    if not CONFIG.get("report_memory"):
        return
    try:
        with open("studio_memory.json", "w") as fh:
            json.dump({"peak_mb": peak_memory_mb()}, fh)
    except Exception:  # no figure: the trial counts as over its budget
        pass
'''


def parse_environment(raw: bytes) -> dict[str, Any]:
    """The usable parts of the trainer's report: "python_version" and
    "packages", each only if well formed."""
    try:
        item = json.loads(raw)
    except (ValueError, RecursionError):
        return {}
    if not isinstance(item, dict):
        return {}
    found: dict[str, Any] = {}
    version = item.get("python_version")
    if isinstance(version, str) and _VERSION.fullmatch(version):
        found["python_version"] = version
    packages = item.get("packages")
    if isinstance(packages, dict):
        clean = [
            (name, value)
            for name, value in packages.items()
            if _PACKAGE_NAME.fullmatch(name)
            and isinstance(value, str)
            and _VERSION.fullmatch(value)
        ]
        torch = dict(clean).get("torch")
        if torch:  # over the worker's torch_version, which may differ
            found["torch_version"] = torch
        if clean:
            clean.sort(key=lambda pair: pair[0].lower())
            found["packages"] = dict(clean[:MAX_PACKAGES])
    return found


def collect_environment() -> dict[str, Any]:
    """Best-effort snapshot: python/platform are always present; the torch
    fields degrade gracefully (never raise) if torch isn't importable here,
    e.g. this module runs outside the project's venv."""
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": None,
        "cuda_available": False,
        "device": "cpu",
    }
    try:
        import torch
    except ImportError:
        return info
    info["torch_version"] = torch.__version__
    try:
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover — defensive: a driver issue shouldn't fail the run
        info["cuda_available"] = False
    info["device"] = "cuda" if info["cuda_available"] else "cpu"
    return info
