"""A trial's time and memory budgets (FR-10.1).

Memory is host RAM, not GPU memory, and includes Python and PyTorch (a few
hundred MB before any data). Two figures are taken and the larger one counts:

- from outside, while the trainer is a child of this worker (subprocess mode, on
  Linux and Windows): the peak resident size of its process tree, added up and
  sampled every poll, so what is allocated just before an exit can be missed;
- the trainer's own report (studio_memory.json), its peak as of the last epoch.
  It comes from a process running user code, so it is a claim: it can raise the
  figure, never lower it. In broker mode it is all there is.

Container mode also caps the container's memory at the budget. A trial without a
usable report is not within budget."""

import json
import os
import sys
from pathlib import Path

from studio_api import sandbox_runner
from studio_api.training.environment import MEMORY_FILE


class TrialOverBudget(Exception):
    """The trial used more than the study allows; the message is its reason."""


def claimed_peak_mb(workspace: Path) -> float | None:
    """What the trainer last said its peak was, or None if that is unusable."""
    try:
        raw = sandbox_runner.read_output(workspace, MEMORY_FILE, max_bytes=256)
        peak = json.loads(raw or b"")["peak_mb"]
    except (sandbox_runner.UnsafeWorkspaceFile, ValueError, KeyError, TypeError, RecursionError):
        return None
    # Comparisons are false for NaN.
    if isinstance(peak, int | float) and not isinstance(peak, bool) and 0 < peak < 1e12:
        return float(peak)
    return None


def _tree(pid: int, parents: dict[int, int]) -> list[int]:
    tree = [pid]
    for parent in tree:  # grows as it is read
        tree += [child for child, above in parents.items() if above == parent and child not in tree]
    return tree


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _Entry(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
            ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
            ("parent", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD),
            ("name", wintypes.WCHAR * 260),
        ]

    class _Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in ("peak", "current", "c", "d", "e", "f", "pagefile", "peak_pagefile")
        ]

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _kernel.OpenProcess.restype = wintypes.HANDLE
    _kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    _kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    _kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.c_void_p] * 4
    _kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    _kernel.CloseHandle.argtypes = [wintypes.HANDLE]

    def _parents() -> dict[int, int]:
        snapshot = _kernel.CreateToolhelp32Snapshot(0x2, 0)  # processes
        entry = _Entry(size=ctypes.sizeof(_Entry))
        parents = {}
        more = _kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            parents[entry.pid] = entry.parent
            more = _kernel.Process32NextW(snapshot, ctypes.byref(entry))
        _kernel.CloseHandle(snapshot)
        return parents

    def _usage(pid: int) -> tuple[int, int]:
        """(creation time, peak working set in bytes), zeros if it can't be read."""
        handle = _kernel.OpenProcess(0x1000, False, pid)  # query limited information
        if not handle:
            return 0, 0
        times = [ctypes.c_ulonglong() for _ in range(4)]
        _kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times))
        counters = _Counters(size=ctypes.sizeof(_Counters))
        _kernel.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.size)
        _kernel.CloseHandle(handle)
        return times[0].value, counters.peak

    def tree_memory_mb(pid: int) -> float:
        started = _usage(pid)[0]
        # Windows reuses pids: an older process naming this one as its parent is
        # an orphan of some earlier holder of the number.
        used = [_usage(member) for member in _tree(pid, _parents())]
        return sum(peak for created, peak in used if created >= started) / 2**20

else:

    def tree_memory_mb(pid: int) -> float:
        """0 where there is no /proc to read (macOS)."""
        parents: dict[int, int] = {}
        try:
            names = os.listdir("/proc")
        except OSError:
            return 0.0
        for name in filter(str.isdigit, names):
            try:
                with open(f"/proc/{name}/stat", "rb") as fh:
                    # "pid (comm) state ppid ..."; comm can hold spaces and brackets.
                    parents[int(name)] = int(fh.read().rpartition(b")")[2].split()[1])
            except (OSError, ValueError, IndexError):
                continue  # gone meanwhile
        total = 0.0
        for member in _tree(pid, parents):
            try:
                with open(f"/proc/{member}/status", "rb") as fh:
                    total += next(
                        int(line.split()[1]) / 1024 for line in fh if line.startswith(b"VmHWM:")
                    )
            except (OSError, ValueError, StopIteration):
                continue
        return total
