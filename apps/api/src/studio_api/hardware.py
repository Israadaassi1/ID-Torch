"""Compute-hardware detection (CPU/GPU) — shared by the agent's
get_hardware_profile tool and project codegen's hardware-conditioning
(FR-6.2), so both read the same real numbers rather than two copies
that could drift."""

import os
from typing import Any


def detect_hardware() -> dict[str, Any]:
    import torch

    cuda_available = torch.cuda.is_available()
    device_count = torch.cuda.device_count() if cuda_available else 0
    devices = [torch.cuda.get_device_name(i) for i in range(device_count)]
    return {
        "cpu_count": os.cpu_count() or 1,
        "cuda_available": cuda_available,
        "gpu_count": device_count,
        "gpu_names": devices,
    }
