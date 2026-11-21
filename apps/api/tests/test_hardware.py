"""Hardware detection (FR-6.2): the shared CPU/GPU snapshot used by the
agent's get_hardware_profile tool and project codegen's hardware-
conditioning. Pure — no DB, no subprocess."""

from studio_api.hardware import detect_hardware


def test_reports_a_stable_shape() -> None:
    info = detect_hardware()
    assert set(info) == {"cpu_count", "cuda_available", "gpu_count", "gpu_names"}
    assert isinstance(info["cpu_count"], int) and info["cpu_count"] >= 1
    assert isinstance(info["cuda_available"], bool)
    assert isinstance(info["gpu_count"], int) and info["gpu_count"] >= 0
    assert isinstance(info["gpu_names"], list)


def test_gpu_count_and_names_agree_with_cuda_availability() -> None:
    info = detect_hardware()
    if not info["cuda_available"]:
        assert info["gpu_count"] == 0
        assert info["gpu_names"] == []
    else:
        assert info["gpu_count"] == len(info["gpu_names"])
        assert info["gpu_count"] > 0
