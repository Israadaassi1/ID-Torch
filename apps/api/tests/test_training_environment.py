"""Run provenance (FR-8.1, R2.4): the environment snapshot the trainer
records at run start. Pure — no DB, no subprocess."""

import sys

import pytest

from studio_api.training.environment import collect_environment


def test_always_reports_python_and_platform() -> None:
    info = collect_environment()
    assert info["python_version"] == ".".join(map(str, sys.version_info[:3]))
    assert isinstance(info["platform"], str) and info["platform"]


def test_shape_is_stable_regardless_of_whether_torch_is_importable() -> None:
    info = collect_environment()
    assert set(info) == {
        "python_version",
        "platform",
        "torch_version",
        "cuda_available",
        "device",
    }
    assert info["device"] in ("cpu", "cuda")
    assert isinstance(info["cuda_available"], bool)


def test_degrades_to_cpu_with_no_torch_version_when_torch_is_unimportable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch":
            raise ImportError("no torch here")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", fake_import)
    info = collect_environment()
    assert info["torch_version"] is None
    assert info["cuda_available"] is False
    assert info["device"] == "cpu"


def test_never_raises_even_if_cuda_is_available_check_throws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")

    def boom() -> bool:
        raise RuntimeError("driver not found")

    monkeypatch.setattr(torch.cuda, "is_available", boom)
    info = collect_environment()
    assert info["cuda_available"] is False
    assert info["device"] == "cpu"
