"""Run provenance (FR-8.1, R2.4): the environment snapshot the trainer
records at run start. Pure — no DB, no subprocess."""

import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from studio_api.training.environment import (
    ENVIRONMENT_SOURCE,
    MAX_PACKAGES,
    collect_environment,
    parse_environment,
)
from studio_api.training.train_script import (
    TRAIN_AUDIO,
    TRAIN_IMAGE,
    TRAIN_TABULAR,
    TRAIN_TEXT,
)
from test_training import prepare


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


@pytest.mark.parametrize(
    "script",
    [TRAIN_TABULAR, TRAIN_IMAGE, TRAIN_TEXT, TRAIN_AUDIO],
    ids=["csv", "img", "txt", "wav"],
)
def test_every_trainer_records_before_it_can_import_the_model(script: str) -> None:
    assert script.count("def record_environment():") == 1
    assert script.index("record_environment()\n") < script.index("def main():")


def test_the_trainer_side_lists_installed_packages_but_not_the_workspace(tmp_path: Path) -> None:
    (tmp_path / "planted-6.6.6.dist-info").mkdir()
    program = 'import json\nCONFIG = {"record_environment": True}\n' + ENVIRONMENT_SOURCE
    (tmp_path / "train.py").write_text(program, encoding="utf-8")
    subprocess.run([sys.executable, "train.py"], cwd=tmp_path, check=True, timeout=120)
    report = parse_environment((tmp_path / "studio_environment.json").read_bytes())
    assert report["python_version"] == ".".join(map(str, sys.version_info[:3]))
    packages = {name.lower(): version for name, version in report["packages"].items()}
    assert packages["pytest"] == pytest.__version__
    assert "planted" not in packages


@pytest.mark.parametrize(
    "raw",
    [b"", b"not json", b"[1]", b'{"packages": [1]}', b"[" * 100_000, b"\xff\xfe"],
    ids=["empty", "text", "list", "package-list", "too-deep", "not-utf8"],
)
def test_a_junk_report_is_ignored(raw: bytes) -> None:
    assert parse_environment(raw) == {}


def test_a_report_is_filtered_and_capped() -> None:
    packages = {f"p{i:05}": "1.0" for i in range(MAX_PACKAGES + 5)}
    packages |= {"a\x00b": "1", "\ud800": "1", "bad": "1\x00", "num": 3, "x" * 101: "1"}  # type: ignore[dict-item]
    report = parse_environment(
        json.dumps({"python_version": "3\x00", "packages": packages}).encode()
    )
    assert "python_version" not in report
    assert parse_environment(b'{"packages": {"torch": "9.9+cpu"}}')["torch_version"] == "9.9+cpu"
    assert len(report["packages"]) == MAX_PACKAGES
    assert list(report["packages"])[0] == "p00000"
    assert not {"a\x00b", "\ud800", "bad", "num", "x" * 101} & set(report["packages"])


async def test_a_run_records_the_trainers_packages(client: httpx.AsyncClient) -> None:
    async with client:
        setup = await prepare(client)
        user = setup["user"]
        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/runs",
            json={
                "model_version_id": setup["model_version_id"],
                "dataset_version_id": setup["dataset_version_id"],
                "config": {"epochs": 1},
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        run = (await client.get(f"/api/v1/runs/{r.json()['id']}", headers=user["headers"])).json()
    assert run["status"] == "succeeded", run
    assert "torch" in run["environment"]["packages"]
    assert run["environment"]["device"] == "cpu"
