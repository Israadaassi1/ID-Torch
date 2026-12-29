"""TorchServe model archive (R3.3, FR-13.2). Pure — no DB.

The `.mar` is assembled with the stdlib rather than by taking a dependency
on `torch-model-archiver`, so the format is pinned here against an archive
actually produced by that tool (version 0.12.0) on 2026-11-21:

    ENTRIES:  ['handler.py', 'model.ts', 'MAR-INF/MANIFEST.json']
    MANIFEST: {"createdOn": "21/11/2026 15:29:29",
               "runtime": "python",
               "model": {"modelName": ..., "serializedFile": "model.ts",
                         "handler": "handler.py", "modelVersion": "1.0"},
               "archiverVersion": "0.12.0"}

Those expectations are captured rather than importable, which is the cost
of not taking the dependency: if TorchServe's format moves, these tests
keep passing while the archive goes stale. That is why the version it was
verified against is recorded in the manifest and named here.

The generated handler is not merely compiled but *executed* against a real
TorchScript model and cross-checked with a direct forward pass, because a
handler that imports cleanly and computes the wrong thing is the failure
this is actually exposed to.
"""

import json
import zipfile
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest

from studio_api.deploy.bundle import (
    ARCHIVER_VERSION_VERIFIED_AGAINST,
    HANDLER_PY,
    build_mar,
    mar_manifest,
)

REFERENCE_ENTRIES = ["handler.py", "model.ts", "MAR-INF/MANIFEST.json"]


class TestArchiveStructure:
    def test_entries_match_the_reference_archiver_exactly(self) -> None:
        data = build_mar(model_name="m", model_bytes=b"ts", signature={})
        with zipfile.ZipFile(BytesIO(data)) as zf:
            # Order included: it costs nothing to preserve and makes a
            # comparison against a reference archive meaningful.
            assert zf.namelist() == REFERENCE_ENTRIES

    def test_the_model_bytes_survive_unchanged(self) -> None:
        data = build_mar(model_name="m", model_bytes=b"fake-torchscript", signature={})
        with zipfile.ZipFile(BytesIO(data)) as zf:
            assert zf.read("model.ts") == b"fake-torchscript"

    def test_the_manifest_is_where_torchserve_looks_for_it(self) -> None:
        # Not at the root: TorchServe reads MAR-INF/MANIFEST.json.
        data = build_mar(model_name="m", model_bytes=b"ts", signature={})
        with zipfile.ZipFile(BytesIO(data)) as zf:
            manifest = json.loads(zf.read("MAR-INF/MANIFEST.json"))
        assert manifest["model"]["serializedFile"] == "model.ts"
        assert manifest["model"]["handler"] == "handler.py"


class TestManifest:
    def test_shape_matches_the_reference(self) -> None:
        manifest = mar_manifest("studio_model", "1.0")
        assert set(manifest) == {"createdOn", "runtime", "model", "archiverVersion"}
        assert manifest["runtime"] == "python"
        assert manifest["archiverVersion"] == ARCHIVER_VERSION_VERIFIED_AGAINST
        assert set(manifest["model"]) == {
            "modelName",
            "serializedFile",
            "handler",
            "modelVersion",
        }

    def test_created_on_is_day_first_with_no_timezone(self) -> None:
        # The real archiver writes DD/MM/YYYY HH:MM:SS, which is neither
        # ISO-8601 nor what the rest of this codebase emits. Kept faithful
        # to the tool, since TorchServe is what has to read it.
        stamp = datetime(2026, 11, 21, 15, 29, 9, tzinfo=UTC)
        assert mar_manifest("m", "1.0", created_on=stamp)["createdOn"] == "21/11/2026 15:29:09"

    def test_carries_the_model_name_and_version_given(self) -> None:
        manifest = mar_manifest("my_model", "3.0")
        assert manifest["model"]["modelName"] == "my_model"
        assert manifest["model"]["modelVersion"] == "3.0"

    def test_defaults_to_version_one(self) -> None:
        data = build_mar(model_name="m", model_bytes=b"ts", signature={})
        with zipfile.ZipFile(BytesIO(data)) as zf:
            manifest = json.loads(zf.read("MAR-INF/MANIFEST.json"))
        assert manifest["model"]["modelVersion"] == "1.0"


class TestHandlerSource:
    def test_bakes_in_the_dtype_for_token_input_models(self) -> None:
        data = build_mar(model_name="m", model_bytes=b"ts", signature={"dtype": "long"})
        with zipfile.ZipFile(BytesIO(data)) as zf:
            handler = zf.read("handler.py").decode()
        assert 'DTYPE = torch.long if "long" == "long"' in handler

    def test_defaults_to_float32_when_dtype_is_missing(self) -> None:
        data = build_mar(model_name="m", model_bytes=b"ts", signature={})
        with zipfile.ZipFile(BytesIO(data)) as zf:
            handler = zf.read("handler.py").decode()
        assert 'if "float32" == "long"' in handler

    def test_is_valid_python(self) -> None:
        compile(HANDLER_PY.format(dtype="float32", input_shape=None), "handler.py", "exec")


def _load_handler(tmp_path: Path, model: Any, dtype: str = "float32") -> Any:
    """Write a real TorchScript model plus the generated handler into a
    directory, then import the handler the way TorchServe would."""
    import torch

    scripted = torch.jit.script(model)
    scripted.save(str(tmp_path / "model.ts"))
    source = HANDLER_PY.format(dtype=dtype, input_shape=None)
    (tmp_path / "generated_handler.py").write_text(source, encoding="utf-8")
    namespace: dict[str, Any] = {"__name__": "generated_handler"}
    exec(compile(source, "generated_handler.py", "exec"), namespace)  # noqa: S102
    return namespace


class _FakeContext:
    """The one attribute the generated handler reads off TorchServe's context."""

    def __init__(self, model_dir: Path) -> None:
        self.system_properties = {"model_dir": str(model_dir)}


class TestHandlerBehavior:
    """Executed, not just compiled: a handler that imports cleanly and
    computes the wrong thing is the real exposure here."""

    def test_output_matches_a_direct_forward_pass(self, tmp_path: Path) -> None:
        import torch
        import torch.nn as nn

        torch.manual_seed(0)
        model = nn.Linear(3, 2)
        namespace = _load_handler(tmp_path, model)

        row = [1.0, 2.0, 3.0]
        results = namespace["handle"](
            [{"body": json.dumps({"inputs": row}).encode()}], _FakeContext(tmp_path)
        )

        with torch.no_grad():
            expected = model(torch.tensor([row], dtype=torch.float32))
        assert results[0]["output"] == expected.tolist()
        assert results[0]["argmax"] == torch.argmax(expected, dim=-1).tolist()
        assert results[0]["probabilities"] == torch.softmax(expected, dim=-1).tolist()

    def test_a_bare_list_is_accepted_like_the_platforms_own_predict(
        self, tmp_path: Path
    ) -> None:
        import torch
        import torch.nn as nn

        torch.manual_seed(0)
        namespace = _load_handler(tmp_path, nn.Linear(3, 2))
        wrapped = namespace["handle"](
            [{"body": json.dumps({"inputs": [1.0, 2.0, 3.0]}).encode()}],
            _FakeContext(tmp_path),
        )
        bare = namespace["handle"](
            [{"body": json.dumps([1.0, 2.0, 3.0]).encode()}], _FakeContext(tmp_path)
        )
        assert wrapped[0]["output"] == bare[0]["output"]

    def test_a_single_sample_is_batched_up_like_the_hosted_endpoint(
        self, tmp_path: Path
    ) -> None:
        import torch
        import torch.nn as nn

        torch.manual_seed(0)
        namespace = _load_handler(tmp_path, nn.Linear(3, 2))
        single = namespace["handle"](
            [{"body": json.dumps({"inputs": [1.0, 2.0, 3.0]}).encode()}],
            _FakeContext(tmp_path),
        )
        # 1-D input unsqueezed to a batch of 1, so the output is [[...]]
        # rather than [...] — matching deploy/inference.py and SERVER_PY.
        assert len(single[0]["output"]) == 1
        assert len(single[0]["output"][0]) == 2

    def test_one_result_per_request_in_the_batch(self, tmp_path: Path) -> None:
        import torch
        import torch.nn as nn

        torch.manual_seed(0)
        namespace = _load_handler(tmp_path, nn.Linear(3, 2))
        # TorchServe hands over several requests at once; returning the
        # wrong number of results makes it mismatch responses to callers.
        results = namespace["handle"](
            [
                {"body": json.dumps({"inputs": [1.0, 2.0, 3.0]}).encode()},
                {"body": json.dumps({"inputs": [4.0, 5.0, 6.0]}).encode()},
            ],
            _FakeContext(tmp_path),
        )
        assert len(results) == 2
        assert results[0]["output"] != results[1]["output"]

    def test_an_empty_batch_is_handled_without_loading_the_model(
        self, tmp_path: Path
    ) -> None:
        import torch.nn as nn

        namespace = _load_handler(tmp_path, nn.Linear(3, 2))
        assert namespace["handle"]([], _FakeContext(tmp_path)) == []

    def test_a_long_dtype_model_receives_integer_tokens(self, tmp_path: Path) -> None:
        import torch
        import torch.nn as nn

        class Tokens(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(10, 4)
                self.head = nn.Linear(4, 2)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.head(self.embed(x).mean(dim=1))

        torch.manual_seed(0)
        model = Tokens()
        namespace = _load_handler(tmp_path, model, dtype="long")
        # Would raise on a float tensor reaching nn.Embedding, which is
        # exactly what the baked-in dtype exists to prevent.
        results = namespace["handle"](
            [{"body": json.dumps({"inputs": [1, 2, 3]}).encode()}], _FakeContext(tmp_path)
        )
        with torch.no_grad():
            expected = model(torch.tensor([[1, 2, 3]], dtype=torch.long))
        assert results[0]["output"] == expected.tolist()


@pytest.mark.parametrize("empty", [[], [[]]])
def test_an_empty_input_fails_only_its_own_request(tmp_path: Path, empty: Any) -> None:
    import torch

    # Accepts any size, so an empty input reaches argmax with nothing in it.
    namespace = _load_handler(tmp_path, torch.nn.ReLU())
    statuses: dict[int, int] = {}
    context = _FakeContext(tmp_path)
    context.set_response_status = lambda code, phrase, idx: statuses.update({idx: code})  # type: ignore[attr-defined]
    bad, good = namespace["handle"]([{"body": empty}, {"body": [1.0, 2.0]}], context)
    assert bad["error"]["code"] == "validation.failed"
    assert good["output"] == [[1.0, 2.0]]
    assert statuses == {0: 422}
