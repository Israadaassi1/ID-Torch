"""Self-host bundle generation (FR-13.6). Pure — no DB."""

import zipfile
from io import BytesIO

from studio_api.deploy.bundle import build_bundle_zip, render_readme


class TestBuildBundleZip:
    def test_contains_model_server_dockerfile_and_readme(self) -> None:
        data = build_bundle_zip(
            slug="my-model",
            model_bytes=b"fake-torchscript-bytes",
            signature={"input_shape": [2], "output_shape": [1, 2], "dtype": "float32"},
        )
        with zipfile.ZipFile(BytesIO(data)) as zf:
            names = set(zf.namelist())
            assert {"model.ts", "server.py", "Dockerfile", "requirements.txt", "README.md"} <= names
            assert zf.read("model.ts") == b"fake-torchscript-bytes"
            assert "model.onnx" not in names

    def test_includes_onnx_when_given(self) -> None:
        data = build_bundle_zip(
            slug="m", model_bytes=b"ts", signature={}, onnx_bytes=b"onnx-bytes"
        )
        with zipfile.ZipFile(BytesIO(data)) as zf:
            assert zf.read("model.onnx") == b"onnx-bytes"

    def test_server_py_bakes_in_the_right_dtype_for_token_input_models(self) -> None:
        data = build_bundle_zip(
            slug="m", model_bytes=b"ts", signature={"dtype": "long"}
        )
        with zipfile.ZipFile(BytesIO(data)) as zf:
            server = zf.read("server.py").decode()
        assert '"long"' in server
        assert "torch.long if" in server

    def test_server_py_defaults_to_float32_when_dtype_missing(self) -> None:
        data = build_bundle_zip(slug="m", model_bytes=b"ts", signature={})
        with zipfile.ZipFile(BytesIO(data)) as zf:
            server = zf.read("server.py").decode()
        assert '"float32"' in server

    def test_server_py_is_valid_python(self) -> None:
        data = build_bundle_zip(
            slug="m", model_bytes=b"ts", signature={"dtype": "float32"}
        )
        with zipfile.ZipFile(BytesIO(data)) as zf:
            server = zf.read("server.py").decode()
        compile(server, "server.py", "exec")  # raises SyntaxError if malformed


class TestRenderReadme:
    def test_mentions_the_slug_and_shapes(self) -> None:
        readme = render_readme("iris-api", {"input_shape": [4], "output_shape": [1, 3]})
        assert "iris-api" in readme
        assert "[4]" in readme
        assert "[1, 3]" in readme

    def test_handles_missing_shapes_without_erroring(self) -> None:
        readme = render_readme("m", {})
        assert "unknown" in readme
