"""Non-upload dataset sources (R4.1, datasets/fetch.py) — the parts
testable without a real network call or DB: URL/filename resolution, the
torchvision dataset allowlist, image-zip conversion (using
`torchvision.datasets.FakeData`, which needs no download), and
`create_dataset`'s validation rules."""

import asyncio
import gzip
import socket
import threading
import time
import uuid
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from torchvision.datasets import FakeData

from studio_api.datasets import fetch
from studio_api.datasets.fetch import (
    SUPPORTED_TORCHVISION_DATASETS,
    _filename_from_url,
    _resolve_torchvision_class,
    write_image_dataset_as_zip,
)
from studio_api.datasets.ingest import MAX_ZIP_ENTRIES, IngestError
from studio_api.datasets.service import AUTO_FETCH_SOURCES, create_dataset
from studio_api.errors import ApiError
from studio_api.jobs.runtime import JobCancelled
from studio_api.models import DatasetSource
from studio_api.settings import get_settings


class TestFilenameFromUrl:
    def test_uses_the_url_path_when_it_has_an_extension(self) -> None:
        assert _filename_from_url("https://example.com/data/iris.csv", None) == "iris.csv"

    def test_falls_back_to_content_type_when_the_path_has_no_extension(self) -> None:
        url = "https://example.com/export"
        assert _filename_from_url(url, "text/csv; charset=utf-8") == "data.csv"
        assert _filename_from_url(url, "application/json") == "data.json"

    def test_defaults_to_csv_when_nothing_is_known(self) -> None:
        assert _filename_from_url("https://example.com/export", None) == "data.csv"

    def test_ignores_query_strings_when_reading_the_path_extension(self) -> None:
        assert _filename_from_url("https://example.com/iris.csv?token=abc", None) == "iris.csv"


class TestResolveTorchvisionClass:
    def test_resolves_every_supported_name_to_a_real_torchvision_class(self) -> None:
        import torchvision.datasets as tv_datasets

        for name in SUPPORTED_TORCHVISION_DATASETS:
            assert _resolve_torchvision_class(name) is getattr(tv_datasets, name)

    def test_rejects_an_unsupported_name_rather_than_guessing(self) -> None:
        with pytest.raises(IngestError, match="Unsupported torchvision dataset"):
            _resolve_torchvision_class("ImageNet")

    def test_rejects_arbitrary_input_not_just_real_but_unlisted_datasets(self) -> None:
        with pytest.raises(IngestError):
            _resolve_torchvision_class("not-a-real-dataset")


class TestWriteImageDatasetAsZip:
    def test_writes_one_png_per_sample_under_its_class_folder(self, tmp_path: "object") -> None:
        import zipfile
        from pathlib import Path

        assert isinstance(tmp_path, Path)
        classes = ["cat", "dog", "bird"]
        dataset = FakeData(size=9, image_size=(3, 8, 8), num_classes=3)
        zip_path = tmp_path / "data.zip"

        count = write_image_dataset_as_zip(dataset, classes, zip_path)

        assert count == 9
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            assert len(names) == 9
            # Every entry lives under one of the real class folders, not a
            # raw numeric label or something unparsed.
            assert all(name.split("/")[0] in classes for name in names)
            # Each is a real, decodable PNG — not just correctly-named bytes.
            import io

            from PIL import Image

            with zf.open(names[0]) as fh:
                Image.open(io.BytesIO(fh.read())).verify()

    def test_falls_back_to_the_raw_label_when_it_is_out_of_range(self, tmp_path: "object") -> None:
        from pathlib import Path

        assert isinstance(tmp_path, Path)

        class _OneWeirdSample:
            def __iter__(self):
                from PIL import Image

                yield Image.new("RGB", (4, 4)), 99  # no classes[99]

        count = write_image_dataset_as_zip(_OneWeirdSample(), ["a", "b"], tmp_path / "data.zip")
        assert count == 1


async def test_create_dataset_rejects_what_is_not_a_hugging_face_dataset() -> None:
    with pytest.raises(ApiError, match="full name"):
        await create_dataset(
            None, uuid.uuid4(), uuid.uuid4(), "ds", DatasetSource.huggingface, "a/b/c",  # type: ignore[arg-type]
        )


def test_every_torchvision_dataset_fits_in_an_archive_ingest_accepts() -> None:
    assert MAX_ZIP_ENTRIES >= 60_000  # MNIST, FashionMNIST and KMNIST


@pytest.mark.parametrize("source", AUTO_FETCH_SOURCES)
async def test_create_dataset_requires_a_source_ref_for_auto_fetch_sources(
    source: DatasetSource,
) -> None:
    with pytest.raises(ApiError, match="source_ref"):
        await create_dataset(None, uuid.uuid4(), uuid.uuid4(), "ds", source, None)  # type: ignore[arg-type]
    with pytest.raises(ApiError, match="source_ref"):
        await create_dataset(None, uuid.uuid4(), uuid.uuid4(), "ds", source, "   ")  # type: ignore[arg-type]


CSV = b"a,label\n1,x\n"


def _drip(write: Any, pieces: list[bytes]) -> None:
    """One piece every 0.2 s: each read succeeds, so no read timeout fires."""
    try:
        for piece in pieces:
            write(piece)
            time.sleep(0.2)
    except OSError:
        pass  # the client hung up, which is what these tests want


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, list[str]]]:
    monkeypatch.setattr(get_settings(), "fetch_allow_private_hosts", True)
    asked: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            asked.append(self.headers.get("Accept-Encoding", ""))
            if self.path == "/slow-headers.csv":
                head = b"HTTP/1.0 200 OK\r\nContent-Type: text/csv\r\n\r\n"
                _drip(self.wfile.write, [head[i : i + 1] for i in range(len(head))])
                return
            body = CSV
            self.send_response(200)
            if self.path == "/bomb.csv":  # gzips whatever it was asked for
                body = gzip.compress(gzip.compress(bytes(1_000_000)))
                self.send_header("Content-Encoding", "gzip, gzip")
            elif self.path == "/typed.zip":  # the file itself, not an encoding
                body = b"PK-zip-bytes"
                self.send_header("Content-Type", "application/zip")
            self.end_headers()
            if self.path == "/slow-body.csv":
                _drip(self.wfile.write, [b"1,x\n"] * 25)
            else:
                self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", asked
    httpd.shutdown()
    httpd.server_close()


def test_a_compressed_answer_is_refused_before_it_is_decompressed(
    server: tuple[str, list[str]], tmp_path: Path
) -> None:
    url, asked = server
    with pytest.raises(IngestError, match="Content-Encoding"):
        fetch._download_url_sync(f"{url}/bomb.csv", tmp_path)
    assert asked == ["identity"]
    assert list(tmp_path.iterdir()) == []


def test_a_file_that_is_itself_an_archive_is_stored_as_sent(
    server: tuple[str, list[str]], tmp_path: Path
) -> None:
    path = fetch._download_url_sync(f"{server[0]}/typed.zip", tmp_path)
    assert path.read_bytes() == b"PK-zip-bytes"


@pytest.mark.parametrize("stem", ["n" * 300, "%C3%A9" * 100, "\u00e9" * 200])
def test_a_long_file_name_is_shortened_and_keeps_its_extension(
    server: tuple[str, list[str]], tmp_path: Path, stem: str
) -> None:
    path = fetch._download_url_sync(f"{server[0]}/{stem}.csv", tmp_path)
    assert path.read_bytes() == CSV
    assert path.suffix == ".csv" and len(path.name.encode()) <= 150


def test_a_local_file_error_does_not_show_the_server_path() -> None:
    error = OSError(36, "File name too long", "/tmp/worker-secret/x")
    assert "secret" not in fetch._fetch_failure(error)


async def _never() -> bool:
    return False


@pytest.mark.parametrize("path", ["slow-headers.csv", "slow-body.csv"])
async def test_a_slow_drip_hits_the_total_deadline(
    server: tuple[str, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    monkeypatch.setattr(fetch, "DOWNLOAD_DEADLINE_SECONDS", 1.0)
    monkeypatch.setattr(fetch, "WATCH_SECONDS", 0.1)
    started = time.monotonic()
    with pytest.raises(IngestError, match="took too long"):
        await fetch._download(f"{server[0]}/{path}", tmp_path, _never)
    assert time.monotonic() - started < 3


@pytest.mark.parametrize("path", ["slow-headers.csv", "slow-body.csv"])
async def test_cancelling_the_job_stops_the_download(
    server: tuple[str, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    monkeypatch.setattr(fetch, "WATCH_SECONDS", 0.1)
    started = time.monotonic()

    async def cancelled() -> bool:
        await asyncio.sleep(0)
        return time.monotonic() - started > 0.5

    with pytest.raises(JobCancelled):
        await fetch._download(f"{server[0]}/{path}", tmp_path, cancelled)
    assert time.monotonic() - started < 3


async def test_a_dripped_tls_handshake_hits_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(get_settings(), "fetch_allow_private_hosts", True)
    monkeypatch.setattr(fetch, "DOWNLOAD_DEADLINE_SECONDS", 1.0)
    monkeypatch.setattr(fetch, "WATCH_SECONDS", 0.1)
    with socket.create_server(("127.0.0.1", 0)) as listener:

        def drip() -> None:  # a 16 KB handshake record, one byte at a time
            connection = listener.accept()[0]
            with connection:
                _drip(connection.sendall, [b"\x16\x03\x03\x40\x00"] + [b"\x00"] * 40)

        threading.Thread(target=drip, daemon=True).start()
        url = f"https://127.0.0.1:{listener.getsockname()[1]}/d.csv"
        started = time.monotonic()
        with pytest.raises(IngestError, match="took too long"):
            await fetch._download(url, tmp_path, _never)
    assert time.monotonic() - started < 4


async def test_the_download_is_stopped_when_the_cancel_check_fails(
    server: tuple[str, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fetch, "WATCH_SECONDS", 0.1)
    finished = threading.Event()
    real = fetch._download_url_sync

    def watched(*args: Any) -> Path:
        try:
            return real(*args)
        finally:
            finished.set()

    async def broken() -> bool:
        await asyncio.sleep(0.3)
        raise RuntimeError("database gone")

    monkeypatch.setattr(fetch, "_download_url_sync", watched)
    with pytest.raises(RuntimeError, match="database gone"):
        await fetch._download(f"{server[0]}/slow-body.csv", tmp_path, broken)
    assert await asyncio.to_thread(finished.wait, 2)
