"""Non-upload dataset sources end to end (R4.1): create a dataset with
source="url" → the real fetch job downloads it → the real ingest job
profiles it — same pipeline a browser upload goes through, just via
datasets/fetch.py instead of a multipart upload.

The URL case serves a real file from a local HTTP server (stdlib
http.server, a background thread) rather than depending on an external
URL's uptime — deterministic and fast. The torchvision case is NOT
integration-tested here: a real MNIST/CIFAR download is slow and depends on
an external mirror's uptime in CI; its conversion logic (dataset → zip) is
covered for real without any download in test_dataset_fetch.py via
torchvision.datasets.FakeData, and the allowlist/validation rules are
unit-tested there too. STUDIO_CELERY_EAGER=true runs both jobs inline
during the request, like every other eager-job test in this suite."""

import http.server
import io
import json
import threading
from collections.abc import Iterator
from urllib.parse import parse_qs, urlsplit

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from helpers import make_project, make_user
from studio_api.datasets import fetch
from studio_api.settings import get_settings

CSV_BODY = b"f1,f2,label\n0,0,a\n1,1,b\n3,3,a\n4,4,b\n"


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 — http.server's own naming convention
        self.send_response(200)
        self.send_header("Content-Type", "text/csv")
        self.send_header("Content-Length", str(len(CSV_BODY)))
        self.end_headers()
        self.wfile.write(CSV_BODY)

    def log_message(self, *args: object) -> None:  # silence request logging
        pass


@pytest.fixture
def local_csv_url(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    # The stand-in server is on localhost, which is otherwise refused.
    monkeypatch.setattr(get_settings(), "fetch_allow_private_hosts", True)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/iris.csv"
    finally:
        server.shutdown()
        thread.join(timeout=5)


async def test_dataset_from_url_fetches_and_ingests_for_real(
    client: httpx.AsyncClient, local_csv_url: str,
) -> None:
    async with client:
        user = await make_user(client, "urlsource")
        pid = await make_project(client, user)

        r = await client.post(
            f"/api/v1/projects/{pid}/datasets",
            json={"name": "from-url", "source": "url", "source_ref": local_csv_url},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        dataset_id = r.json()["id"]
        assert r.json()["source"] == "url"
        assert r.json()["source_ref"] == local_csv_url

        r = await client.get(
            f"/api/v1/datasets/{dataset_id}/versions", headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        versions = r.json()
        assert len(versions) == 1
        version = versions[0]
        # The eager job chain (fetch -> ingest) has already run by the time
        # the dataset-creation request returns, same as a real upload.
        assert version["status"] == "ready", version
        assert version["num_samples"] == 4
        assert version["schema_info"] is not None


async def test_dataset_from_a_private_url_fails_without_the_setting(
    client: httpx.AsyncClient, local_csv_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(get_settings(), "fetch_allow_private_hosts", False)
    async with client:
        user = await make_user(client, "urlprivate")
        pid = await make_project(client, user)
        r = await client.post(
            f"/api/v1/projects/{pid}/datasets",
            json={"name": "private", "source": "url", "source_ref": local_csv_url},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        r = await client.get(
            f"/api/v1/datasets/{r.json()['id']}/versions", headers=user["headers"]
        )
        version = r.json()[0]
        assert version["status"] == "failed"
        assert version["error"].endswith("The URL does not point to a public address.")


async def test_a_local_file_error_fails_the_version_without_the_server_path(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def cannot_save(*args: object) -> None:
        raise OSError(36, "File name too long", "/tmp/worker-secret/x")

    monkeypatch.setattr(fetch, "_download", cannot_save)
    async with client:
        user = await make_user(client, "urloserror")
        pid = await make_project(client, user)
        r = await client.post(
            f"/api/v1/projects/{pid}/datasets",
            json={"name": "x", "source": "url", "source_ref": "http://example.com/d.csv"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        r = await client.get(
            f"/api/v1/datasets/{r.json()['id']}/versions", headers=user["headers"]
        )
        version = r.json()[0]
        assert version["status"] == "failed"
        assert version["error"].endswith("the downloaded file could not be saved.")
        assert "secret" not in version["error"]


async def test_dataset_from_url_marks_the_version_failed_on_a_bad_url(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "urlsource404")
        pid = await make_project(client, user)

        r = await client.post(
            f"/api/v1/projects/{pid}/datasets",
            json={
                "name": "from-bad-url", "source": "url",
                "source_ref": "http://127.0.0.1:1/does-not-exist.csv",
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        dataset_id = r.json()["id"]

        r = await client.get(
            f"/api/v1/datasets/{dataset_id}/versions", headers=user["headers"],
        )
        version = r.json()[0]
        assert version["status"] == "failed"
        assert version["error"]


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A stand-in for Hugging Face with one dataset, org/reviews."""
    monkeypatch.setattr(get_settings(), "fetch_allow_private_hosts", True)
    buffer = io.BytesIO()
    pq.write_table(pa.table({"text": ["good", "bad", "fine"], "label": [1, 0, 1]}), buffer)

    class Hub(_Handler):
        def do_GET(self) -> None:  # noqa: N802
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            status, kind, body = 200, "application/json", b""
            if url.path.endswith(".parquet"):
                kind, body = "application/octet-stream", buffer.getvalue()
            elif query["dataset"] != ["org/reviews"]:
                status, body = 401, b'{"error": "private"}'
            else:
                answer: dict[str, object] = {"partial": False, "parquet_files": [
                    {"config": "en", "split": split, "size": len(buffer.getvalue()),
                     "url": f"{base}/{split}/0000.parquet"}
                    for split in ("test", "train")
                ]}
                if "config" in query:
                    answer["features"] = {
                        "text": {"dtype": "string", "_type": "Value"},
                        "label": {"names": ["neg", "pos"], "_type": "ClassLabel"},
                    }
                body = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    base = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(fetch, "HUGGINGFACE_API", base)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield
    server.shutdown()
    server.server_close()


async def test_dataset_from_hugging_face_is_converted_and_ingested(
    client: httpx.AsyncClient, hub: None
) -> None:
    async with client:
        user = await make_user(client, "hfsource")
        pid = await make_project(client, user)

        async def version(source_ref: str) -> dict[str, object]:
            r = await client.post(
                f"/api/v1/projects/{pid}/datasets",
                json={"name": "hf", "source": "huggingface", "source_ref": source_ref},
                headers=user["headers"],
            )
            assert r.status_code == 201, r.text
            r = await client.get(
                f"/api/v1/datasets/{r.json()['id']}/versions", headers=user["headers"]
            )
            return r.json()[0]

        ready = await version("org/reviews")
        assert ready["status"] == "ready", ready
        assert ready["num_samples"] == 3
        assert ready["schema_info"] == {"kind": "jsonl", "fields": ["label", "text"]}

        for ref, reason in [
            ("org/nothing", "no public dataset with that name"),
            ("https://huggingface.co/datasets/org/reviews/viewer/en/dev", "no split 'dev'"),
        ]:
            failed = await version(ref)
            assert failed["status"] == "failed"
            assert reason in str(failed["error"])


async def test_dataset_creation_rejects_a_bad_name_and_missing_source_ref(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "badsource")
        pid = await make_project(client, user)

        r = await client.post(
            f"/api/v1/projects/{pid}/datasets",
            json={"name": "hf", "source": "huggingface", "source_ref": "https://example.com/datasets/a/b"},
            headers=user["headers"],
        )
        assert r.status_code == 422

        r = await client.post(
            f"/api/v1/projects/{pid}/datasets",
            json={"name": "no-ref", "source": "url"},
            headers=user["headers"],
        )
        assert r.status_code == 422
