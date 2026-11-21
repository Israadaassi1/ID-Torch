"""Object storage integration tests against real MinIO.

The full browser flow is exercised: presign PUT → raw HTTP upload →
stat → presign GET → raw HTTP download → delete.
"""

import uuid

import httpx
import pytest

from studio_api.storage import service as storage


@pytest.fixture(scope="module", autouse=True)
def _buckets() -> None:
    import asyncio

    asyncio.run(storage.ensure_buckets())


def test_browser_cors_exposes_etag_for_multipart_upload() -> None:
    """upload.ts reads each part's ETag; the bucket must expose it cross-origin."""
    rule = storage._browser_cors()["CORSRules"][0]
    assert "ETag" in rule["ExposeHeaders"]
    assert "PUT" in rule["AllowedMethods"]


def test_presigned_urls_target_the_public_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Presigned URLs go to the browser; they must use the public endpoint, not
    the internal one the browser can't resolve. SigV4 binds the host, so this
    can't be fixed by string-swapping after signing."""
    from studio_api.settings import get_settings

    monkeypatch.setenv("STUDIO_S3_ENDPOINT", "http://minio:9000")
    monkeypatch.setenv("STUDIO_S3_PUBLIC_ENDPOINT", "http://localhost:9000")
    get_settings.cache_clear()
    storage.reset_client()
    try:
        url = storage.presign_put("datasets", "k/p1", "application/octet-stream")
        assert "localhost:9000" in url and "minio:9000" not in url
        assert "X-Amz-Signature=" in url  # host is bound into the signature
        assert storage.s3().meta.endpoint_url == "http://minio:9000"  # server stays internal
    finally:
        get_settings.cache_clear()
        storage.reset_client()


async def test_presigned_upload_download_roundtrip() -> None:
    key = f"tests/{uuid.uuid4().hex}/blob.bin"
    payload = b"pytorch-studio-ai \x00\x01\x02 binary payload"

    put_url = storage.presign_put("runs", key, "application/octet-stream")
    async with httpx.AsyncClient() as http:
        r = await http.put(
            put_url, content=payload, headers={"content-type": "application/octet-stream"}
        )
        assert r.status_code == 200, r.text

        stat = await storage.stat_object("runs", key)
        assert stat is not None
        assert stat.size_bytes == len(payload)
        assert stat.content_type == "application/octet-stream"

        get_url = storage.presign_get("runs", key, download_name="result.bin")
        r = await http.get(get_url)
        assert r.status_code == 200
        assert r.content == payload
        assert 'filename="result.bin"' in r.headers.get("content-disposition", "")

    await storage.delete_object("runs", key)
    assert await storage.stat_object("runs", key) is None


async def test_presign_pins_content_type() -> None:
    """Uploading with a different content type than signed must fail (403)."""
    key = f"tests/{uuid.uuid4().hex}/pinned.txt"
    put_url = storage.presign_put("runs", key, "text/plain")
    async with httpx.AsyncClient() as http:
        r = await http.put(
            put_url, content=b"x", headers={"content-type": "application/zip"}
        )
        assert r.status_code == 403


async def test_list_uploaded_parts_reflects_real_multipart_progress() -> None:
    """Resumable uploads (FR-3.1): a resumed client asks S3 what it already
    has via list_parts, rather than trusting its own possibly-lost memory."""
    key = f"tests/{uuid.uuid4().hex}/multipart.bin"
    upload_id = storage.create_multipart_upload("runs", key, "application/octet-stream")
    try:
        assert await storage.list_uploaded_parts("runs", key, upload_id) == []

        part1_url = storage.presign_upload_part("runs", key, upload_id, 1)
        part2_url = storage.presign_upload_part("runs", key, upload_id, 2)
        async with httpx.AsyncClient() as http:
            # S3/MinIO requires every part but the last to be >= 5 MiB.
            r1 = await http.put(part1_url, content=b"a" * (5 * 1024 * 1024))
            assert r1.status_code == 200, r1.text
            etag1 = r1.headers["etag"]
            r2 = await http.put(part2_url, content=b"b" * 1024)
            assert r2.status_code == 200, r2.text
            etag2 = r2.headers["etag"]

        parts = await storage.list_uploaded_parts("runs", key, upload_id)
        assert sorted(parts) == sorted([(1, etag1), (2, etag2)])

        await storage.complete_multipart_upload("runs", key, upload_id, parts)
        stat = await storage.stat_object("runs", key)
        assert stat is not None
        assert stat.size_bytes == 5 * 1024 * 1024 + 1024
    finally:
        await storage.abort_multipart_upload("runs", key, upload_id)
        await storage.delete_object("runs", key)


async def test_delete_prefix_removes_all_and_guards_empty() -> None:
    prefix = f"tests/{uuid.uuid4().hex}/"
    async with httpx.AsyncClient() as http:
        for name in ("a.txt", "b.txt", "nested/c.txt"):
            url = storage.presign_put("runs", prefix + name, "text/plain")
            r = await http.put(url, content=b"x", headers={"content-type": "text/plain"})
            assert r.status_code == 200

    deleted = await storage.delete_prefix("runs", prefix)
    assert deleted == 3
    assert await storage.stat_object("runs", prefix + "a.txt") is None

    try:
        await storage.delete_prefix("runs", "")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
