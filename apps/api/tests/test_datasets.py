"""Dataset pipeline E2E: presigned multipart upload → MinIO → ingest job → schema.

Runs the exact browser flow against real MinIO + Postgres with the ingest
job executing eagerly during the complete call.
"""

import asyncio
import io
import uuid
import zipfile
from typing import Any

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from helpers import add_member, make_project, make_user
from studio_api.models import DatasetVersion, UploadSession
from studio_api.storage import service as storage


def image_zip(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return buffer.getvalue()


async def create_dataset(
    client: httpx.AsyncClient, headers: dict[str, str], project_id: str, name: str = "ds"
) -> dict[str, Any]:
    r = await client.post(
        f"/api/v1/projects/{project_id}/datasets", json={"name": name}, headers=headers
    )
    assert r.status_code == 201, r.text
    return r.json()


async def upload_and_complete(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    dataset_id: str,
    filename: str,
    content: bytes,
) -> httpx.Response:
    r = await client.post(
        f"/api/v1/datasets/{dataset_id}/upload-sessions",
        json={"filename": filename, "total_bytes": len(content)},
        headers=headers,
    )
    assert r.status_code == 201, r.text
    session = r.json()
    assert len(session["part_urls"]) == 1  # small files → one part

    async with httpx.AsyncClient() as raw:  # direct to MinIO, like the browser
        part = await raw.put(session["part_urls"][0], content=content)
        assert part.status_code == 200, part.text
        etag = part.headers["etag"]

    return await client.post(
        f"/api/v1/upload-sessions/{session['session_id']}/complete",
        json={"parts": [{"part_number": 1, "etag": etag}]},
        headers=headers,
    )


async def open_upload(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    dataset_id: str,
    filename: str,
    content: bytes,
) -> tuple[str, dict[str, Any]]:
    """A session with its one part already in MinIO: (complete URL, body)."""
    r = await client.post(
        f"/api/v1/datasets/{dataset_id}/upload-sessions",
        json={"filename": filename, "total_bytes": len(content)},
        headers=headers,
    )
    assert r.status_code == 201, r.text
    async with httpx.AsyncClient() as raw:
        part = await raw.put(r.json()["part_urls"][0], content=content)
    assert part.status_code == 200, part.text
    return (
        f"/api/v1/upload-sessions/{r.json()['session_id']}/complete",
        {"parts": [{"part_number": 1, "etag": part.headers["etag"]}]},
    )


async def stored_files(session: AsyncSession, version_id: str) -> list[bytes]:
    """What training would find under the version's prefix."""
    version = await session.get(DatasetVersion, uuid.UUID(version_id))
    assert version is not None
    files = []
    for key in await storage.list_keys("datasets", version.storage_prefix):
        obj = storage.s3().get_object(Bucket="datasets", Key=key)
        files.append(obj["Body"].read())
    return files


@pytest.mark.parametrize("second_name", ["d.csv", "other.csv"])
async def test_overlapping_uploads_do_not_share_files(
    client: httpx.AsyncClient, db_session: AsyncSession, second_name: str
) -> None:
    contents = [b"a,label\n1,x\n", b"a,label\n2,y\n3,y\n"]
    async with client:
        user = await make_user(client, "overlap")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid)
        opened = [  # both sessions exist before either completes
            await open_upload(client, user["headers"], dataset["id"], name, content)
            for name, content in zip(["d.csv", second_name], contents, strict=True)
        ]
        ids = []
        for url, body in opened:
            r = await client.post(url, json=body, headers=user["headers"])
            assert r.status_code == 200, r.text
            ids.append(r.json()["id"])
        for version_id, content in zip(ids, contents, strict=True):
            assert await stored_files(db_session, version_id) == [content]


async def test_simultaneous_completes_and_splits_get_their_own_version_numbers(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "racer")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid)
        headers = user["headers"]
        first = await upload_and_complete(client, headers, dataset["id"], "a.csv", b"a\n1\n")
        opened = [
            await open_upload(client, headers, dataset["id"], "d.csv", b"a\n2\n")
            for _ in range(4)
        ]
        split = (
            f"/api/v1/dataset-versions/{first.json()['id']}/splits",
            {"train": {"fraction": 0.8}, "val": {"fraction": 0.1}, "test": {"fraction": 0.1}},
        )
        answers = await asyncio.gather(
            *(client.post(url, json=body, headers=headers) for url, body in [*opened, split, split])
        )
        assert [r.status_code for r in answers] == [200] * 4 + [201] * 2
        assert sorted(r.json()["version"] for r in answers) == [2, 3, 4, 5, 6, 7]


async def test_one_session_completed_twice_at_once_makes_one_version(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "twice")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid)
        url, body = await open_upload(client, user["headers"], dataset["id"], "d.csv", b"a\n1\n")
        answers = await asyncio.gather(
            *(client.post(url, json=body, headers=user["headers"]) for _ in range(2))
        )
        assert sorted(r.status_code for r in answers) == [200, 409]
        r = await client.get(
            f"/api/v1/datasets/{dataset['id']}/versions", headers=user["headers"]
        )
        assert len(r.json()) == 1


async def test_completing_again_after_a_quota_rejection_is_a_conflict(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "overquota")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid)
        url, body = await open_upload(client, user["headers"], dataset["id"], "d.csv", b"a\n1\n")
        r = await client.patch(
            f"/api/v1/projects/{pid}/settings",
            json={"quota_storage_bytes": 1},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        r = await client.post(url, json=body, headers=user["headers"])
        assert r.status_code == 429, r.text
        r = await client.post(url, json=body, headers=user["headers"])
        assert r.status_code == 409, r.text
        assert r.json()["error"]["message"] == "Upload session already aborted."


async def test_a_wrong_part_list_is_a_422_and_can_be_retried(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "badparts")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid)
        url, body = await open_upload(client, user["headers"], dataset["id"], "d.csv", b"a\n1\n")
        etag = body["parts"][0]["etag"]
        for parts in (
            [{"part_number": 1, "etag": '"0123456789abcdef0123456789abcdef"'}],
            [{"part_number": 1, "etag": etag}, {"part_number": 2, "etag": etag}],
        ):
            r = await client.post(url, json={"parts": parts}, headers=user["headers"])
            assert r.status_code == 422, r.text
            assert r.json()["error"]["code"] == "validation.failed"
        r = await client.post(url, json=body, headers=user["headers"])
        assert r.status_code == 200, r.text


@pytest.mark.parametrize("numbers", [[1, 1], [0], [10001], [2**31], [2**63]])
async def test_a_repeated_or_out_of_range_part_number_is_a_422(
    client: httpx.AsyncClient, numbers: list[int]
) -> None:
    async with client:
        user = await make_user(client, "partnumbers")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid)
        content = b"a\n" + b"1\n" * (3 * 1024 * 1024)  # over storage's 5 MiB part minimum
        url, body = await open_upload(client, user["headers"], dataset["id"], "d.csv", content)
        etag = body["parts"][0]["etag"]
        parts = [{"part_number": n, "etag": etag} for n in numbers]
        r = await client.post(url, json={"parts": parts}, headers=user["headers"])
        assert r.status_code == 422, r.text
        assert r.json()["error"]["code"] == "validation.failed"
        r = await client.post(url, json=body, headers=user["headers"])  # still pending
        assert r.status_code == 200, r.text
        assert r.json()["size_bytes"] == len(content)


async def test_parts_below_the_minimum_size_are_a_422(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "smallparts")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid)
        r = await client.post(
            f"/api/v1/datasets/{dataset['id']}/upload-sessions",
            json={"filename": "d.csv", "total_bytes": 100 * 1024 * 1024},
            headers=user["headers"],
        )
        session = r.json()
        parts = []
        async with httpx.AsyncClient() as raw:
            for number, part_url in enumerate(session["part_urls"][:2], start=1):
                part = await raw.put(part_url, content=b"a\n1\n")
                parts.append({"part_number": number, "etag": part.headers["etag"]})
        assert len(parts) == 2
        r = await client.post(
            f"/api/v1/upload-sessions/{session['session_id']}/complete",
            json={"parts": parts},
            headers=user["headers"],
        )
        assert r.status_code == 422, r.text


async def test_completing_an_upload_storage_no_longer_has_is_a_conflict(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "gone")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid)
        url, body = await open_upload(client, user["headers"], dataset["id"], "d.csv", b"a\n1\n")
        upload = await db_session.get(UploadSession, uuid.UUID(url.split("/")[-2]))
        assert upload is not None
        await storage.abort_multipart_upload(
            "datasets", upload.object_key, upload.multipart_upload_id
        )
        r = await client.post(url, json=body, headers=user["headers"])
        assert r.status_code == 409, r.text
        assert r.json()["error"]["code"] == "resource.conflict"


async def test_csv_upload_ingest_schema(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "csvuser")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "sales")

        csv = b"price,quantity,label\n10.5,2,a\n20.0,,b\n30.25,5,a\n"
        r = await upload_and_complete(client, user["headers"], dataset["id"], "sales.csv", csv)
        assert r.status_code == 200, r.text
        version_id = r.json()["id"]

        # Ingest ran eagerly during complete — version is already terminal.
        r = await client.get(f"/api/v1/dataset-versions/{version_id}", headers=user["headers"])
        body = r.json()
        assert body["status"] == "ready", body
        assert body["num_samples"] == 3
        assert body["size_bytes"] == len(csv)
        columns = {c["name"]: c for c in body["schema_info"]["columns"]}
        assert set(columns) == {"price", "quantity", "label"}
        assert columns["quantity"]["null_count"] == 1
        assert columns["label"]["unique_count"] == 2

        r = await client.get(f"/api/v1/datasets/{dataset['id']}", headers=user["headers"])
        assert r.json()["modality"] == "tabular"


async def test_image_zip_ingest_classes(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "zipuser")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "pets")

        archive = image_zip(
            {
                "cats/one.png": b"png-bytes-1",
                "cats/two.png": b"png-bytes-2",
                "dogs/one.jpg": b"jpg-bytes-1",
                "notes.txt": b"not an image",
            }
        )
        r = await upload_and_complete(client, user["headers"], dataset["id"], "pets.zip", archive)
        assert r.status_code == 200, r.text

        r = await client.get(
            f"/api/v1/dataset-versions/{r.json()['id']}", headers=user["headers"]
        )
        body = r.json()
        assert body["status"] == "ready", body
        assert body["num_samples"] == 3
        assert body["schema_info"]["classes"] == ["cats", "dogs"]
        assert body["schema_info"]["class_counts"] == {"cats": 2, "dogs": 1}
        assert body["schema_info"]["other_files"] == 1

        r = await client.get(f"/api/v1/datasets/{dataset['id']}", headers=user["headers"])
        assert r.json()["modality"] == "image"


async def test_zip_path_traversal_marks_version_failed(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "eviluser")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "evil")

        archive = image_zip({"../evil.png": b"escape!", "ok/fine.png": b"fine"})
        r = await upload_and_complete(client, user["headers"], dataset["id"], "evil.zip", archive)
        assert r.status_code == 200  # upload itself succeeds; ingest rejects

        r = await client.get(
            f"/api/v1/dataset-versions/{r.json()['id']}", headers=user["headers"]
        )
        body = r.json()
        assert body["status"] == "failed"
        assert "unsafe path" in body["error"]


async def test_bad_csv_marks_version_failed_with_reason(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "baduser")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "bad")

        r = await upload_and_complete(
            client, user["headers"], dataset["id"], "empty.csv", b"\n"
        )
        r = await client.get(
            f"/api/v1/dataset-versions/{r.json()['id']}", headers=user["headers"]
        )
        assert r.json()["status"] == "failed"


async def test_resume_upload_before_any_part_lists_all_as_remaining(
    client: httpx.AsyncClient,
) -> None:
    """FR-3.1 resumable uploads: before anything reaches storage, resume
    reports every part as remaining — the same URLs start_upload gave."""
    async with client:
        user = await make_user(client, "resumeuser1")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "resume1")

        r = await client.post(
            f"/api/v1/datasets/{dataset['id']}/upload-sessions",
            json={"filename": "big.csv", "total_bytes": 10},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        session = r.json()

        resume = await client.get(
            f"/api/v1/upload-sessions/{session['session_id']}/resume",
            headers=user["headers"],
        )
        assert resume.status_code == 200, resume.text
        body = resume.json()
        assert body["uploaded_parts"] == []
        assert [p["part_number"] for p in body["part_urls"]] == [1]
        assert body["total_bytes"] == 10
        assert body["part_size"] == session["part_size"]


async def test_resume_upload_skips_already_uploaded_parts(client: httpx.AsyncClient) -> None:
    """A client that loses its in-memory progress (reload, crash) asks
    resume what storage already has, instead of re-uploading everything."""
    async with client:
        user = await make_user(client, "resumeuser2")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "resume2")

        content = b"price,quantity,label\n10.5,2,a\n"
        r = await client.post(
            f"/api/v1/datasets/{dataset['id']}/upload-sessions",
            json={"filename": "sales.csv", "total_bytes": len(content)},
            headers=user["headers"],
        )
        session = r.json()
        async with httpx.AsyncClient() as raw:  # direct to MinIO, like the browser
            part = await raw.put(session["part_urls"][0], content=content)
            assert part.status_code == 200, part.text
            etag = part.headers["etag"]

        # The client never calls .../complete — it reloads and resumes instead.
        resume = await client.get(
            f"/api/v1/upload-sessions/{session['session_id']}/resume",
            headers=user["headers"],
        )
        assert resume.status_code == 200, resume.text
        body = resume.json()
        assert body["uploaded_parts"] == [{"part_number": 1, "etag": etag}]
        assert body["part_urls"] == []  # nothing left to upload

        r = await client.post(
            f"/api/v1/upload-sessions/{session['session_id']}/complete",
            json={"parts": body["uploaded_parts"]},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text


async def test_resume_rejects_a_session_that_is_already_completed(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "resumeuser3")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "resume3")

        content = b"a,b\n1,2\n"
        r = await client.post(
            f"/api/v1/datasets/{dataset['id']}/upload-sessions",
            json={"filename": "done.csv", "total_bytes": len(content)},
            headers=user["headers"],
        )
        session = r.json()
        async with httpx.AsyncClient() as raw:
            part = await raw.put(session["part_urls"][0], content=content)
            assert part.status_code == 200, part.text
            etag = part.headers["etag"]
        r = await client.post(
            f"/api/v1/upload-sessions/{session['session_id']}/complete",
            json={"parts": [{"part_number": 1, "etag": etag}]},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text

        resume = await client.get(
            f"/api/v1/upload-sessions/{session['session_id']}/resume",
            headers=user["headers"],
        )
        assert resume.status_code == 409, resume.text


async def test_resume_rbac(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "resumeowner")
        viewer = await make_user(client, "resumeviewer")
        outsider = await make_user(client, "resumeoutsider")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, viewer, "viewer")
        dataset = await create_dataset(client, owner["headers"], pid, "resume_rbac")

        r = await client.post(
            f"/api/v1/datasets/{dataset['id']}/upload-sessions",
            json={"filename": "data.csv", "total_bytes": 10},
            headers=owner["headers"],
        )
        session_id = r.json()["session_id"]

        r = await client.get(
            f"/api/v1/upload-sessions/{session_id}/resume", headers=viewer["headers"]
        )
        assert r.status_code == 403  # viewer is below the editor bar uploads need

        r = await client.get(
            f"/api/v1/upload-sessions/{session_id}/resume", headers=outsider["headers"]
        )
        assert r.status_code == 404  # no membership at all — not even visible


async def test_upload_validation_and_rbac(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        viewer = await make_user(client, "viewer")
        outsider = await make_user(client, "outsider")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, viewer, "viewer")
        dataset = await create_dataset(client, owner["headers"], pid)

        # Unsupported extension rejected up front.
        r = await client.post(
            f"/api/v1/datasets/{dataset['id']}/upload-sessions",
            json={"filename": "malware.exe", "total_bytes": 10},
            headers=owner["headers"],
        )
        assert r.status_code == 422

        # Viewer cannot create datasets or upload (editor+).
        r = await client.post(
            f"/api/v1/projects/{pid}/datasets", json={"name": "x"}, headers=viewer["headers"]
        )
        assert r.status_code == 403
        r = await client.post(
            f"/api/v1/datasets/{dataset['id']}/upload-sessions",
            json={"filename": "ok.csv", "total_bytes": 10},
            headers=viewer["headers"],
        )
        assert r.status_code == 403

        # Viewer can read; outsider sees nothing.
        assert (
            await client.get(f"/api/v1/datasets/{dataset['id']}", headers=viewer["headers"])
        ).status_code == 200
        assert (
            await client.get(f"/api/v1/datasets/{dataset['id']}", headers=outsider["headers"])
        ).status_code == 404
