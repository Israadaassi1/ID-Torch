"""Object storage (MinIO / S3) — docs/04-data-model.md §4, docs/08-security.md §4.

Browsers never stream bytes through the API: uploads and downloads go
directly to storage via short-lived presigned URLs minted here.

boto3 is sync; presigning is pure local computation (no network), so it
runs inline. Anything that talks to the server (stat/delete/buckets)
goes through asyncio.to_thread.
"""

import asyncio
import contextlib
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from studio_api.settings import get_settings

if TYPE_CHECKING:
    from mypy_boto3_s3.client import S3Client
    from mypy_boto3_s3.type_defs import CORSConfigurationTypeDef, ObjectIdentifierTypeDef

logger = logging.getLogger("studio.storage")

Bucket = Literal[
    "datasets", "code", "runs", "viz", "exports", "bundles", "predlogs", "docs", "backups"
]
BUCKETS: tuple[Bucket, ...] = (
    "datasets",
    "code",
    "runs",
    "viz",
    "exports",
    "bundles",
    "predlogs",
    "docs",
    "backups",  # R1.4: daily DB dumps (jobs/backup.py)
)

DEFAULT_URL_TTL_SECONDS = 15 * 60  # docs/08-security.md §4: short-lived presigned URLs

_client: "S3Client | None" = None
_bounded_client: "S3Client | None" = None
_presign_client: "S3Client | None" = None


def _build_client(endpoint: str, **limits: Any) -> "S3Client":
    settings = get_settings()
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key,
        region_name="us-east-1",
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}, **limits),
    )


def s3() -> "S3Client":
    """Cached client on the internal endpoint — server-side ops (thread-safe)."""
    global _client
    if _client is None:
        _client = _build_client(get_settings().s3_endpoint)
    return _client


def bounded_s3() -> "S3Client":
    """For a fetch that a request waits on (model serving): a stalled connection
    fails in seconds. `s3()` keeps botocore's longer limits for large transfers."""
    global _bounded_client
    if _bounded_client is None:
        _bounded_client = _build_client(
            get_settings().s3_endpoint,
            connect_timeout=3,
            read_timeout=5,
            retries={"total_max_attempts": 2},
        )
    return _bounded_client


def _presigner() -> "S3Client":
    """Client bound to the *browser-facing* endpoint, used only for presigning.

    In Docker/prod the API reaches storage at an internal host (e.g. minio:9000)
    the browser can't resolve. SigV4 signs the host, so a URL presigned with the
    internal client is both unreachable AND would fail signature validation if
    the host were swapped. We presign with the public endpoint instead; it falls
    back to s3_endpoint when unset (fine when API and browser share a host)."""
    global _presign_client
    if _presign_client is None:
        settings = get_settings()
        _presign_client = _build_client(settings.s3_public_endpoint or settings.s3_endpoint)
    return _presign_client


def reset_client() -> None:
    global _client, _presign_client
    _client = None
    _presign_client = None


@dataclass
class ObjectStat:
    key: str
    size_bytes: int
    content_type: str | None
    last_modified: datetime


def presign_put(
    bucket: Bucket,
    key: str,
    content_type: str,
    expires_seconds: int = DEFAULT_URL_TTL_SECONDS,
) -> str:
    """URL the browser PUTs bytes to. Content type is pinned into the signature."""
    return _presigner().generate_presigned_url(
        "put_object",
        Params={"Bucket": bucket, "Key": key, "ContentType": content_type},
        ExpiresIn=expires_seconds,
    )


def presign_get(
    bucket: Bucket,
    key: str,
    expires_seconds: int = DEFAULT_URL_TTL_SECONDS,
    download_name: str | None = None,
) -> str:
    params: dict[str, str] = {"Bucket": bucket, "Key": key}
    if download_name:
        params["ResponseContentDisposition"] = f'attachment; filename="{download_name}"'
    return _presigner().generate_presigned_url(
        "get_object", Params=params, ExpiresIn=expires_seconds
    )


async def stat_object(bucket: Bucket, key: str) -> ObjectStat | None:
    def _head() -> ObjectStat | None:
        try:
            head = s3().head_object(Bucket=bucket, Key=key)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return None
            raise
        return ObjectStat(
            key=key,
            size_bytes=head["ContentLength"],
            content_type=head.get("ContentType"),
            last_modified=head["LastModified"],
        )

    return await asyncio.to_thread(_head)


async def delete_object(bucket: Bucket, key: str) -> None:
    await asyncio.to_thread(lambda: s3().delete_object(Bucket=bucket, Key=key))


async def delete_prefix(bucket: Bucket, prefix: str) -> int:
    """Delete every object under a prefix (project cleanup). Returns count."""
    if not prefix or prefix == "/":
        raise ValueError("refusing to delete an empty prefix")

    def _delete_all() -> int:
        client = s3()
        deleted = 0
        paginator = client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            keys: list[ObjectIdentifierTypeDef] = [
                {"Key": obj["Key"]} for obj in page.get("Contents", []) if "Key" in obj
            ]
            if keys:
                client.delete_objects(Bucket=bucket, Delete={"Objects": keys})
                deleted += len(keys)
        return deleted

    return await asyncio.to_thread(_delete_all)


# --- Multipart uploads (resumable chunked uploads, FR-3.1) ----------------


def create_multipart_upload(bucket: Bucket, key: str, content_type: str) -> str:
    """Returns the S3 multipart upload id."""
    response = s3().create_multipart_upload(Bucket=bucket, Key=key, ContentType=content_type)
    return response["UploadId"]


def presign_upload_part(
    bucket: Bucket,
    key: str,
    upload_id: str,
    part_number: int,
    expires_seconds: int = 60 * 60,
) -> str:
    return _presigner().generate_presigned_url(
        "upload_part",
        Params={
            "Bucket": bucket,
            "Key": key,
            "UploadId": upload_id,
            "PartNumber": part_number,
        },
        ExpiresIn=expires_seconds,
    )


async def list_uploaded_parts(bucket: Bucket, key: str, upload_id: str) -> list[tuple[int, str]]:
    """Parts S3 already has for this multipart upload: [(part_number, etag), ...].
    Lets a resumed client skip parts it already sent, instead of re-uploading
    the whole file after a dropped connection or a page reload (FR-3.1)."""

    def _list() -> list[tuple[int, str]]:
        parts: list[tuple[int, str]] = []
        paginator = s3().get_paginator("list_parts")
        for page in paginator.paginate(Bucket=bucket, Key=key, UploadId=upload_id):
            for part in page.get("Parts", []):
                if "PartNumber" in part and "ETag" in part:
                    parts.append((part["PartNumber"], part["ETag"]))
        return parts

    return await asyncio.to_thread(_list)


async def complete_multipart_upload(
    bucket: Bucket, key: str, upload_id: str, parts: list[tuple[int, str]]
) -> None:
    """parts: [(part_number, etag), ...] in ascending part order."""

    def _complete() -> None:
        s3().complete_multipart_upload(
            Bucket=bucket,
            Key=key,
            UploadId=upload_id,
            MultipartUpload={
                "Parts": [{"PartNumber": n, "ETag": etag} for n, etag in sorted(parts)]
            },
        )

    await asyncio.to_thread(_complete)


async def abort_multipart_upload(bucket: Bucket, key: str, upload_id: str) -> None:
    def _abort() -> None:
        with contextlib.suppress(ClientError):
            s3().abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)

    await asyncio.to_thread(_abort)


async def download_to(bucket: Bucket, key: str, dest_path: str) -> None:
    await asyncio.to_thread(lambda: s3().download_file(bucket, key, dest_path))


async def list_keys(bucket: Bucket, prefix: str) -> list[str]:
    def _list() -> list[str]:
        keys: list[str] = []
        paginator = s3().get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            keys.extend(obj["Key"] for obj in page.get("Contents", []) if "Key" in obj)
        return keys

    return await asyncio.to_thread(_list)


async def upload_file(bucket: Bucket, key: str, path: str) -> None:
    await asyncio.to_thread(lambda: s3().upload_file(path, bucket, key))


async def put_json(bucket: Bucket, key: str, payload: object) -> None:
    import json

    body = json.dumps(payload, default=str).encode()
    await asyncio.to_thread(
        lambda: s3().put_object(
            Bucket=bucket, Key=key, Body=body, ContentType="application/json"
        )
    )


async def ping() -> None:
    """Lightweight reachability check for readiness probes (raises if unreachable)."""
    await asyncio.to_thread(lambda: s3().list_buckets())


def _browser_cors() -> "CORSConfigurationTypeDef":
    """CORS so the browser can PUT multipart parts directly and *read each part's
    ETag* (apps/web/src/lib/upload.ts). ETag is not a CORS-safelisted response
    header, so without it in ExposeHeaders the browser reads null and multipart
    completion fails. Prod bucket provisioning must set the same rule."""
    return {
        "CORSRules": [
            {
                "AllowedOrigins": list(get_settings().cors_origins),
                "AllowedMethods": ["GET", "PUT", "POST", "HEAD"],
                "AllowedHeaders": ["*"],
                "ExposeHeaders": ["ETag"],
                "MaxAgeSeconds": 3600,
            }
        ]
    }


async def ensure_buckets() -> None:
    """Create missing buckets + set browser-upload CORS + enable versioning
    (dev/CI convenience; prod uses provisioning). Versioning (R1.4, NFR-3)
    means an overwrite or delete through this app is recoverable — e.g. a
    dataset re-upload to the same key, or any object this app's own
    `delete_object`/`delete_prefix` removes — rather than losing the prior
    object permanently the moment a new one lands on the same key."""

    def _ensure() -> None:
        client = s3()
        for bucket in BUCKETS:
            try:
                client.head_bucket(Bucket=bucket)
            except ClientError:
                try:
                    client.create_bucket(Bucket=bucket)
                except ClientError:
                    logger.warning(
                        "could not create bucket",
                        extra={"extra_fields": {"bucket": bucket}},
                    )
            try:
                client.put_bucket_cors(Bucket=bucket, CORSConfiguration=_browser_cors())
            except ClientError:
                logger.warning(
                    "could not set bucket CORS (browser uploads may fail)",
                    extra={"extra_fields": {"bucket": bucket}},
                )
            try:
                client.put_bucket_versioning(
                    Bucket=bucket, VersioningConfiguration={"Status": "Enabled"}
                )
            except ClientError:
                logger.warning(
                    "could not enable bucket versioning",
                    extra={"extra_fields": {"bucket": bucket}},
                )

    await asyncio.to_thread(_ensure)
