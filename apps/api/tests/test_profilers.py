"""Profiler tests (FR-3.3, FR-3.4): findings for a deliberately dirty CSV
and a mixed-quality image archive, through the full upload→ingest pipeline.
"""

import io
from typing import Any

import httpx
from PIL import Image

from helpers import make_project, make_user
from test_datasets import create_dataset, image_zip, upload_and_complete


def real_png(width: int = 4, height: int = 4, color: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


async def get_analysis(
    client: httpx.AsyncClient, headers: dict[str, str], version_id: str
) -> dict[str, Any]:
    r = await client.get(f"/api/v1/dataset-versions/{version_id}/analysis", headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


def kinds(analysis: dict[str, Any]) -> set[str]:
    return {f["kind"] for f in analysis["findings"]}


async def test_dirty_csv_produces_expected_findings(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "dirty")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "dirty")

        # 22 rows: id column (unique), constant column, leaky column
        # (label*2), sparse column (>50% null), imbalanced label (20:2),
        # and one duplicated row.
        rows = ["id,const,leaky,sparse,label"]
        for i in range(20):
            sparse = "1.5" if i < 5 else ""
            rows.append(f"{i},same,2,{sparse},a")
        rows.append("20,same,4,,b")
        rows.append("20,same,4,,b")  # duplicate of the previous row
        csv = ("\n".join(rows) + "\n").encode()

        r = await upload_and_complete(client, user["headers"], dataset["id"], "dirty.csv", csv)
        assert r.status_code == 200, r.text
        analysis = await get_analysis(client, user["headers"], r.json()["id"])

        assert {"missing_values", "duplicates", "constant_column", "class_imbalance",
                "target_leakage"} <= kinds(analysis)
        # id column: 21 unique over 22 rows (one dup) → not flagged id-like; fine.

        summary = analysis["summary"]
        assert summary["num_rows"] == 22
        assert summary["duplicate_rows"] == 1
        assert summary["label_column"] == "label"
        assert summary["class_counts"] == {"a": 20, "b": 2}
        assert summary["numeric_stats"]["leaky"]["min"] == 2.0
        assert summary["numeric_stats"]["leaky"]["max"] == 4.0

        # Precomputed charts (FR-4.1/4.2): manifest + payload via redirect.
        chart_keys = {c["key"] for c in analysis["viz_manifest"]["charts"]}
        assert "class_distribution" in chart_keys
        assert "hist_leaky" in chart_keys

        r = await client.get(
            f"/api/v1/dataset-versions/{r.json()['id']}/viz/class_distribution",
            headers=user["headers"],
        )
        assert r.status_code == 307
        location = r.headers["location"]
        async with httpx.AsyncClient() as raw:
            payload = (await raw.get(location)).json()
        assert payload["type"] == "bar"
        assert payload["labels"] == ["a", "b"]
        assert payload["values"] == [20.0, 2.0]


async def test_image_zip_profiling_corruption_duplicates_sizes(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "imgprof")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "imgs")

        good = real_png(8, 6)
        archive = image_zip(
            {
                "cats/a.png": good,
                "cats/b.png": good,  # byte-identical duplicate
                "cats/c.png": real_png(16, 12, (0, 255, 0)),
                "dogs/a.png": b"this is not a png",  # corrupted
            }
        )
        r = await upload_and_complete(client, user["headers"], dataset["id"], "imgs.zip", archive)
        assert r.status_code == 200, r.text
        analysis = await get_analysis(client, user["headers"], r.json()["id"])

        assert {"corrupted_files", "duplicates"} <= kinds(analysis)
        corrupted = next(f for f in analysis["findings"] if f["kind"] == "corrupted_files")
        assert corrupted["evidence"]["files"] == ["dogs/a.png"]

        summary = analysis["summary"]
        assert summary["profiled_images"] == 4
        assert summary["corrupted"] == 1
        assert summary["duplicate_groups"] == 1
        assert summary["width"]["min"] == 8.0 and summary["width"]["max"] == 16.0
        assert summary["modes"] == {"RGB": 3}


async def test_clean_dataset_has_no_warning_findings(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "clean")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "clean")

        rows = ["feature_a,feature_b,label"]
        rows += [f"{i},{i % 7},{'a' if i % 2 else 'b'}" for i in range(50)]
        csv = ("\n".join(rows) + "\n").encode()

        r = await upload_and_complete(client, user["headers"], dataset["id"], "clean.csv", csv)
        analysis = await get_analysis(client, user["headers"], r.json()["id"])
        severities = {f["severity"] for f in analysis["findings"]}
        assert "warning" not in severities and "critical" not in severities
