"""Profiler tests (FR-3.3, FR-3.4): findings for a deliberately dirty CSV
and a mixed-quality image archive, through the full upload→ingest pipeline.
"""

import io
from typing import Any
from urllib.parse import quote

import httpx
import pytest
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
        version_id = r.json()["id"]
        analysis = await get_analysis(client, user["headers"], version_id)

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
        assert "correlation_matrix" in chart_keys  # R4.5: id/leaky/sparse are numeric

        r = await client.get(
            f"/api/v1/dataset-versions/{version_id}/viz/class_distribution",
            headers=user["headers"],
        )
        assert r.status_code == 307
        location = r.headers["location"]
        async with httpx.AsyncClient() as raw:
            payload = (await raw.get(location)).json()
        assert payload["type"] == "bar"
        assert payload["labels"] == ["a", "b"]
        assert payload["values"] == [20.0, 2.0]

        r = await client.get(
            f"/api/v1/dataset-versions/{version_id}/viz/correlation_matrix",
            headers=user["headers"],
        )
        assert r.status_code == 307
        async with httpx.AsyncClient() as raw:
            corr_payload = (await raw.get(r.headers["location"])).json()
        assert corr_payload["type"] == "heatmap"
        assert set(corr_payload["labels"]) == {"id", "leaky", "sparse"}
        n = len(corr_payload["labels"])
        assert len(corr_payload["matrix"]) == n
        assert all(len(row) == n for row in corr_payload["matrix"])
        # The diagonal (a column against itself) is always perfect correlation.
        for i in range(n):
            assert corr_payload["matrix"][i][i] == pytest.approx(1.0)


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


# --- R4.5: correlation matrix chart (pure, no DB) ---------------------------


class TestCorrelationMatrixChart:
    def test_none_with_fewer_than_two_columns(self) -> None:
        import pandas as pd

        from studio_api.datasets.profilers import correlation_matrix_chart

        frame = pd.DataFrame({"a": [1, 2, 3]})
        assert correlation_matrix_chart(frame, ["a"]) is None
        assert correlation_matrix_chart(frame, []) is None

    def test_perfectly_correlated_columns_read_as_1_and_minus_1(self) -> None:
        import pandas as pd

        from studio_api.datasets.profilers import correlation_matrix_chart

        frame = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8], "c": [8, 6, 4, 2]})
        chart = correlation_matrix_chart(frame, ["a", "b", "c"])
        assert chart is not None
        assert chart["type"] == "heatmap"
        assert chart["labels"] == ["a", "b", "c"]
        # labels are ["a", "b", "c"], so row 0 is "a" against each column.
        row_a = chart["matrix"][0]
        assert row_a[0] == pytest.approx(1.0)  # diagonal
        assert row_a[1] == pytest.approx(1.0)  # a, b move together
        assert row_a[2] == pytest.approx(-1.0)  # a, c move oppositely

    def test_a_constant_column_degrades_to_zero_rather_than_nan_or_crashing(self) -> None:
        """Pandas reports an undefined (NaN) correlation against a
        zero-variance column — _safe_float's `or 0.0` fallback keeps the
        chart a plain, JSON-safe matrix of floats instead of a NaN that
        would corrupt it once serialized."""
        import math

        import pandas as pd

        from studio_api.datasets.profilers import correlation_matrix_chart

        frame = pd.DataFrame({"a": [1, 2, 3, 4], "const": [5, 5, 5, 5]})
        chart = correlation_matrix_chart(frame, ["a", "const"])
        assert chart is not None
        assert all(math.isfinite(v) for row in chart["matrix"] for v in row)
        const_idx = chart["labels"].index("const")
        assert chart["matrix"][const_idx][chart["labels"].index("a")] == 0.0
        assert chart["matrix"][const_idx][const_idx] == 1.0  # itself, even so


# --- Image gallery chart (R4.5, FR-4.1) ---------------------------------------
#
# Pure: builds a real zip on disk and calls the profiler directly, so these
# run without Postgres or MinIO. The chart they cover is the only one that
# carries the data itself rather than a statistic over it, so what matters is
# the caps holding and the thumbnails being real decodable PNGs.


def _write_zip(tmp_path: Any, entries: dict[str, bytes]) -> Any:
    path = tmp_path / "images.zip"
    path.write_bytes(image_zip(entries))
    return path


def _gallery(charts: list[dict[str, Any]]) -> dict[str, Any] | None:
    return next((c for c in charts if c["key"] == "image_gallery"), None)


def test_image_gallery_samples_each_class(tmp_path: Any) -> None:
    from studio_api.datasets import profilers

    entries = {
        f"{label}/{i}.png": real_png(200, 100, color)
        for label, color in (("cats", (255, 0, 0)), ("dogs", (0, 0, 255)))
        for i in range(3)
    }
    _summary, _findings, charts = profilers.profile_images(_write_zip(tmp_path, entries))

    gallery = _gallery(charts)
    assert gallery is not None
    assert gallery["type"] == "gallery"
    assert [c["label"] for c in gallery["classes"]] == ["cats", "dogs"]
    for class_entry in gallery["classes"]:
        assert len(class_entry["samples"]) == 3  # under the per-class cap
        for sample in class_entry["samples"]:
            assert sample["name"].startswith(class_entry["label"] + "/")
            prefix = "data:image/png;base64,"
            assert sample["thumbnail_png"].startswith(prefix)
            import base64

            raw = base64.b64decode(sample["thumbnail_png"][len(prefix):])
            assert raw[:8] == b"\x89PNG\r\n\x1a\n"  # real PNG bytes
            with Image.open(io.BytesIO(raw)) as thumb:
                # Aspect preserved, longest side clamped to the thumbnail box.
                assert max(thumb.size) == profilers.GALLERY_THUMBNAIL_PX
                assert thumb.size == (64, 32)


def test_image_gallery_shares_a_bounded_total_between_labels(tmp_path: Any) -> None:
    from studio_api.datasets import profilers

    png = real_png()
    entries = {
        f"class{label:03d}/{i}.png": png
        for label in range(100)  # CIFAR100
        for i in range(3)
    }
    _summary, _findings, charts = profilers.profile_images(_write_zip(tmp_path, entries))

    gallery = _gallery(charts)
    assert gallery is not None
    counts = [len(c["samples"]) for c in gallery["classes"]]
    assert len(counts) == 100  # nobody left out
    assert sum(counts) == profilers.MAX_GALLERY_IMAGES
    assert set(counts) == {1, 2}
    assert "classes_total" not in gallery


def test_image_gallery_says_when_labels_outnumber_the_slots(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio_api.datasets import profilers

    monkeypatch.setattr(profilers, "MAX_GALLERY_IMAGES", 3)
    png = real_png()
    entries = {f"class{label}/0.png": png for label in range(5)}
    _summary, _findings, charts = profilers.profile_images(_write_zip(tmp_path, entries))

    gallery = _gallery(charts)
    assert gallery is not None
    assert len(gallery["classes"]) == 3
    assert gallery["classes_total"] == 5


def test_image_gallery_reaches_a_rare_label_past_the_profiling_cap(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio_api.datasets import profilers

    monkeypatch.setattr(profilers, "MAX_PROFILED_IMAGES", 2)
    png = real_png()
    entries = {f"common/{i}.png": png for i in range(30)}
    entries["rare/broken.png"] = b"not an image"
    entries["rare/ok.png"] = png
    summary, _findings, charts = profilers.profile_images(_write_zip(tmp_path, entries))

    assert summary["profiled_images"] == 2
    gallery = _gallery(charts)
    assert gallery is not None
    by_label = {c["label"]: [s["name"] for s in c["samples"]] for c in gallery["classes"]}
    assert by_label["rare"] == ["rare/ok.png"]  # the broken one is stepped over
    assert len(by_label["common"]) == profilers.MAX_GALLERY_SAMPLES_PER_CLASS


def test_image_gallery_omits_images_it_cannot_decode(tmp_path: Any) -> None:
    """A corrupted file is already reported as a finding; it must not also
    become a broken thumbnail in the gallery."""
    from studio_api.datasets import profilers

    entries: dict[str, bytes] = {"good/1.png": real_png(), "bad/1.png": b"not an image at all"}
    _summary, findings, charts = profilers.profile_images(_write_zip(tmp_path, entries))

    assert "corrupted_files" in {f["kind"] for f in findings}
    gallery = _gallery(charts)
    assert gallery is not None
    assert [c["label"] for c in gallery["classes"]] == ["good"]


def test_image_gallery_chart_is_omitted_when_there_is_nothing_to_show() -> None:
    from studio_api.datasets import profilers

    assert profilers.image_gallery_chart({}) is None
    assert profilers.image_gallery_chart({"cats": []}) is None


# --- Time series + feature projection (R4.5, FR-4.1) --------------------------
#
# Pure: build a dataframe or CSV directly and call the profiler. The point of
# most of these is the *refusals* — both charts return None rather than render
# something misleading, and that judgement is the hard part, not the plotting.


def _frame(**columns: Any) -> Any:
    import pandas as pd

    return pd.DataFrame(columns)


def test_time_series_chart_plots_numeric_columns_against_a_date_column() -> None:
    import pandas as pd

    from studio_api.datasets import profilers

    frame = _frame(
        day=pd.date_range("2024-03-01", periods=30).astype(str).tolist(),
        sales=[float(i) for i in range(30)],
        visitors=[float(i) * 3 for i in range(30)],
    )
    chart = profilers.time_series_chart(frame, ["sales", "visitors"])

    assert chart is not None
    assert chart["type"] == "timeseries"
    assert chart["x_label"] == "day"
    assert chart["points_total"] == 30
    assert len(chart["timestamps"]) == 30
    assert [s["label"] for s in chart["series"]] == ["sales", "visitors"]
    # Sorted by time, so the first timestamp really is the earliest.
    assert chart["timestamps"] == sorted(chart["timestamps"])


def test_time_series_never_treats_a_numeric_column_as_a_time_axis() -> None:
    """The trap this guards: pandas reads the integer 3 as nanosecond epoch
    1970-01-01T00:00:00.000000003, so a year/id/count column "parses" as a
    date. Plotting against one would be nonsense presented as a trend."""
    from studio_api.datasets import profilers

    frame = _frame(
        year=list(range(2000, 2030)),
        measurement=[float(i) for i in range(30)],
        other=[float(i) * 2 for i in range(30)],
    )
    assert profilers.detect_time_column(frame) is None
    assert profilers.time_series_chart(frame, ["year", "measurement", "other"]) is None


def test_time_series_rejects_a_repeated_axis_from_grouped_data() -> None:
    """One row per store per day: a real date column, but no single trend —
    plotted as-is it draws a sawtooth and calls it a trend."""
    from studio_api.datasets import profilers

    days = [f"2024-05-{d:02d}" for d in range(1, 11) for _ in range(4)]
    frame = _frame(day=days, revenue=[float(i) for i in range(40)])
    assert profilers.detect_time_column(frame) is None


def test_time_series_caps_the_number_of_points_and_series() -> None:
    import pandas as pd

    from studio_api.datasets import profilers

    rows = profilers.MAX_TIME_SERIES_POINTS * 3
    columns: dict[str, Any] = {
        "ts": pd.date_range("2020-01-01", periods=rows, freq="h").astype(str).tolist()
    }
    for s in range(profilers.MAX_TIME_SERIES_SERIES + 3):
        columns[f"m{s}"] = [float(i + s) for i in range(rows)]
    frame = _frame(**columns)

    chart = profilers.time_series_chart(frame, [c for c in columns if c != "ts"])
    assert chart is not None
    assert len(chart["series"]) == profilers.MAX_TIME_SERIES_SERIES
    assert len(chart["timestamps"]) <= profilers.MAX_TIME_SERIES_POINTS
    # The real span is preserved even though the points were thinned.
    assert chart["points_total"] == rows
    for series in chart["series"]:
        assert len(series["values"]) == len(chart["timestamps"])


def test_feature_projection_excludes_the_label_and_reports_variance() -> None:
    """Projecting the label as a feature would manufacture the separation the
    chart is asked to reveal, so it must never appear in `columns`."""
    import numpy as np

    from studio_api.datasets import profilers

    rng = np.random.default_rng(0)
    frame = _frame(
        a=rng.normal(size=50).tolist(),
        b=rng.normal(size=50).tolist(),
        target=[float(i % 2) for i in range(50)],
    )
    chart = profilers.feature_projection_chart(frame, ["a", "b", "target"], "target")

    assert chart is not None
    assert chart["type"] == "projection"
    assert chart["columns"] == ["a", "b"]  # label excluded
    assert len(chart["explained_variance"]) == 2
    assert all(0.0 <= v <= 1.0 for v in chart["explained_variance"])
    assert chart["rows_used"] == 50
    assert {p["label"] for p in chart["points"]} == {"0.0", "1.0"}


def test_feature_projection_declines_when_there_is_nothing_to_project() -> None:
    from studio_api.datasets import profilers

    # One varying column plus a constant one: a "projection" of a single axis
    # is just that axis, and the constant column has no variance to scale by.
    frame = _frame(
        only=[float(i) for i in range(20)],
        constant=[7.0] * 20,
        label=["a"] * 20,
    )
    assert profilers.feature_projection_chart(frame, ["only", "constant"], "label") is None


def test_profile_tabular_emits_both_new_charts(tmp_path: Any) -> None:
    """The wiring test: both functions existed as dead code until they were
    called from profile_tabular, which is the only path that reaches storage."""
    from studio_api.datasets import profilers

    lines = ["day,sales,visitors,label"]
    for i in range(30):
        label = "a" if i % 2 else "b"
        # Valid calendar stamps: hour must stay under 24, or 95% of the column
        # fails to parse and the time axis is (correctly) refused.
        stamp = f"2024-04-{i // 24 + 1:02d}T{i % 24:02d}:00:00"
        lines.append(f"{stamp},{i * 1.5},{i * 2.5},{label}")
    csv = tmp_path / "trend.csv"
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    _summary, _findings, charts = profilers.profile_tabular(csv)
    by_key = {c["key"]: c for c in charts}

    assert "time_series" in by_key, sorted(by_key)
    assert "feature_projection" in by_key, sorted(by_key)
    assert by_key["time_series"]["x_label"] == "day"


async def test_chart_of_a_column_with_spaces_and_dots_can_be_fetched(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "iris")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "iris")
        csv = b"sepal length (cm),petal.width\n5.1,0.2\n4.9,0.4\n6.3,1.8\n"
        r = await upload_and_complete(client, user["headers"], dataset["id"], "i.csv", csv)
        assert r.status_code == 200, r.text
        version_id = r.json()["id"]
        analysis = await get_analysis(client, user["headers"], version_id)
        keys = [c["key"] for c in analysis["viz_manifest"]["charts"] if c["type"] == "histogram"]
        assert keys == ["hist_sepal length (cm)", "hist_petal.width"]
        for key in keys:
            r = await client.get(
                f"/api/v1/dataset-versions/{version_id}/viz/{quote(key, safe='')}",
                headers=user["headers"],
            )
            assert r.status_code == 307, r.text


async def test_chart_of_a_column_with_a_slash_can_be_fetched(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "speed")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "speed")
        r = await upload_and_complete(
            client, user["headers"], dataset["id"], "s.csv", b"km/h\n10\n20\n35\n"
        )
        assert r.status_code == 200, r.text
        base = f"/api/v1/dataset-versions/{r.json()['id']}"
        r = await client.get(f"{base}/viz/hist_km%2Fh", headers=user["headers"])
        assert r.status_code == 307, r.text
        async with httpx.AsyncClient() as raw:
            assert (await raw.get(r.headers["location"])).json()["key"] == "hist_km/h"
        # Only keys in the manifest reach storage, and siblings still route.
        r = await client.get(f"{base}/viz/hist_km%2F..%2Fsecret", headers=user["headers"])
        assert r.json()["error"]["message"] == "Chart not found."
        assert (await client.get(f"{base}/analysis", headers=user["headers"])).status_code == 200


def test_image_gallery_stops_after_a_bounded_number_of_decodes(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio_api.datasets import profilers

    tried: list[bytes] = []
    monkeypatch.setattr(profilers, "thumbnail_data_uri", tried.append)  # always fails
    monkeypatch.setattr(profilers, "MAX_GALLERY_DECODES", 5)
    entries = {f"class{label}/{i}.png": real_png() for label in range(10) for i in range(4)}
    profilers.profile_images(_write_zip(tmp_path, entries))

    assert len(tried) == 5
