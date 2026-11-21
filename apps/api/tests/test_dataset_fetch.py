"""Non-upload dataset sources (R4.1, datasets/fetch.py) — the parts
testable without a real network call or DB: URL/filename resolution, the
torchvision dataset allowlist, image-zip conversion (using
`torchvision.datasets.FakeData`, which needs no download), and
`create_dataset`'s validation rules."""

import uuid

import pytest
from torchvision.datasets import FakeData

from studio_api.datasets.fetch import (
    SUPPORTED_TORCHVISION_DATASETS,
    _filename_from_url,
    _resolve_torchvision_class,
    write_image_dataset_as_zip,
)
from studio_api.datasets.ingest import IngestError
from studio_api.datasets.service import AUTO_FETCH_SOURCES, create_dataset
from studio_api.errors import ApiError
from studio_api.models import DatasetSource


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


async def test_create_dataset_rejects_huggingface_source() -> None:
    with pytest.raises(ApiError, match="Hugging Face"):
        await create_dataset(
            None, uuid.uuid4(), uuid.uuid4(), "ds", DatasetSource.huggingface, "org/dataset",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("source", AUTO_FETCH_SOURCES)
async def test_create_dataset_requires_a_source_ref_for_auto_fetch_sources(
    source: DatasetSource,
) -> None:
    with pytest.raises(ApiError, match="source_ref"):
        await create_dataset(None, uuid.uuid4(), uuid.uuid4(), "ds", source, None)  # type: ignore[arg-type]
    with pytest.raises(ApiError, match="source_ref"):
        await create_dataset(None, uuid.uuid4(), uuid.uuid4(), "ds", source, "   ")  # type: ignore[arg-type]
