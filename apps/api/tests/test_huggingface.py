"""Hugging Face datasets (datasets/huggingface.py): which files are chosen, and
what they are converted into. No network and no database."""

import csv
import io
import json
import threading
import zipfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from studio_api.datasets import huggingface
from studio_api.datasets.huggingface import Ref, convert, parse_ref, pick_config, pick_files
from studio_api.datasets.ingest import IngestError, analyze_file
from studio_api.datasets.pairs import pair_columns
from studio_api.jobs.runtime import JobCancelled
from studio_api.models import Modality

STRING = {"dtype": "string", "_type": "Value"}
INT = {"dtype": "int64", "_type": "Value"}
CLASSES = {"names": ["cat", "dog"], "_type": "ClassLabel"}


@pytest.mark.parametrize(
    ("text", "ref"),
    [
        ("ylecun/mnist", Ref("ylecun/mnist")),
        ("  squad ", Ref("squad")),
        ("https://huggingface.co/datasets/ylecun/mnist", Ref("ylecun/mnist")),
        ("https://huggingface.co/datasets/ylecun/mnist/tree/main", Ref("ylecun/mnist")),
        (
            "https://huggingface.co/datasets/nyu-mll/glue/viewer/sst2/validation?row=3",
            Ref("nyu-mll/glue", "sst2", "validation"),
        ),
        ("https://huggingface.co/datasets/nyu-mll/glue/viewer/sst2", Ref("nyu-mll/glue", "sst2")),
        ("https://huggingface.co/datasets/a/b/viewer/en%20US/train", Ref("a/b", "en US", "train")),
    ],
)
def test_a_name_or_a_link_is_read(text: str, ref: Ref) -> None:
    assert parse_ref(text) == ref


@pytest.mark.parametrize(
    "text",
    [
        "", "a/b/c", "../etc", "a/..", "a b/c", "https://example.com/datasets/a/b",
        "https://huggingface.co/ylecun/mnist", "https://huggingface.co.evil.com/datasets/a/b",
    ],
)
def test_anything_else_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="dataset"):
        parse_ref(text)


def _listing(*names: tuple[str, str], partial: bool = False) -> dict[str, Any]:
    files = [
        {"config": c, "split": s, "url": f"https://x/{c}/{s}/{i}.parquet", "size": 10}
        for i, (c, s) in enumerate(names)
    ]
    return {"parquet_files": files, "partial": partial}


def test_the_subset_is_the_one_asked_for_the_only_one_or_the_default() -> None:
    two = _listing(("a", "train"), ("b", "train"))["parquet_files"]
    assert pick_config(Ref("x", "b"), two) == "b"
    assert pick_config(Ref("x"), two[:1]) == "a"
    assert pick_config(Ref("x"), _listing(("a", "train"), ("default", "t"))["parquet_files"]) == (
        "default"
    )
    with pytest.raises(IngestError, match="several subsets: a, b"):
        pick_config(Ref("x"), two)
    with pytest.raises(IngestError, match="no subset 'c'. It has: a, b"):
        pick_config(Ref("x", "c"), two)
    with pytest.raises(IngestError, match="no converted copy"):
        pick_config(Ref("x"), [])


def test_the_split_is_the_one_asked_for_else_train_else_the_first() -> None:
    listing = _listing(("a", "test"), ("a", "train"), ("a", "train"), ("b", "train"))
    chosen = pick_files(Ref("x"), "a", listing)
    assert chosen.urls == ["https://x/a/train/1.parquet", "https://x/a/train/2.parquet"]
    assert chosen.size == 20
    assert pick_files(Ref("x", "a", "test"), "a", listing).size == 10
    assert pick_files(Ref("x"), "a", _listing(("a", "validation"))).size == 10
    with pytest.raises(IngestError, match="no split 'dev'. It has: test, train"):
        pick_files(Ref("x", "a", "dev"), "a", listing)


def test_a_dataset_hugging_face_cut_short_is_refused() -> None:
    with pytest.raises(IngestError, match="too large"):
        pick_files(Ref("x"), "a", _listing(("a", "train"), partial=True))


def _parquet(path: Path, **columns: list[Any]) -> Path:
    pq.write_table(pa.table(columns), path)
    return path


def _convert(
    tmp_path: Path, features: dict[str, Any], *files: Path, max_bytes: int = 10**9
) -> Path:
    return convert(list(files), features, tmp_path, max_bytes, threading.Event())


def _image(fmt: str, color: str = "red") -> dict[str, Any]:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format=fmt)
    return {"bytes": buffer.getvalue(), "path": "x"}


def test_images_become_a_folder_per_class(tmp_path: Path) -> None:
    features = {"image": {"_type": "Image"}, "label": CLASSES}
    a = _parquet(
        tmp_path / "a.parquet",
        image=[_image("PNG"), _image("JPEG"), _image("TIFF")], label=[0, 1, 1],
    )
    b = _parquet(tmp_path / "b.parquet", image=[_image("PNG"), _image("PNG")], label=[0, -1])

    path = _convert(tmp_path, features, a, b)

    with zipfile.ZipFile(path) as zf:
        # The unlabelled one is left out, and the TIFF is now a PNG.
        assert zf.namelist() == ["cat/1.png", "dog/2.jpeg", "dog/3.png", "cat/4.png"]
        for name in zf.namelist():
            Image.open(io.BytesIO(zf.read(name))).verify()
    modality, count, info = analyze_file(path)
    assert (modality, count, info["class_counts"]) == (Modality.image, 4, {"cat": 2, "dog": 2})


def test_images_without_a_class_are_kept_together(tmp_path: Path) -> None:
    file = _parquet(tmp_path / "a.parquet", image=[_image("PNG"), _image("PNG")])
    path = _convert(tmp_path, {"image": {"_type": "Image"}}, file)
    assert zipfile.ZipFile(path).namelist() == ["1.png", "2.png"]


def test_class_names_cannot_leave_their_folder_or_share_one(tmp_path: Path) -> None:
    names = ["../up", "a/b", "a:b", "A_B", "..", ""]
    file = _parquet(
        tmp_path / "a.parquet", image=[_image("PNG")] * 6, label=list(range(6))
    )
    features = {"image": {"_type": "Image"}, "label": {"names": names, "_type": "ClassLabel"}}
    path = _convert(tmp_path, features, file)
    folders = [n.split("/")[0] for n in zipfile.ZipFile(path).namelist()]
    assert folders == ["_up", "a_b", "a_b_2", "A_B_3", "_", "__2"]
    assert analyze_file(path)[1] == 6


def test_a_split_without_any_class_says_so(tmp_path: Path) -> None:
    file = _parquet(tmp_path / "a.parquet", image=[_image("PNG")], label=[-1])
    with pytest.raises(IngestError, match="no files with a class"):
        _convert(tmp_path, {"image": {"_type": "Image"}, "label": CLASSES}, file)
    file = _parquet(tmp_path / "b.parquet", text=["x"], label=[-1])
    with pytest.raises(IngestError, match="no rows with a class"):
        _convert(tmp_path, {"text": STRING, "label": CLASSES}, file)


def test_more_files_than_ingest_takes_are_refused_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(huggingface, "MAX_ZIP_ENTRIES", 2)
    file = _parquet(tmp_path / "a.parquet", image=[_image("PNG")] * 3)
    with pytest.raises(IngestError, match="has 3 files and the limit is 2"):
        _convert(tmp_path, {"image": {"_type": "Image"}}, file)
    assert not (tmp_path / "data.zip").exists()


def test_audio_gets_its_extension_from_its_content(tmp_path: Path) -> None:
    features = {"audio": {"_type": "Audio"}, "label": CLASSES}
    clips = [b"RIFF\x24\x00\x00\x00WAVEfmt ", b"fLaC\x00", b"ID3\x04", b"\xff\xfb\x90"]
    file = _parquet(
        tmp_path / "a.parquet", audio=[{"bytes": c, "path": None} for c in clips],
        label=[0, 1, 0, 1],
    )
    names = zipfile.ZipFile(_convert(tmp_path, features, file)).namelist()
    assert names == ["cat/1.wav", "dog/2.flac", "cat/3.mp3", "dog/4.mp3"]
    bad = _parquet(tmp_path / "b.parquet", audio=[{"bytes": b"OggS", "path": None}], label=[0])
    with pytest.raises(IngestError, match="not WAV, FLAC or MP3"):
        _convert(tmp_path, features, bad)


def test_labelled_text_becomes_what_the_text_trainer_reads(tmp_path: Path) -> None:
    file = _parquet(
        tmp_path / "a.parquet", idx=[1, 2, 3, 4], sentence=["é\n", "b", None, "d"],
        label=[0, 1, 1, -1],
    )
    path = _convert(tmp_path, {"idx": INT, "sentence": STRING, "label": CLASSES}, file)
    assert path.name == "data.jsonl"
    assert [json.loads(line) for line in path.read_text("utf-8").splitlines()] == [
        {"idx": 1, "text": "é\n", "label": "cat"}, {"idx": 2, "text": "b", "label": "dog"},
    ]
    assert analyze_file(path)[:2] == (Modality.text, 2)


def test_a_table_stays_a_table(tmp_path: Path) -> None:
    features = {
        "n": INT, "kind": CLASSES, "where": {"city": STRING}, "tags": [STRING],
        "raw": {"dtype": "binary", "_type": "Value"},
    }
    file = _parquet(
        tmp_path / "a.parquet", n=[1, None], kind=[1, -1], where=[{"city": "x,y"}, None],
        tags=[["a", "b"], None], raw=[b"1", b"2"],
    )
    path = _convert(tmp_path, features, file)
    with path.open(encoding="utf-8", newline="") as fh:
        assert list(csv.reader(fh)) == [
            ["n", "kind", "where.city", "tags"], ["1", "dog", "x,y", '["a", "b"]'],
            ["", "", "", ""],
        ]


def test_a_translation_can_train_a_text_to_text_model(tmp_path: Path) -> None:
    features = {"id": STRING, "translation": {"languages": ["en", "fr"], "_type": "Translation"}}
    file = _parquet(tmp_path / "a.parquet", id=["0"], translation=[{"en": "Yes", "fr": "Oui"}])
    path = _convert(tmp_path, features, file)
    assert path.read_text("utf-8").splitlines() == ["id,source,target", "0,Yes,Oui"]
    assert pair_columns(analyze_file(path)[2]) == ("source", "target")


def test_the_converted_size_is_limited(tmp_path: Path) -> None:
    # A few KB of Parquet can hold any amount of repeated text.
    file = _parquet(tmp_path / "a.parquet", n=["x" * 1000] * 5000)
    assert file.stat().st_size < 20_000
    with pytest.raises(IngestError, match="larger than"):
        _convert(tmp_path, {"n": STRING}, file, max_bytes=100_000)
    image = _parquet(tmp_path / "b.parquet", image=[_image("PNG")] * 5)
    with pytest.raises(IngestError, match="larger than"):
        _convert(tmp_path, {"image": {"_type": "Image"}}, image, max_bytes=100)


def test_unreadable_files_are_reported_without_the_details(tmp_path: Path) -> None:
    (tmp_path / "a.parquet").write_bytes(b"PAR1 not really")
    with pytest.raises(IngestError, match="could not be read"):
        _convert(tmp_path, {"n": STRING}, tmp_path / "a.parquet")
    file = _parquet(tmp_path / "b.parquet", other=[1])
    with pytest.raises(IngestError, match="could not be read"):
        _convert(tmp_path, {"image": {"_type": "Image"}}, file)


def test_a_cancel_stops_the_conversion(tmp_path: Path) -> None:
    stop = threading.Event()
    stop.set()
    file = _parquet(tmp_path / "a.parquet", n=[1])
    with pytest.raises(JobCancelled):
        convert([file], {"n": INT}, tmp_path, 10**9, stop)
