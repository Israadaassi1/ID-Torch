"""Hugging Face datasets (FR-3.2): what to download, and its conversion into a
file `ingest.analyze_file` and the trainers already understand.

Datasets on the Hub come in any format, but Hugging Face publishes a Parquet
copy of every public one with its column types and class names. Only that copy
is read, so neither `datasets` nor a dataset's own loading script is needed.

- an image or audio column becomes a folder-per-class zip;
- a text column with a class becomes JSONL with "text" and "label";
- anything else becomes a CSV; a pair of translations gets the columns
  "source" and "target", which text-to-text training looks for.

Rows whose class is not given (-1 or null) are left out of the first two.
"""

import csv
import io
import json
import re
import threading
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

from studio_api.datasets.ingest import IMAGE_EXTENSIONS, MAX_ZIP_ENTRIES, IngestError
from studio_api.jobs.runtime import JobCancelled

if TYPE_CHECKING:  # slow to import, and the API needs only parse_ref
    import pyarrow as pa

_HOSTS = {"huggingface.co", "www.huggingface.co", "hf.co"}
_NAME = re.compile(r"[A-Za-z0-9][\w.-]*")
_TEXT_COLUMNS = ("text", "sentence", "content", "review", "comment", "tweet")
_LABEL_COLUMNS = ("label", "labels", "class")
_BATCH_ROWS = 256
# One row group is decoded at a time, so this bounds the worker's memory.
MAX_ROW_GROUP_BYTES = 2 * 1024**3

Features = dict[str, Any]


@dataclass(frozen=True)
class Ref:
    dataset: str
    config: str | None = None
    split: str | None = None


@dataclass(frozen=True)
class Source:
    urls: list[str]
    size: int


def parse_ref(text: str) -> Ref:
    """`org/name`, or a link to the dataset's page. A link from its viewer
    (`.../viewer/<subset>/<split>`) also picks the subset and the split.
    ValueError for anything else; the message is for the user."""
    text = text.strip()
    path = text
    if "://" in text:
        url = urlsplit(text)
        if url.hostname not in _HOSTS or not url.path.startswith("/datasets/"):
            raise ValueError("That link does not lead to a dataset on huggingface.co.")
        path = url.path.removeprefix("/datasets/")
    parts = [unquote(part) for part in path.strip("/").split("/")]
    config = split = None
    if "viewer" in parts[1:3]:
        at = parts.index("viewer", 1)
        config, split, *_ = [*parts[at + 1 :], None, None]
        parts = parts[:at]
    elif "://" in text:
        parts = parts[:2]  # a file or another tab of the dataset's page
    if len(parts) > 2 or not all(_NAME.fullmatch(part) for part in parts):
        raise ValueError(
            "Use the dataset's full name, such as ylecun/mnist, or a link to its page."
        )
    return Ref("/".join(parts), config, split)


def pick_config(ref: Ref, files: list[dict[str, Any]]) -> str:
    configs = list(dict.fromkeys(str(f["config"]) for f in files))
    if not configs:
        raise IngestError("Hugging Face has no converted copy of this dataset.")
    if ref.config is not None:
        if ref.config not in configs:
            raise IngestError(f"it has no subset {ref.config!r}. It has: {_listed(configs)}.")
        return ref.config
    if len(configs) == 1:
        return configs[0]
    if "default" in configs:
        return "default"
    raise IngestError(
        f"it has several subsets: {_listed(configs)}. Open the one you want in the "
        "dataset viewer on huggingface.co and paste that link."
    )


def pick_files(ref: Ref, config: str, answer: dict[str, Any]) -> Source:
    """The Parquet files of one split: the one asked for, else "train", else
    the first."""
    files = [f for f in answer["parquet_files"] if f["config"] == config]
    splits = list(dict.fromkeys(str(f["split"]) for f in files))
    if not splits:
        raise IngestError("Hugging Face has no converted copy of this dataset.")
    split = ref.split or ("train" if "train" in splits else splits[0])
    if split not in splits:
        raise IngestError(f"it has no split {split!r}. It has: {_listed(splits)}.")
    if answer.get("partial"):
        raise IngestError(
            "it is too large: Hugging Face converts only the first part of it, and "
            "importing that would leave out the rest without saying so."
        )
    chosen = [f for f in files if f["split"] == split]
    return Source([str(f["url"]) for f in chosen], sum(int(f["size"]) for f in chosen))


def _listed(names: list[str]) -> str:
    shown = ", ".join(names[:20])
    return shown + (f" and {len(names) - 20} more" if len(names) > 20 else "")


def convert(
    files: list[Path], features: Features, directory: Path, max_bytes: int, stop: threading.Event
) -> Path:
    """Write `files` as data.zip, data.jsonl or data.csv in `directory`."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    try:
        for path in files:
            with pq.ParquetFile(path) as parquet:
                meta = parquet.metadata
                if any(
                    meta.row_group(i).total_byte_size > MAX_ROW_GROUP_BYTES
                    for i in range(meta.num_row_groups)
                ):
                    raise IngestError("its files are stored in blocks that are too large to read.")
        for kind, extension in (("Image", _image_extension), ("Audio", _audio_extension)):
            column = next((n for n, f in features.items() if _type(f) == kind), None)
            if column is not None:
                return _write_media(
                    files, features, column, extension, directory / "data.zip", max_bytes, stop
                )
        return _write_table(files, features, directory, max_bytes, stop)
    except (pa.ArrowException, KeyError) as exc:  # KeyError: a column it said it had
        raise IngestError("its Parquet files could not be read.") from exc


def _type(feature: Any) -> str | None:
    return feature.get("_type") if isinstance(feature, dict) else None


def _label_column(features: Features) -> str | None:
    """A column of class names, or one called "label" with simple values."""
    classes = [name for name, feature in features.items() if _type(feature) == "ClassLabel"]
    simple = [
        name for name, feature in features.items()
        if _type(feature) == "Value"
        and str(feature.get("dtype")).startswith(("int", "uint", "bool", "string", "large_string"))
    ]
    for names in (classes, simple):
        by_name = {name.lower(): name for name in names}
        for wanted in _LABEL_COLUMNS:
            if wanted in by_name:
                return by_name[wanted]
    return classes[0] if classes else None


def _labels(feature: Any) -> Callable[[Any], str | None]:
    """A value of that column as a class name; None when it is not given."""
    names = feature.get("names") if _type(feature) == "ClassLabel" else None

    def named(value: Any) -> str | None:
        if value is None:
            return None
        if names is None:
            return str(value)
        return str(names[value]) if 0 <= value < len(names) else None

    return named


def _batches(
    files: list[Path], stop: threading.Event, columns: list[str] | None = None
) -> Iterator["pa.RecordBatch"]:
    import pyarrow.parquet as pq

    for path in files:
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=_BATCH_ROWS, columns=columns):
                if stop.is_set():
                    raise JobCancelled()
                yield batch


def _too_large(max_bytes: int) -> IngestError:
    return IngestError(f"it is larger than {max_bytes // 1024**3} GB once converted.")


def _write_media(
    files: list[Path],
    features: Features,
    column: str,
    extension: Callable[[bytes], str | None],
    out: Path,
    max_bytes: int,
    stop: threading.Event,
) -> Path:
    import pyarrow.parquet as pq

    rows = 0
    for path in files:
        with pq.ParquetFile(path) as parquet:
            rows += parquet.metadata.num_rows
    if rows > MAX_ZIP_ENTRIES:
        raise IngestError(
            f"this split has {rows:,} files and the limit is {MAX_ZIP_ENTRIES:,}. "
            "Try a smaller split, such as the test split."
        )
    label = _label_column(features)
    class_of = _labels(features[label]) if label else None
    folders: dict[str, str] = {}
    size = written = index = 0
    # Media is compressed already, so the zip only stores it.
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:
        for batch in _batches(files, stop, [column, *([label] if label else [])]):
            for row in batch.to_pylist():
                index += 1
                data = (row[column] or {}).get("bytes")
                name = class_of(row[label]) if class_of and label else ""
                if not data or name is None:
                    continue
                suffix = extension(data)
                if suffix is None:
                    data, suffix = _as_png(data), ".png"
                size += len(data)
                if size > max_bytes:
                    raise _too_large(max_bytes)
                folder = f"{_folder(name, folders)}/" if class_of else ""
                zf.writestr(f"{folder}{index}{suffix}", data)
                written += 1
    if not written:
        raise IngestError(
            "this split has no files with a class. Try another split." if label
            else "its files are not included in the converted copy."
        )
    return out


def _folder(name: str, folders: dict[str, str]) -> str:
    """A folder name for a class: one path part, and not another class's."""
    if name not in folders:
        safe = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", name).strip(" .")[:100] or "_"
        taken = {folder.lower() for folder in folders.values()}
        unique, count = safe, 2
        while unique.lower() in taken:
            unique, count = f"{safe}_{count}", count + 1
        folders[name] = unique
    return folders[name]


def _image_extension(data: bytes) -> str | None:
    """None for a format training does not read, which is converted."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as image:
            suffix = f".{(image.format or '').lower()}"
    except Exception:  # noqa: BLE001 — kept: the profiler reports broken images
        return ".jpg"
    return suffix if suffix in IMAGE_EXTENSIONS else None


def _as_png(data: bytes) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.convert("RGB").save(buffer, format="PNG")
    except Exception as exc:  # noqa: BLE001 — whatever a decoder raises
        raise IngestError("one of its images could not be converted.") from exc
    return buffer.getvalue()


def _audio_extension(data: bytes) -> str:
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return ".wav"
    if data[:4] == b"fLaC":
        return ".flac"
    if data[:3] == b"ID3" or (data[0] == 0xFF and len(data) > 1 and data[1] & 0xE0 == 0xE0):
        return ".mp3"
    raise IngestError("its audio is not WAV, FLAC or MP3.")


def _write_table(
    files: list[Path], features: Features, directory: Path, max_bytes: int, stop: threading.Event
) -> Path:
    text = next(
        (n for wanted in _TEXT_COLUMNS for n, f in features.items()
         if n.lower() == wanted and _type(f) == "Value"
         and str(f.get("dtype")) in ("string", "large_string")),
        None,
    )
    label = _label_column(features)
    as_text = text is not None and text != label and (label is not None or len(features) == 1)
    renamed: dict[str, str] = {}
    if as_text and text is not None:
        renamed[text] = "text"
        if label is not None:
            renamed[label] = "label"
    elif not {"source", "target"} & features.keys():
        renamed = _translation_columns(features)
    named = {n: _labels(f) for n, f in features.items() if _type(f) == "ClassLabel"}

    out = directory / ("data.jsonl" if as_text else "data.csv")
    written = 0
    header: list[str] | None = None
    with out.open("w", encoding="utf-8", newline="") as fh:
        table = csv.writer(fh)
        for batch in _batches(files, stop):
            names, columns = _columns(batch, named)
            names = [renamed.get(name, name) for name in names]
            if header is None:
                header = names
                if not header:
                    raise IngestError("it has no columns that can be imported.")
                if not as_text:
                    table.writerow(header)
            elif names != header:
                raise IngestError("its files do not all have the same columns.")
            for row in zip(*columns, strict=True):
                if as_text:
                    values = dict(zip(names, row, strict=True))
                    if any(values[name] is None for name in renamed.values()):
                        continue
                    fh.write(json.dumps(values, default=str, ensure_ascii=False) + "\n")
                else:
                    table.writerow(row)
                written += 1
            fh.flush()
            if out.stat().st_size > max_bytes:
                raise _too_large(max_bytes)
    if not written:
        raise IngestError(
            "this split has no rows with a class. Try another split." if as_text and label
            else "this split is empty."
        )
    return out


def _translation_columns(features: Features) -> dict[str, str]:
    for name, feature in features.items():
        languages = feature.get("languages") if _type(feature) == "Translation" else None
        if languages and len(languages) == 2:
            return {f"{name}.{languages[0]}": "source", f"{name}.{languages[1]}": "target"}
    return {}


def _columns(
    batch: "pa.RecordBatch", named: dict[str, Callable[[Any], str | None]]
) -> tuple[list[str], list[list[Any]]]:
    """The batch as plain columns. A nested value becomes one column per field
    ("translation.en"), a list becomes JSON text, and binary data is dropped."""
    import pyarrow as pa

    table = pa.Table.from_batches([batch])
    while any(pa.types.is_struct(field.type) for field in table.schema):
        table = table.flatten()
    names: list[str] = []
    columns: list[list[Any]] = []
    for field, column in zip(table.schema, table.columns, strict=True):
        if pa.types.is_binary(field.type) or pa.types.is_large_binary(field.type):
            continue
        values = column.to_pylist()
        if field.name in named:
            values = [named[field.name](value) for value in values]
        elif pa.types.is_nested(field.type):
            values = [
                None if v is None else json.dumps(v, default=str, ensure_ascii=False)
                for v in values
            ]
        elif not (pa.types.is_primitive(field.type) and not pa.types.is_temporal(field.type)):
            values = [None if v is None else str(v) for v in values]
        names.append(field.name)
        columns.append(values)
    return names, columns
