"""The two zip layouts that label more than a whole image, read in one place:
ingest recognises them here, and training gets its files from here.

    segmentation   images/<stem>.<ext> and masks/<stem>.png, pixel = class index
    detection      images plus one COCO annotations.json

Everything in the archive is untrusted: whatever is wrong is a LayoutError that
says what, and sizes are bounded before anything is decoded.
"""

import io
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from studio_api.datasets.profilers import IMAGE_EXTENSIONS

# schema_info["kind"] of a version with one of these layouts.
SEGMENTATION = "segmentation_masks"
DETECTION = "detection_coco"

MASK_EXTENSIONS = {".png", ".bmp"}  # lossless: a JPEG would change the indexes
ANNOTATIONS_NAME = "annotations.json"
MAX_ANNOTATIONS_BYTES = 32 * 1024**2
MAX_ANNOTATIONS = 500_000
MAX_BOXES_PER_IMAGE = 200
MAX_CATEGORIES = 200
MAX_MASK_CLASSES = 255
MAX_PIXELS = 50_000_000
MAX_IMAGE_BYTES = 64 * 1024**2  # one member, unpacked


class LayoutError(ValueError):
    """User-visible: the archive has one of the layouts, wrongly."""


@dataclass
class Layout:
    kind: str
    classes: list[str]
    # In a stable order. "image" (and "mask") name archive members; "boxes" are
    # [class, centre x, centre y, width, height], as shares of the image.
    items: list[dict[str, Any]]
    num_boxes: int = 0

    def schema_info(self, other_files: int) -> dict[str, Any]:
        info: dict[str, Any] = {
            "kind": self.kind,
            "classes": self.classes,
            "num_classes": len(self.classes),
            "other_files": other_files,
        }
        if self.kind == DETECTION:
            info["num_boxes"] = self.num_boxes
        return info


def _members(zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    """Files by path, without a single folder that wraps the whole archive."""
    found: dict[tuple[str, ...], zipfile.ZipInfo] = {}
    for info in zf.infolist():
        path = PurePosixPath(info.filename.replace("\\", "/"))
        if info.is_dir() or path.is_absolute() or ".." in path.parts:
            continue
        if any(part.startswith(".") or part == "__MACOSX" for part in path.parts):
            continue
        found[path.parts] = info
    roots = {parts[0] for parts in found}
    wrapped = (
        len(roots) == 1
        and not roots & {"images", "masks"}
        and all(len(parts) > 1 for parts in found)
    )
    return {"/".join(parts[1:] if wrapped else parts): info for parts, info in found.items()}


def _suffix(name: str) -> str:
    return PurePosixPath(name).suffix.lower()


def _read(zf: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int, what: str) -> bytes:
    if info.file_size > limit:
        raise LayoutError(f"{what} is larger than {limit // 1024**2} MB.")
    try:
        with zf.open(info) as src:
            return src.read(limit + 1)[:limit]
    except Exception as exc:  # noqa: BLE001 — a damaged or encrypted member
        raise LayoutError(f"{what} could not be read: {type(exc).__name__}") from exc


def _open_image(zf: zipfile.ZipFile, info: zipfile.ZipInfo, what: str) -> Any:
    """Opened, not yet decoded: its size is checked first."""
    from PIL import Image

    data = _read(zf, info, MAX_IMAGE_BYTES, what)
    try:
        image = Image.open(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise LayoutError(f"{what} is not an image that can be read.") from exc
    if image.width * image.height > MAX_PIXELS:
        raise LayoutError(f"{what} has more than {MAX_PIXELS:,} pixels.")
    return image


def read_layout(zf: zipfile.ZipFile) -> Layout | None:
    """None for an archive with neither layout (an image folder, say)."""
    members = _members(zf)
    return _segmentation(zf, members) or _detection(zf, members)


# --- Segmentation ------------------------------------------------------------


def _segmentation(zf: zipfile.ZipFile, members: dict[str, zipfile.ZipInfo]) -> Layout | None:
    sides: dict[str, dict[str, list[str]]] = {"images": {}, "masks": {}}
    for name in sorted(members):
        if _suffix(name) not in IMAGE_EXTENSIONS:
            continue
        side, _, rest = name.partition("/")
        if side not in sides or not rest:
            return None
        stem = rest[: -len(PurePosixPath(rest).suffix)]
        sides[side].setdefault(stem, []).append(name)
    images, masks = sides["images"], sides["masks"]
    if not images.keys() & masks.keys():
        return None  # two class folders that happen to have these names

    for side, found in sides.items():
        for stem, names in found.items():
            if len(names) > 1:
                raise LayoutError(f"{side}/ has more than one file named {stem!r}.")
    unpaired = sorted(images.keys() ^ masks.keys())
    if unpaired:
        raise LayoutError(
            f"{len(unpaired)} file(s) have no partner: every file in images/ needs a mask "
            f"with the same name in masks/ (first: {unpaired[0]!r})."
        )

    items = []
    highest = 0
    for stem in sorted(images):
        image, mask = images[stem][0], masks[stem][0]
        picture = _open_image(zf, members[image], image)
        highest = max(highest, _mask_top(zf, members[mask], mask, picture.size))
        items.append({"image": image, "mask": mask})
    classes = [str(i) for i in range(max(highest + 1, 2))]
    return Layout(SEGMENTATION, classes, items)


def _mask_top(
    zf: zipfile.ZipFile, info: zipfile.ZipInfo, name: str, size: tuple[int, int]
) -> int:
    """The highest class index in a mask, after checking it is one."""
    if _suffix(name) not in MASK_EXTENSIONS:
        raise LayoutError(f"{name}: masks must be PNG or BMP, which keep exact pixel values.")
    mask = _open_image(zf, info, name)
    if mask.mode not in ("1", "L", "P", "I", "I;16"):
        raise LayoutError(
            f"{name} is a {mask.mode} image. A mask has one channel whose pixel value is "
            "the class index (0, 1, 2, ...)."
        )
    if mask.size != size:
        raise LayoutError(f"{name} is {mask.size} pixels and its image is {size}.")
    try:
        extrema = mask.getextrema()
    except Exception as exc:  # noqa: BLE001 — a truncated file
        raise LayoutError(f"{name} could not be decoded.") from exc
    low, high = int(extrema[0]), int(extrema[1])
    if mask.mode == "1":
        high = int(high > 0)
    if low < 0 or high >= MAX_MASK_CLASSES:
        raise LayoutError(
            f"{name} has pixel value {high if high >= MAX_MASK_CLASSES else low}. Pixel values "
            f"are class indexes below {MAX_MASK_CLASSES}: save a black and white mask as 0 "
            "and 1, not 0 and 255."
        )
    return high


# --- Detection ---------------------------------------------------------------


def _detection(zf: zipfile.ZipFile, members: dict[str, zipfile.ZipInfo]) -> Layout | None:
    found: list[tuple[str, dict[str, Any]]] = []
    for name in sorted(members):
        if PurePosixPath(name).name.lower() != ANNOTATIONS_NAME:
            continue
        raw = _read(zf, members[name], MAX_ANNOTATIONS_BYTES, name)
        try:
            document = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            if "/" in name:
                continue  # some file among the class folders
            raise LayoutError(f"{name} is not valid JSON.") from exc
        keys = ("images", "annotations", "categories")
        if isinstance(document, dict) and all(isinstance(document.get(k), list) for k in keys):
            found.append((name, document))
    if not found:
        return None
    if len(found) > 1:
        raise LayoutError(f"The archive has {len(found)} COCO {ANNOTATIONS_NAME} files; keep one.")
    return _coco(zf, members, *found[0])


def _entries(document: dict[str, Any], key: str, limit: int) -> list[dict[str, Any]]:
    entries = document[key]
    if len(entries) > limit:
        raise LayoutError(f"annotations.json has more than {limit:,} {key}.")
    if not all(isinstance(entry, dict) for entry in entries):
        raise LayoutError(f"annotations.json: every entry of {key!r} must be an object.")
    return list(entries)


def _id(entry: dict[str, Any], key: str, what: str) -> int:
    value = entry.get(key)
    if type(value) is not int or not -(2**63) <= value < 2**63:
        raise LayoutError(f"annotations.json: {what} needs a whole-number {key!r}.")
    return value


def _coco(
    zf: zipfile.ZipFile,
    members: dict[str, zipfile.ZipInfo],
    annotations: str,
    document: dict[str, Any],
) -> Layout:
    names: dict[int, str] = {}
    for entry in _entries(document, "categories", MAX_CATEGORIES):
        number = _id(entry, "id", "a category")
        if number in names:
            raise LayoutError(f"annotations.json: category id {number} appears twice.")
        names[number] = str(entry.get("name", number))[:100]
    if not names:
        raise LayoutError("annotations.json lists no categories.")
    class_of = {number: index for index, number in enumerate(sorted(names))}

    pictures = [name for name in members if _suffix(name) in IMAGE_EXTENSIONS]
    by_basename: dict[str, list[str]] = {}
    for name in pictures:
        by_basename.setdefault(PurePosixPath(name).name, []).append(name)
    folder = annotations.rpartition("/")[0]
    prefix = f"{folder}/" if folder else ""

    images: dict[int, str] = {}
    for entry in _entries(document, "images", len(members)):
        number = _id(entry, "id", "an image")
        file_name = entry.get("file_name")
        if number in images or not isinstance(file_name, str):
            raise LayoutError("annotations.json: every image needs its own id and a file_name.")
        # Only ever a name the archive already has.
        same_name = by_basename.get(PurePosixPath(file_name).name, [])
        candidates = [f"{prefix}{file_name}", f"{prefix}images/{file_name}"]
        match = next((c for c in candidates if c in members and c in pictures), None)
        if match is None and len(same_name) == 1:
            match = same_name[0]
        if match is None:
            raise LayoutError(
                f"annotations.json names {file_name[:200]!r}, which is not an image "
                "in the archive."
            )
        images[number] = match
    if not images:
        raise LayoutError("annotations.json lists no images.")

    sizes = {
        number: _open_image(zf, members[name], name).size for number, name in images.items()
    }
    boxes: dict[int, list[list[float]]] = {number: [] for number in images}
    total = 0
    for entry in _entries(document, "annotations", MAX_ANNOTATIONS):
        image_id = _id(entry, "image_id", "an annotation")
        category = _id(entry, "category_id", "an annotation")
        if image_id not in images or category not in class_of:
            raise LayoutError(
                "annotations.json: an annotation names an image or category that is not listed."
            )
        if entry.get("iscrowd"):
            continue
        box = _box(entry.get("bbox"), sizes[image_id])
        if box is None:
            continue
        boxes[image_id].append([class_of[category], *box])
        total += 1
        if len(boxes[image_id]) > MAX_BOXES_PER_IMAGE:
            raise LayoutError(
                f"{images[image_id]} has more than {MAX_BOXES_PER_IMAGE} boxes."
            )
    if not total:
        raise LayoutError("annotations.json has no usable bounding boxes.")
    return Layout(
        DETECTION,
        [names[number] for number in sorted(names)],
        [
            {"image": images[number], "boxes": boxes[number]}
            for number in sorted(images, key=lambda n: (images[n], n))
        ],
        total,
    )


def _box(bbox: Any, size: tuple[int, int]) -> list[float] | None:
    """A COCO [x, y, width, height] in pixels as centre and size, as shares of
    the image; None when nothing of it lies inside, or it has no width or height
    (real exports contain a few such)."""
    if not (
        isinstance(bbox, list)
        and len(bbox) == 4
        and all(type(v) in (int, float) and abs(v) < 1e9 and math.isfinite(v) for v in bbox)
        and bbox[2] >= 0
        and bbox[3] >= 0
    ):
        raise LayoutError(
            "annotations.json: a bbox must be [x, y, width, height] with no negative size."
        )
    x, y, w, h = (float(v) for v in bbox)
    width, height = size
    left, top = max(x, 0.0), max(y, 0.0)
    right, bottom = min(x + w, float(width)), min(y + h, float(height))
    if right <= left or bottom <= top:
        return None
    return [
        (left + right) / 2 / width,
        (top + bottom) / 2 / height,
        (right - left) / width,
        (bottom - top) / height,
    ]


# --- Training files ----------------------------------------------------------


def extract_layout(zip_path: Path, dest: Path) -> None:
    """Writes dest/items.json and the files it names, under names of our own, so
    the trainer parses no archive and no annotations."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        layout = read_layout(zf)
        if layout is None:
            raise LayoutError("this dataset has no images/ and masks/ pairs or COCO annotations")
        members = _members(zf)
        items = []
        for index, item in enumerate(layout.items):
            written = dict(item)
            for key in ("image", "mask"):
                if key not in item:
                    continue
                name = f"{key}_{index}{_suffix(item[key])}"
                info = members[item[key]]
                (dest / name).write_bytes(_read(zf, info, MAX_IMAGE_BYTES, item[key]))
                written[key] = name
            items.append(written)
    (dest / "items.json").write_text(json.dumps(items), encoding="utf-8")
