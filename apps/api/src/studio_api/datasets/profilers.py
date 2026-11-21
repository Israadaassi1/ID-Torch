"""Per-modality dataset profilers (FR-3.3, FR-3.4).

Pure functions: local file → (summary, findings). Findings are typed:
    {kind, severity: info|warning|critical, message, evidence}
They feed the UI severity chips and the AI dataset report (2.5).
"""

import hashlib
import io
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

Finding = dict[str, Any]

LABEL_COLUMN_NAMES = {"label", "labels", "target", "class", "y", "category"}
IMBALANCE_RATIO_WARNING = 10.0
NULL_FRACTION_WARNING = 0.2
NULL_FRACTION_CRITICAL = 0.5
CORRELATION_LEAKAGE_THRESHOLD = 0.99
MAX_PROFILED_IMAGES = 5_000  # cap decode work on huge archives

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


def finding(kind: str, severity: str, message: str, **evidence: Any) -> Finding:
    return {"kind": kind, "severity": severity, "message": message, "evidence": evidence}


Chart = dict[str, Any]
MAX_HISTOGRAM_COLUMNS = 12
HISTOGRAM_BINS = 10


def bar_chart(key: str, title: str, labels: list[str], values: list[float]) -> Chart:
    return {"key": key, "type": "bar", "title": title, "labels": labels, "values": values}


def histogram_chart(key: str, title: str, values: Any) -> Chart | None:
    """values: numeric pandas Series; returns None when there's nothing to bin."""
    import numpy as np

    clean = values.dropna()
    if len(clean) == 0 or float(clean.min()) == float(clean.max()):
        return None
    counts, edges = np.histogram(clean, bins=HISTOGRAM_BINS)
    return {
        "key": key,
        "type": "histogram",
        "title": title,
        "bin_edges": [float(e) for e in edges],
        "counts": [int(c) for c in counts],
    }


MAX_CORRELATION_COLUMNS = 15


def correlation_matrix_chart(frame: Any, columns: list[str]) -> Chart | None:
    """Pairwise Pearson correlation across up to MAX_CORRELATION_COLUMNS
    numeric columns (R4.5) — a heatmap-shaped payload (ordered labels + a
    row-major matrix), the same raw numbers the leakage heuristic above
    already computes per-column against the label, just for every pair."""
    if len(columns) < 2:
        return None
    corr = frame[columns].corr()
    matrix = [[_safe_float(corr.loc[a, b]) or 0.0 for b in columns] for a in columns]
    return {
        "key": "correlation_matrix",
        "type": "heatmap",
        "title": "Feature correlation",
        "labels": columns,
        "matrix": matrix,
    }


def class_distribution_chart(class_counts: dict[str, int]) -> Chart:
    items = sorted(class_counts.items(), key=lambda kv: -kv[1])
    return bar_chart(
        "class_distribution",
        "Class distribution",
        [k for k, _ in items],
        [float(v) for _, v in items],
    )


MAX_GALLERY_CLASSES = 8
MAX_GALLERY_SAMPLES_PER_CLASS = 4
GALLERY_THUMBNAIL_PX = 64

GallerySamples = dict[str, list[dict[str, str]]]


def thumbnail_data_uri(data: bytes) -> str | None:
    """A small square-ish PNG preview of one image as a data: URI, or None if
    PIL can't decode it — a corrupted image is already reported as a finding,
    and a gallery is not where that gets repeated."""
    import base64

    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as img:
            thumb = img.convert("RGB")
            thumb.thumbnail((GALLERY_THUMBNAIL_PX, GALLERY_THUMBNAIL_PX))
            buffer = io.BytesIO()
            thumb.save(buffer, format="PNG")
    except Exception:  # noqa: BLE001 — any decode/convert failure simply has no preview
        return None
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def image_gallery_chart(samples: GallerySamples) -> Chart | None:
    """Sample thumbnails per class (R4.5, FR-4.1).

    The one chart type that shows the data itself rather than a statistic
    over it — the fastest way to notice that a class folder holds the wrong
    thing, or that images arrive rotated, padded or mislabelled, none of
    which any distribution chart can reveal.

    Capped hard on purpose: the payload is stored as JSON and fetched whole
    by the Data page, so this is at most MAX_GALLERY_CLASSES x
    MAX_GALLERY_SAMPLES_PER_CLASS thumbnails at GALLERY_THUMBNAIL_PX — a
    glance at the dataset, not a browsable gallery of it. Classes are
    ordered as encountered in the archive, which is the folder order the
    uploader already sees."""
    classes = [
        {"label": label, "samples": items} for label, items in samples.items() if items
    ]
    if not classes:
        return None
    return {
        "key": "image_gallery",
        "type": "gallery",
        "title": "Sample images",
        "classes": classes,
    }


# --- Time series (R4.5, FR-4.1) ---------------------------------------------

MAX_TIME_SERIES_SERIES = 4
MAX_TIME_SERIES_POINTS = 200
MIN_TIME_SERIES_POINTS = 5
TIME_AXIS_PARSE_FRACTION = 0.95
TIME_AXIS_DISTINCT_FRACTION = 0.9


def detect_time_column(frame: Any) -> tuple[str, Any] | None:
    """The dataset's time axis as (column name, parsed timestamps), or None.

    Deliberately conservative, because a column that merely *parses* as a
    date is not a time axis:

    * Numeric columns are never candidates. Pandas reads `3` as
      1970-01-01T00:00:00.000000003, so every id, count, year and rating
      column in the world "parses" — plotting against one would be
      nonsense dressed up as a trend.
    * A text column must look like a date before we pay to parse it:
      TIME_AXIS_PARSE_FRACTION of its non-null values must contain a
      date/time separator (-, / or :). That is the cheap gate in front of
      the whole-column to_datetime, and it also rejects bare years
      ("2019") and other numeric strings, which do parse but mean
      something else entirely.
    * TIME_AXIS_PARSE_FRACTION of those values must then actually parse,
      so a free-text column with a few dates in it loses.
    * The timestamps must be TIME_AXIS_DISTINCT_FRACTION distinct. A
      grouped dataset (one row per store per day) has a date column but
      no single trend; this chart plots rows as they are rather than
      aggregating them, so against a repeated axis it would draw a
      sawtooth and call it a trend. No chart beats that chart.

    The first qualifying column in column order wins — stable for a given
    file, rather than dependent on how anything happened to get ordered.
    """
    import pandas as pd

    for col in frame.columns:
        series = frame[col]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        if pd.api.types.is_datetime64_any_dtype(series):
            parsed = series
        else:
            present = series.dropna()
            if present.empty:
                continue
            date_like = present.astype(str).str.contains(r"[-/:]", regex=True, na=False)
            if float(date_like.mean()) < TIME_AXIS_PARSE_FRACTION:
                continue
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
            if int(parsed.notna().sum()) < TIME_AXIS_PARSE_FRACTION * len(present):
                continue
        usable = parsed.dropna()
        if len(usable) < MIN_TIME_SERIES_POINTS:
            continue
        if int(usable.nunique()) < TIME_AXIS_DISTINCT_FRACTION * len(usable):
            continue
        return str(col), parsed
    return None


def time_series_chart(frame: Any, numeric_columns: list[str]) -> Chart | None:
    """Numeric columns against the dataset's own time axis (FR-4.1's
    "time-series trends"), or None when there is no time axis — an empty
    trend chart is worse than no chart, because it implies there was
    something to plot.

    Capped like every other chart here: at most MAX_TIME_SERIES_SERIES
    series (more overlaid lines than the chart palette has colors is
    unreadable, and they share one un-normalized y axis) over at most
    MAX_TIME_SERIES_POINTS timestamps, evenly sampled with the first and
    last always kept so the span the chart claims is the real one. The
    payload is stored as JSON and fetched whole by the Data page, so an
    uncapped series over a million-row log would be the defect here, not
    the feature.
    """
    import numpy as np

    detected = detect_time_column(frame)
    if detected is None:
        return None
    column, timestamps = detected
    series_columns = [c for c in numeric_columns if c != column][:MAX_TIME_SERIES_SERIES]
    if not series_columns:
        return None

    ordered = frame[series_columns].copy()
    ordered[column] = timestamps
    ordered = ordered[ordered[column].notna()].sort_values(column)
    if len(ordered) < MIN_TIME_SERIES_POINTS:
        return None

    points_total = int(len(ordered))
    if points_total > MAX_TIME_SERIES_POINTS:
        spread = np.linspace(0, points_total - 1, MAX_TIME_SERIES_POINTS).round()
        ordered = ordered.iloc[np.unique(spread.astype(int))]

    return {
        "key": "time_series",
        "type": "timeseries",
        "title": f"Trends over {column}",
        "x_label": column,
        "timestamps": [stamp.isoformat() for stamp in ordered[column]],
        "series": [
            {"label": str(col), "values": [_safe_float(v) for v in ordered[col]]}
            for col in series_columns
        ],
        "points_total": points_total,
    }


# --- Feature-space projection (R4.5, FR-4.1) --------------------------------

MAX_PROJECTION_COLUMNS = 20
MAX_PROJECTION_POINTS = 500
MIN_PROJECTION_ROWS = 10
MAX_PROJECTION_LABELS = 8


def feature_projection_chart(
    frame: Any, numeric_columns: list[str], label_column: str | None
) -> Chart | None:
    """A 2-D PCA projection of the dataset's own numeric feature space —
    FR-4.1's "embedding projection", read for the dataset case.

    This is *not* the explainability view of the same name
    (explain/explain_script.py's `embedding_projection`, FR-11.4), which
    projects a trained model's penultimate-layer activations. At profiling
    time there is no model to ask, so the only thing honestly available
    here is the raw feature space — hence a separate key and a title that
    says which one this is. The two answer different questions ("does my
    data separate at all?" versus "did my model learn to separate it?")
    and must never be mistaken for each other.

    PCA, not t-SNE: it is deterministic (the same file always profiles to
    the same picture), it is linear in rows rather than quadratic, and it
    reports how much variance each axis actually carries — without that
    number a projection is a rorschach test. t-SNE on the ingest path
    would be a performance trap bought with no extra honesty.
    """
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    # The label is what the picture is colored by, so projecting it as a
    # feature would manufacture the very separation the chart is asked to
    # show. Constant columns go too: they carry no variance and would
    # divide by a zero standard deviation while standardizing.
    columns = [
        col
        for col in numeric_columns[:MAX_PROJECTION_COLUMNS]
        if col != label_column and float(frame[col].std() or 0) > 0
    ]
    if len(columns) < 2:
        return None  # a "projection" of a single axis is just that axis

    # Complete cases only: PCA has no answer for a missing value, and
    # imputing one would draw a point the dataset never contained. The row
    # counts travel with the payload so the page can say how much of the
    # dataset the picture actually speaks for.
    subset = frame[columns]
    complete = subset.notna().all(axis=1)
    matrix = subset[complete]
    if len(matrix) < MIN_PROJECTION_ROWS:
        return None

    # Standardized first: PCA on raw columns is dominated by whichever one
    # happens to be measured in the largest units, which is a property of
    # the unit and not of the data.
    scaled = StandardScaler().fit_transform(matrix.to_numpy(dtype="float64"))
    pca = PCA(n_components=2, random_state=0)
    coordinates = pca.fit_transform(scaled)

    labels: list[str | None] = [None] * len(matrix)
    if label_column is not None and label_column in frame.columns:
        candidate = frame.loc[complete, label_column]
        if int(candidate.nunique(dropna=True)) <= MAX_PROJECTION_LABELS:
            labels = [None if _is_missing(v) else str(v) for v in candidate]

    # Fitted on every complete row but drawn from at most
    # MAX_PROJECTION_POINTS of them: the fit is cheap and better for
    # having all the data, while the stored JSON is what needs the cap.
    keep: list[int] = list(range(len(matrix)))
    if len(matrix) > MAX_PROJECTION_POINTS:
        spread = np.linspace(0, len(matrix) - 1, MAX_PROJECTION_POINTS).round()
        keep = [int(i) for i in np.unique(spread.astype(int))]

    return {
        "key": "feature_projection",
        "type": "projection",
        "title": "Feature-space projection (PCA)",
        "columns": columns,
        "explained_variance": [
            round(float(ratio), 4) for ratio in pca.explained_variance_ratio_
        ],
        "points": [
            {
                "x": round(float(coordinates[i][0]), 4),
                "y": round(float(coordinates[i][1]), 4),
                "label": labels[i],
            }
            for i in keep
        ],
        "rows_total": int(len(frame)),
        "rows_used": int(len(matrix)),
    }


# --- Tabular ----------------------------------------------------------------


def profile_tabular(path: Path) -> tuple[dict[str, Any], list[Finding], list[Chart]]:
    import pandas as pd

    frame = pd.read_csv(path)
    findings: list[Finding] = []
    charts: list[Chart] = []
    num_rows = len(frame)

    # Missing values (per column).
    for col in frame.columns:
        null_fraction = float(frame[col].isna().mean())
        if null_fraction >= NULL_FRACTION_CRITICAL:
            findings.append(
                finding(
                    "missing_values", "critical",
                    f"Column '{col}' is {null_fraction:.0%} empty.",
                    column=str(col), null_fraction=null_fraction,
                )
            )
        elif null_fraction >= NULL_FRACTION_WARNING:
            findings.append(
                finding(
                    "missing_values", "warning",
                    f"Column '{col}' has {null_fraction:.0%} missing values.",
                    column=str(col), null_fraction=null_fraction,
                )
            )

    # Duplicate rows.
    duplicate_rows = int(frame.duplicated().sum())
    if duplicate_rows:
        severity = "warning" if duplicate_rows / num_rows > 0.01 else "info"
        findings.append(
            finding(
                "duplicates", severity,
                f"{duplicate_rows} duplicate rows ({duplicate_rows / num_rows:.1%}).",
                duplicate_rows=duplicate_rows,
            )
        )

    # Constant and ID-like columns.
    for col in frame.columns:
        unique = int(frame[col].nunique(dropna=True))
        if unique <= 1:
            findings.append(
                finding(
                    "constant_column", "warning",
                    f"Column '{col}' has a single value — it carries no signal.",
                    column=str(col),
                )
            )
        elif unique == num_rows and num_rows > 10:
            findings.append(
                finding(
                    "id_like_column", "info",
                    f"Column '{col}' is unique per row — likely an identifier; "
                    "exclude it from training.",
                    column=str(col),
                )
            )

    # Label column: imbalance + naive target-leakage heuristic (FR-3.4).
    label_column = next(
        (str(c) for c in frame.columns if str(c).lower() in LABEL_COLUMN_NAMES), None
    )
    class_counts: dict[str, int] | None = None
    if label_column is not None:
        series = frame[label_column]
        if series.nunique(dropna=True) <= 100:
            counts = series.value_counts(dropna=True)
            class_counts = {str(k): int(v) for k, v in counts.items()}
            if len(counts) >= 2 and counts.min() > 0:
                ratio = float(counts.max() / counts.min())
                if ratio >= IMBALANCE_RATIO_WARNING:
                    findings.append(
                        finding(
                            "class_imbalance", "warning",
                            f"Most common class outnumbers the rarest {ratio:.0f}:1 — "
                            "consider resampling or class weights.",
                            ratio=ratio, class_counts=class_counts,
                        )
                    )
        encoded = _numeric_encoding(series)
        if encoded is not None and float(encoded.std() or 0) > 0:
            numeric = frame.select_dtypes(include="number")
            for col in numeric.columns:
                if str(col) == label_column or float(numeric[col].std() or 0) == 0:
                    continue  # constant columns have no defined correlation
                corr = numeric[col].corr(encoded)
                if corr is not None and abs(float(corr)) >= CORRELATION_LEAKAGE_THRESHOLD:
                    findings.append(
                        finding(
                            "target_leakage", "warning",
                            f"Column '{col}' correlates almost perfectly with "
                            f"'{label_column}' (r={float(corr):.3f}) — possible leakage.",
                            column=str(col), correlation=float(corr),
                        )
                    )

    numeric_stats = {
        str(col): {
            "mean": _safe_float(frame[col].mean()),
            "std": _safe_float(frame[col].std()),
            "min": _safe_float(frame[col].min()),
            "max": _safe_float(frame[col].max()),
        }
        for col in frame.select_dtypes(include="number").columns
    }

    # Chart payloads (FR-4.1/4.2): precomputed here, rendered in the browser.
    if class_counts:
        charts.append(class_distribution_chart(class_counts))
    for col in list(frame.select_dtypes(include="number").columns)[:MAX_HISTOGRAM_COLUMNS]:
        chart = histogram_chart(f"hist_{col}", f"Distribution of {col}", frame[col])
        if chart is not None:
            charts.append(chart)
    numeric_columns = [str(c) for c in frame.select_dtypes(include="number").columns]
    corr_chart = correlation_matrix_chart(frame, numeric_columns[:MAX_CORRELATION_COLUMNS])
    if corr_chart is not None:
        charts.append(corr_chart)
    # Both return None when the data can't honestly support them (no time
    # axis; fewer than two varying numeric columns), so an unsuitable
    # dataset simply gets fewer charts rather than empty ones.
    trend_chart = time_series_chart(frame, numeric_columns)
    if trend_chart is not None:
        charts.append(trend_chart)
    projection_chart = feature_projection_chart(frame, numeric_columns, label_column)
    if projection_chart is not None:
        charts.append(projection_chart)

    summary = {
        "num_rows": num_rows,
        "num_columns": int(frame.shape[1]),
        "duplicate_rows": duplicate_rows,
        "label_column": label_column,
        "class_counts": class_counts,
        "numeric_stats": numeric_stats,
    }
    return summary, findings, charts


def _numeric_encoding(series: Any) -> Any | None:
    """Label series as numbers (as-is if numeric, category codes otherwise)."""
    import pandas as pd

    if pd.api.types.is_numeric_dtype(series):
        return series
    try:
        codes = series.astype("category").cat.codes
        return codes.where(codes >= 0)  # NaN back in place of missing
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> float | None:
    import math

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else result


def _is_missing(value: Any) -> bool:
    """True for anything pandas treats as absent (NaN, NaT, None).

    `pd.isna` on a list-like returns an array rather than a bool, which would
    be truthy-ambiguous; this is only ever called per scalar cell, so the
    bool() narrowing is correct here and keeps mypy --strict honest about it.
    """
    import pandas as pd

    return bool(pd.isna(value))


# --- Images (zip archives, folder-per-class) --------------------------------


def profile_image_zip(path: Path) -> tuple[dict[str, Any], list[Finding], list[Chart]]:
    from PIL import Image

    findings: list[Finding] = []
    widths: list[int] = []
    heights: list[int] = []
    modes: dict[str, int] = {}
    corrupted: list[str] = []
    hashes: dict[str, list[str]] = {}
    gallery: GallerySamples = {}
    profiled = 0

    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            entry = PurePosixPath(info.filename.replace("\\", "/"))
            if entry.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if profiled >= MAX_PROFILED_IMAGES:
                break
            profiled += 1
            data = zf.read(info)
            digest = hashlib.md5(data).hexdigest()
            hashes.setdefault(digest, []).append(info.filename)
            try:
                with Image.open(io.BytesIO(data)) as img:
                    width, height = img.size
                    modes[img.mode] = modes.get(img.mode, 0) + 1
                    img.verify()
                widths.append(width)
                heights.append(height)
                # Folder-per-class convention, same as ingest.py's own
                # class_counts derivation: cats/img1.png -> class "cats".
                label = entry.parts[-2] if len(entry.parts) >= 2 else "(root)"
                bucket = gallery.get(label)
                if bucket is None and len(gallery) < MAX_GALLERY_CLASSES:
                    bucket = gallery.setdefault(label, [])
                if bucket is not None and len(bucket) < MAX_GALLERY_SAMPLES_PER_CLASS:
                    thumbnail = thumbnail_data_uri(data)
                    if thumbnail is not None:
                        bucket.append({"name": info.filename, "thumbnail_png": thumbnail})
            except Exception:  # noqa: BLE001 — any decode failure = corrupted
                corrupted.append(info.filename)

    if corrupted:
        findings.append(
            finding(
                "corrupted_files",
                "critical" if len(corrupted) > profiled * 0.05 else "warning",
                f"{len(corrupted)} of {profiled} images failed to decode.",
                files=corrupted[:20],
            )
        )

    duplicate_groups = [files for files in hashes.values() if len(files) > 1]
    if duplicate_groups:
        total_dupes = sum(len(g) - 1 for g in duplicate_groups)
        findings.append(
            finding(
                "duplicates", "warning",
                f"{total_dupes} images are byte-identical copies of others.",
                groups=duplicate_groups[:10],
            )
        )

    summary = {
        "profiled_images": profiled,
        "corrupted": len(corrupted),
        "duplicate_groups": len(duplicate_groups),
        "width": _dist(widths),
        "height": _dist(heights),
        "modes": modes,
    }
    charts: list[Chart] = []
    if modes:
        charts.append(
            bar_chart(
                "color_modes", "Color modes",
                list(modes.keys()), [float(v) for v in modes.values()],
            )
        )
    gallery_chart = image_gallery_chart(gallery)
    if gallery_chart is not None:
        charts.append(gallery_chart)
    return summary, findings, charts


def image_class_findings(class_counts: dict[str, int]) -> list[Finding]:
    values = [v for v in class_counts.values() if v > 0]
    if len(values) >= 2 and min(values) > 0:
        ratio = max(values) / min(values)
        if ratio >= IMBALANCE_RATIO_WARNING:
            return [
                finding(
                    "class_imbalance", "warning",
                    f"Largest class has {ratio:.0f}x more images than the smallest — "
                    "consider augmentation or resampling.",
                    ratio=ratio, class_counts=class_counts,
                )
            ]
    return []


def _dist(values: list[int]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "max": None, "mean": None}
    return {
        "min": float(min(values)),
        "max": float(max(values)),
        "mean": float(sum(values) / len(values)),
    }


# --- Text -------------------------------------------------------------------


def profile_text_lines(path: Path) -> tuple[dict[str, Any], list[Finding], list[Chart]]:
    import pandas as pd

    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]
    findings: list[Finding] = []

    lengths = [len(line) for line in lines]
    unique = len(set(lines))
    duplicates = len(lines) - unique
    if lines and duplicates / len(lines) > 0.01:
        findings.append(
            finding(
                "duplicates", "warning",
                f"{duplicates} duplicate lines ({duplicates / len(lines):.1%}).",
                duplicate_lines=duplicates,
            )
        )

    summary = {
        "non_empty_lines": len(lines),
        "duplicate_lines": duplicates,
        "chars_per_line": _dist(lengths),
    }
    charts: list[Chart] = []
    if lengths:
        chart = histogram_chart(
            "hist_line_length", "Line length (chars)", pd.Series(lengths)
        )
        if chart is not None:
            charts.append(chart)
    return summary, findings, charts


# --- Content keys for the cross-split leakage check (R4.4, FR-3.4) ----------

ID_LIKE_MIN_ROWS = 10  # below this, "unique per row" is unremarkable
NORMALIZED_SIGNIFICANT_DIGITS = 6
_MISSING_SENTINEL = "\x00na"


def content_columns(frame: Any, label_column: str | None) -> tuple[list[str], list[str]]:
    """The columns that describe a row's *content*, and the ones left out.

    Two exclusions, both of which the check is useless without:

    * **The label.** A holdout row whose features were trained on is a leak
      whatever its label says, so keying on features alone is what makes
      the answer about leakage rather than about exact row equality.
    * **Identifier columns.** This matters more than it sounds: one `id`
      column that is unique per row makes *every* row's key unique, so an
      exact-match check would report zero duplicates on a dataset that is
      in fact half copies. Mirrors the `id_like_column` heuristic
      `profile_tabular` already reports, so the two never disagree about
      what looks like an identifier."""
    num_rows = len(frame)
    used: list[str] = []
    excluded: list[str] = []
    for col in frame.columns:
        name = str(col)
        if label_column is not None and name == label_column:
            excluded.append(name)
            continue
        unique = int(frame[col].nunique(dropna=True))
        if unique == num_rows and num_rows > ID_LIKE_MIN_ROWS:
            excluded.append(name)
            continue
        used.append(name)
    return used, excluded


def _normalize_cell(value: Any) -> str:
    """One cell as a comparison token.

    Rounding floats and folding string case/whitespace is how this reaches
    *near*-duplicates without any pairwise distance: `1.0000000001` and
    `1.0`, or `" Yes"` and `"yes"`, collapse to the same token, so rows that
    differ only by float noise or formatting group together. It does not
    reach semantic near-duplicates (a paraphrase, a resized image) — those
    need a real similarity metric and are not claimed here."""
    import pandas as pd

    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return _MISSING_SENTINEL
    if isinstance(value, str):
        return " ".join(value.split()).casefold()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{NORMALIZED_SIGNIFICANT_DIGITS}g}"
    return " ".join(str(value).split()).casefold()


def row_content_keys(frame: Any, columns: list[str]) -> list[str]:
    """One stable key per row, in the frame's own row order.

    That order is the contract: `splits.cross_split_leakage` buckets key `i`
    with `split_for_index(i, ...)`, and the trainer reads the same CSV with
    the same `pd.read_csv` call, so row order is index order on both sides.
    Hashed rather than kept as a tuple so a wide frame costs 32 bytes a row
    instead of growing with column count."""
    if not columns:
        return []
    keys: list[str] = []
    for row in frame[columns].itertuples(index=False, name=None):
        joined = "\x1f".join(_normalize_cell(cell) for cell in row)
        keys.append(hashlib.blake2b(joined.encode("utf-8"), digest_size=16).hexdigest())
    return keys


def tabular_content_keys(
    path: Path, label_column: str | None = None
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Read a CSV once and return (per-row content keys, per-row label values,
    what was keyed on).

    The labels come back alongside the keys rather than from a second read
    because a stratified version's buckets depend on them, and reading a
    multi-gigabyte CSV twice to answer one question is not worth the tidier
    signature. `label_column` overrides the name detection when the version
    already recorded which column it was stratified on."""
    import pandas as pd

    frame = pd.read_csv(path)
    if label_column is None or label_column not in frame.columns:
        label_column = next(
            (str(c) for c in frame.columns if str(c).lower() in LABEL_COLUMN_NAMES), None
        )
    used, excluded = content_columns(frame, label_column)
    labels = (
        [str(v) for v in frame[label_column].tolist()] if label_column is not None else []
    )
    meta = {
        "num_rows": int(len(frame)),
        "columns_used": used,
        "columns_excluded": excluded,
        "label_column": label_column,
    }
    return row_content_keys(frame, used), labels, meta
