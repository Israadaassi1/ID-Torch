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


def class_distribution_chart(class_counts: dict[str, int]) -> Chart:
    items = sorted(class_counts.items(), key=lambda kv: -kv[1])
    return bar_chart(
        "class_distribution",
        "Class distribution",
        [k for k, _ in items],
        [float(v) for _, v in items],
    )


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


# --- Images (zip archives, folder-per-class) --------------------------------


def profile_image_zip(path: Path) -> tuple[dict[str, Any], list[Finding], list[Chart]]:
    from PIL import Image

    findings: list[Finding] = []
    widths: list[int] = []
    heights: list[int] = []
    modes: dict[str, int] = {}
    corrupted: list[str] = []
    hashes: dict[str, list[str]] = {}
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
