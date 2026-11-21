"""Real per-row split assignment, and the cross-split leakage check (R4.4, FR-3.4/3.6).

`create_splits` (service.py) has always written `{seed, fractions,
strategy: "hash_by_index"}` as metadata on a new dataset version, but
nothing ever computed an actual per-row assignment from it — training ran
its own fresh random split every single run, completely ignoring any
splits a user configured. This module is the real `hash_by_index`
strategy: deterministic, needs no file I/O (unlike a stratified split,
which would need label values), so every row's bucket is computable from
nothing but its own index.

`training/train_script.py`'s three trainer templates carry an *inlined*
copy of `split_for_index` (they can import nothing from `studio_api` — see
that module's own docstring) that must compute bit-for-bit the same
bucket for the same (index, seed, fractions) — `tests/test_splits.py`
cross-checks the two copies directly rather than trusting them to stay in
sync by eye.
"""

import hashlib
from typing import Any


def hash_unit(index: int, seed: int) -> float:
    """(seed, index) -> a value in [0, 1), stable forever.

    Extracted so the stratified strategy below can reuse the *same* hash to
    order rows within a label group. Any change to these two lines silently
    reshuffles every existing dataset version's splits, so it must not
    change: `tests/test_splits.py` pins the values."""
    digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def bucket_for_value(value: float, fractions: dict[str, float]) -> str:
    """The first split whose cumulative fraction range covers `value`, in
    `fractions`' own iteration order."""
    name = next(iter(fractions))
    cumulative = 0.0
    for name, fraction in fractions.items():
        cumulative += fraction
        if value < cumulative:
            return name
    return name  # floating-point rounding at the very top of the range


def split_for_index(index: int, seed: int, fractions: dict[str, float]) -> str:
    """Hashes (seed, index) and buckets it — the same row always lands in the
    same bucket for a given seed, with no dependency on dataset size or row
    content, so splits stay stable across versions and across a
    resumed/rerun job."""
    return bucket_for_value(hash_unit(index, seed), fractions)


def split_counts(num_samples: int, seed: int, fractions: dict[str, float]) -> dict[str, int]:
    """The actual achieved size of each split for a dataset of this size —
    hashing is approximate by nature, so this is what a user sees rather
    than the configured fractions times `num_samples`, which can be
    slightly off, particularly for a small dataset."""
    counts = dict.fromkeys(fractions, 0)
    for index in range(num_samples):
        counts[split_for_index(index, seed, fractions)] += 1
    return counts


# --- Cross-split leakage (R4.4, FR-3.4) -------------------------------------
#
# A genuinely different question from assignment above. `split_for_index`
# hashes the *index*, so two rows with identical content hash independently
# and can land in different splits — which silently inflates every holdout
# metric, because the model is scored on rows it was trained on. Detecting
# that needs the actual row content, which is why this half could not be
# built alongside the assignment half.
#
# Deliberately exact, not approximate: the functions below group rows by an
# equality key the caller computes, so a reported leak is a fact about the
# data rather than a similarity score over a threshold. Near-duplicates are
# reached by *normalizing* the key (see profilers.content_columns) rather
# than by pairwise distance, which keeps this O(n) instead of O(n²) — a
# 500k-row dataset is 500k hashes, not 125 billion comparisons.

LEAKAGE_EXAMPLE_LIMIT = 5
LEAKAGE_CRITICAL_FRACTION = 0.01
TRAIN_SPLIT_NAME = "train"


def duplicate_groups(content_keys: list[str]) -> list[list[int]]:
    """Row indices sharing an identical content key, grouped.

    Groups keep first-appearance order and singletons are dropped, so the
    result is only the rows that have a twin somewhere."""
    by_key: dict[str, list[int]] = {}
    for index, key in enumerate(content_keys):
        by_key.setdefault(key, []).append(index)
    return [indices for indices in by_key.values() if len(indices) > 1]


def reference_split(fractions: dict[str, float]) -> str:
    """The split whose rows the model actually learns from.

    Named splits are arbitrary (R4.4 lifted the train/val/test restriction),
    so fall back to the largest fraction when there is no "train" — a leak
    only inflates a metric when the duplicate's twin was *trained* on, and
    with no train split named, the biggest one is the only honest guess."""
    if TRAIN_SPLIT_NAME in fractions:
        return TRAIN_SPLIT_NAME
    return max(fractions, key=lambda name: fractions[name])


def cross_split_leakage(
    content_keys: list[str],
    seed: int,
    fractions: dict[str, float],
    *,
    assignment: list[str] | None = None,
) -> dict[str, Any] | None:
    """Duplicate rows that straddle the split boundary.

    Returns None when no two rows share a content key — there is nothing to
    report, not a clean bill of health for a dataset that has duplicates
    which happen to sit inside one split (that case returns a report with
    `leaked_rows == 0`, which is a meaningfully different statement).

    `content_keys[i]` must describe the row the trainer sees at index `i`:
    the whole check is "which bucket did this row land in", so a key list in
    a different order than the trainer's own iteration reports leaks for the
    wrong rows.

    `assignment` is the version's actual per-row buckets. It defaults to the
    `hash_by_index` strategy, but a stratified version's rows are bucketed by
    label group instead — checking that one against hashed buckets would
    report leaks for rows that were never split that way at all."""
    groups = duplicate_groups(content_keys)
    if not groups:
        return None

    train = reference_split(fractions)
    splits = assignment or [split_for_index(i, seed, fractions) for i in range(len(content_keys))]
    if len(splits) != len(content_keys):
        raise ValueError("one split assignment per content key is required")

    spanning = 0
    leaked_rows = 0
    by_split: dict[str, int] = {}
    examples: list[dict[str, Any]] = []
    for indices in groups:
        buckets = {splits[i] for i in indices}
        if len(buckets) == 1:
            continue  # duplicated, but wholly inside one split: harmless here
        spanning += 1
        holdout = [i for i in indices if splits[i] != train] if train in buckets else []
        for index in holdout:
            leaked_rows += 1
            by_split[splits[index]] = by_split.get(splits[index], 0) + 1
        if len(examples) < LEAKAGE_EXAMPLE_LIMIT:
            examples.append(
                {
                    "rows": sorted(indices)[:10],
                    "splits": sorted(buckets),
                    "trained_on": train in buckets,
                }
            )

    return {
        "duplicate_groups": len(groups),
        "spanning_groups": spanning,
        "leaked_rows": leaked_rows,
        "train_split": train,
        "by_split": dict(sorted(by_split.items())),
        "num_rows": len(content_keys),
        "examples": examples,
    }


def leakage_severity(report: dict[str, Any]) -> str:
    """info / warning / critical for a `cross_split_leakage` report.

    `spanning_groups` without `leaked_rows` is only info: two holdout splits
    sharing a duplicate does not inflate anything the user reads, since
    neither row was trained on. Scaled by dataset size rather than a flat
    count, because 40 leaked rows means something very different in a
    1,000-row dataset than in a million-row one."""
    leaked = int(report["leaked_rows"])
    if leaked == 0:
        return "info"
    num_rows = max(int(report["num_rows"]), 1)
    if leaked / num_rows >= LEAKAGE_CRITICAL_FRACTION:
        return "critical"
    return "warning"


# --- Stratified assignment (R4.4, FR-3.6) -----------------------------------

STRATEGY_HASH = "hash_by_index"
STRATEGY_STRATIFIED = "stratified"
STRATEGIES = (STRATEGY_HASH, STRATEGY_STRATIFIED)


def stratified_splits(labels: list[str], seed: int, fractions: dict[str, float]) -> list[str]:
    """Per-row buckets that preserve each label's proportions in every split.

    The harder half of R4.4, and the reason it waited: `split_for_index`
    needs nothing but a row's position, while this needs every label up
    front — a row's bucket depends on how many rows share its label and
    where it falls among them. It is still computable from scratch wherever
    the labels are known, which is what keeps the design free of a stored
    per-row assignment table: the trainer reads the labels anyway, so it can
    recompute this exactly rather than being shipped a list of buckets.

    Within a label group, rows are ordered by the *same* `hash_unit` the
    index strategy uses (tie-broken by index, so even a hash collision is
    deterministic), then handed out by position. Position `j` of `m` is
    scored at `(j + 0.5) / m` rather than `j / m` so that the quotas round
    sensibly on small groups: a class with a single row scores 0.5 and lands
    in whichever split covers the middle — train, for any sane
    configuration — instead of always landing in the first split or always
    in the last. A class you hold out entirely is a class you cannot learn.
    """
    groups: dict[str, list[int]] = {}
    for index, label in enumerate(labels):
        groups.setdefault(str(label), []).append(index)

    assignment = [""] * len(labels)
    for indices in groups.values():
        ordered = sorted(indices, key=lambda i: (hash_unit(i, seed), i))
        size = len(ordered)
        for position, index in enumerate(ordered):
            assignment[index] = bucket_for_value((position + 0.5) / size, fractions)
    return assignment


def stratified_counts(
    labels: list[str], seed: int, fractions: dict[str, float]
) -> dict[str, dict[str, int]]:
    """Per-split, per-label achieved counts — what a user sees instead of the
    configured fractions, which quotas on small classes can only approximate."""
    counts: dict[str, dict[str, int]] = {name: {} for name in fractions}
    for label, bucket in zip(labels, stratified_splits(labels, seed, fractions), strict=True):
        per_label = counts[bucket]
        per_label[str(label)] = per_label.get(str(label), 0) + 1
    return counts


def assign_splits(
    num_rows: int,
    seed: int,
    fractions: dict[str, float],
    strategy: str,
    labels: list[str] | None = None,
) -> list[str]:
    """Every row's bucket under `strategy` — the one place that chooses
    between the two assignment algorithms, so a caller cannot silently check
    or report against the wrong one."""
    if strategy == STRATEGY_STRATIFIED:
        if labels is None or len(labels) != num_rows:
            raise ValueError("stratified splits need one label per row")
        return stratified_splits(labels, seed, fractions)
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown split strategy {strategy!r}")
    return [split_for_index(index, seed, fractions) for index in range(num_rows)]
