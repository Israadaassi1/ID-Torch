"""Versioned splits tests (FR-3.6, FR-3.7), and real per-row split
assignment (R4.4)."""

import json
import runpy
from collections.abc import Callable
from pathlib import Path
from typing import cast

import httpx
import pytest

from helpers import make_project, make_user
from studio_api.datasets.splits import (
    hash_unit,
    split_counts,
    split_for_index,
    stratified_counts,
    stratified_splits,
)
from studio_api.storage import service as storage
from studio_api.training.train_script import TRAIN_TABULAR
from test_datasets import create_dataset, upload_and_complete

CSV = b"a,label\n1,x\n2,y\n3,x\n4,y\n"


async def test_splits_create_new_immutable_version(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "splitter")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "splitme")
        r = await upload_and_complete(client, user["headers"], dataset["id"], "d.csv", CSV)
        v1 = r.json()

        r = await client.post(
            f"/api/v1/dataset-versions/{v1['id']}/splits",
            json={
                "train": {"fraction": 0.8},
                "val": {"fraction": 0.1},
                "test": {"fraction": 0.1},
                "seed": 7,
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        v2 = r.json()
        assert v2["version"] == v1["version"] + 1
        assert v2["status"] == "ready"
        assert v2["splits"]["seed"] == 7
        assert v2["splits"]["fractions"] == {"train": 0.8, "val": 0.1, "test": 0.1}
        assert v2["num_samples"] == v1["num_samples"]

        # v1 is untouched (immutability).
        r = await client.get(f"/api/v1/dataset-versions/{v1['id']}", headers=user["headers"])
        assert r.json()["splits"] is None

        # Analysis carried forward to the new version.
        r = await client.get(
            f"/api/v1/dataset-versions/{v2['id']}/analysis", headers=user["headers"]
        )
        assert r.status_code == 200
        assert r.json()["summary"]["num_rows"] == 4


async def test_split_versions_serve_the_charts_of_their_source(
    client: httpx.AsyncClient,
) -> None:
    csv = b"a,b,label\n" + b"".join(f"{i},{i * i},{'xy'[i % 2]}\n".encode() for i in range(12))
    body = {
        "train": {"fraction": 0.8},
        "val": {"fraction": 0.1},
        "test": {"fraction": 0.1},
        "seed": 7,
    }
    async with client, httpx.AsyncClient() as raw:
        user = await make_user(client, "splitcharts")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "charted")
        r = await upload_and_complete(client, user["headers"], dataset["id"], "d.csv", csv)
        ids = [r.json()["id"]]
        for _ in range(2):  # a split, then a split of the split
            r = await client.post(
                f"/api/v1/dataset-versions/{ids[-1]}/splits", json=body, headers=user["headers"]
            )
            assert r.status_code == 201, r.text
            ids.append(r.json()["id"])

        async def chart(version_id: str, key: str) -> httpx.Response:
            url = f"/api/v1/dataset-versions/{version_id}/viz/{key}"
            return await client.get(url, headers=user["headers"])

        r = await client.get(
            f"/api/v1/dataset-versions/{ids[-1]}/analysis", headers=user["headers"]
        )
        keys = [c["key"] for c in r.json()["viz_manifest"]["charts"]]
        assert "feature_projection" in keys
        for version_id in ids:
            for key in keys:
                r = await chart(version_id, key)
                assert r.status_code == 307, r.text
                stored = await raw.get(r.headers["location"])
                assert stored.status_code == 200, stored.text
                assert stored.json()["key"] == key

        r = await chart(ids[-1], "no_such_chart")
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "resource.not_found"
        await storage.delete_object("viz", f"{ids[0]}/{keys[0]}.json")
        assert (await chart(ids[-1], keys[0])).status_code == 404


async def test_split_fraction_validation(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "badsplit")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid)
        r = await upload_and_complete(client, user["headers"], dataset["id"], "d.csv", CSV)
        version_id = r.json()["id"]

        r = await client.post(
            f"/api/v1/dataset-versions/{version_id}/splits",
            json={
                "train": {"fraction": 0.8},
                "val": {"fraction": 0.1},
                "test": {"fraction": 0.2},  # sums to 1.1
            },
            headers=user["headers"],
        )
        assert r.status_code == 422
        assert "sum to 1.0" in r.json()["error"]["message"]


# --- R4.4: real per-row split assignment --------------------------------
#
# Before this, `create_splits` above wrote {seed, fractions} as pure
# metadata — nothing ever computed an actual per-row assignment from it,
# and training ran its own fresh random split every run regardless. Two
# things need checking: studio_api/datasets/splits.py's pure functions,
# and that train_script.py's *inlined* copy of the same algorithm (it can
# import nothing from studio_api — see that module's own docstring)
# computes bit-for-bit the same answer. The inlined copy is loaded via
# `runpy.run_path` with a non-"__main__" run name, so the template's own
# top-level code (which defines the functions) runs without also kicking
# off main() — the real generated file, not a hand-copied duplicate that
# could silently drift from it.

FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}


class TestSplitForIndex:
    def test_is_deterministic_for_the_same_inputs(self) -> None:
        results = [split_for_index(i, seed=42, fractions=FRACTIONS) for i in range(5)]
        again = [split_for_index(i, seed=42, fractions=FRACTIONS) for i in range(5)]
        assert results == again

    def test_only_ever_returns_a_configured_bucket_name(self) -> None:
        for i in range(500):
            assert split_for_index(i, seed=1, fractions=FRACTIONS) in FRACTIONS

    def test_a_different_seed_reshuffles_the_assignment(self) -> None:
        a = [split_for_index(i, seed=1, fractions=FRACTIONS) for i in range(200)]
        b = [split_for_index(i, seed=2, fractions=FRACTIONS) for i in range(200)]
        assert a != b

    def test_roughly_matches_the_configured_fractions_at_scale(self) -> None:
        counts = split_counts(20_000, seed=7, fractions=FRACTIONS)
        assert counts["train"] / 20_000 == pytest.approx(0.7, abs=0.02)
        assert counts["val"] / 20_000 == pytest.approx(0.15, abs=0.02)
        assert counts["test"] / 20_000 == pytest.approx(0.15, abs=0.02)
        assert sum(counts.values()) == 20_000


class TestSplitCounts:
    def test_counts_sum_to_num_samples(self) -> None:
        counts = split_counts(137, seed=3, fractions=FRACTIONS)
        assert sum(counts.values()) == 137

    def test_every_configured_bucket_appears_even_if_empty(self) -> None:
        counts = split_counts(1, seed=0, fractions=FRACTIONS)
        assert set(counts) == set(FRACTIONS)


def _load_train_script_functions(tmp_path: Path) -> dict[str, object]:
    """Writes the real TRAIN_TABULAR template to disk and executes its
    top-level code (defining _split_for_index/_split_indices among other
    things) without running main() — run_name isn't "__main__", so the
    template's own `if __name__ == "__main__": main()` guard stays closed."""
    (tmp_path / "config.json").write_text(json.dumps({"entrypoint": "model.py:Net"}))
    (tmp_path / "train.py").write_text(TRAIN_TABULAR, encoding="utf-8")
    import os

    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        return runpy.run_path(str(tmp_path / "train.py"), run_name="loaded_for_testing")
    finally:
        os.chdir(cwd)


def test_the_inlined_copy_in_train_script_matches_splits_py_bit_for_bit(
    tmp_path: Path,
) -> None:
    namespace = _load_train_script_functions(tmp_path)
    inlined_split_for_index = cast(
        Callable[[int, int, dict[str, float]], str], namespace["_split_for_index"]
    )

    for seed in (1, 42, 999):
        for index in range(0, 300, 7):
            assert inlined_split_for_index(index, seed, FRACTIONS) == split_for_index(
                index, seed, FRACTIONS
            ), f"diverged at seed={seed} index={index}"


def test_the_inlined_split_indices_honors_configured_splits_and_excludes_test(
    tmp_path: Path,
) -> None:
    namespace = _load_train_script_functions(tmp_path)
    split_indices = cast(
        Callable[[int, int, float, dict[str, object] | None], tuple[list[int], list[int]]],
        namespace["_split_indices"],
    )

    n = 300
    splits_cfg = {"seed": 11, "fractions": FRACTIONS}
    train_idx, val_idx = split_indices(n, 42, 0.2, splits_cfg)

    expected_counts = split_counts(n, seed=11, fractions=FRACTIONS)
    assert len(train_idx) == expected_counts["train"]
    assert len(val_idx) == expected_counts["val"]
    # "test" rows are held out of training entirely — neither bucket.
    assert len(train_idx) + len(val_idx) < n
    assert set(train_idx).isdisjoint(val_idx)
    # The run's own seed/val_fraction (42, 0.2) must be ignored in favor of
    # the configured splits' own seed (11) — a different outcome than the
    # fallback random-split path would have produced.
    fallback_train, fallback_val = split_indices(n, 42, 0.2, None)
    assert (sorted(train_idx), sorted(val_idx)) != (sorted(fallback_train), sorted(fallback_val))


def test_falls_back_to_a_fresh_random_split_when_no_splits_are_configured(
    tmp_path: Path,
) -> None:
    """Every dataset version that predates this feature (or never called
    create_splits) must train exactly as it always did."""
    namespace = _load_train_script_functions(tmp_path)
    split_indices = cast(
        Callable[[int, int, float, dict[str, object] | None], tuple[list[int], list[int]]],
        namespace["_split_indices"],
    )

    train_idx, val_idx = split_indices(100, 5, 0.25, None)
    assert len(val_idx) == 25
    assert len(train_idx) == 75
    assert set(train_idx) | set(val_idx) == set(range(100))


# --- R4.4: stratified splits (FR-3.6) ------------------------------------
#
# The other half of R4.4, and the harder one the 2026-10-03 scoping note
# anticipated: `split_for_index` needs nothing but a row's position, while
# a stratified split needs every label up front, because a row's bucket
# depends on how many rows share its label and where it falls among them.
# It is still recomputable from scratch wherever the labels are known,
# which is what keeps the design free of a stored per-row assignment
# table — and what makes the inlined-copy cross-check below the test that
# matters most.

IMBALANCED = ["a"] * 100 + ["b"] * 20 + ["c"] * 3


def _rows_of_class_in(
    assignment: list[str], label: str, bucket: str = "train"
) -> int:
    """How many of `label`'s rows landed in `bucket`."""
    pairs = zip(IMBALANCED, assignment, strict=True)
    return sum(1 for lbl, got in pairs if lbl == label and got == bucket)


class TestHashUnit:
    def test_values_are_pinned_forever(self) -> None:
        """Changing these two lines silently reshuffles the splits of every
        dataset version ever created, so they must not change. Pinned
        because `split_for_index` was refactored to share this hash with
        the stratified strategy, and that refactor had to be provably
        output-preserving."""
        assert hash_unit(0, 42) == 0.3298839206998386
        assert hash_unit(1, 42) == 0.01510574321081544
        assert hash_unit(13, 7) == 0.9227613518577615

    def test_stays_inside_the_unit_interval(self) -> None:
        for index in range(500):
            assert 0.0 <= hash_unit(index, 3) < 1.0


class TestStratifiedSplits:
    def test_preserves_each_class_proportion_in_every_split(self) -> None:
        assignment = stratified_splits(IMBALANCED, seed=5, fractions=FRACTIONS)
        for label, total in (("a", 100), ("b", 20)):
            in_train = _rows_of_class_in(assignment, label)
            # The whole point: a 70/15/15 split gives each class ~70% of its
            # own rows to train, not 70% of the dataset drawn at random —
            # which on a 3-row class is the difference between seeing it in
            # training and never seeing it at all.
            assert abs(in_train / total - FRACTIONS["train"]) < 0.06

    def test_a_tiny_class_still_reaches_training(self) -> None:
        # The (j + 0.5) / m scoring exists for this: a class you hold out
        # entirely is a class you cannot learn.
        assignment = stratified_splits(IMBALANCED, seed=5, fractions=FRACTIONS)
        assert _rows_of_class_in(assignment, "c") >= 1

    def test_a_single_row_class_lands_in_train(self) -> None:
        assert stratified_splits(["only"], seed=1, fractions=FRACTIONS) == ["train"]

    def test_is_deterministic_for_the_same_seed(self) -> None:
        once = stratified_splits(IMBALANCED, seed=9, fractions=FRACTIONS)
        again = stratified_splits(IMBALANCED, seed=9, fractions=FRACTIONS)
        assert once == again

    def test_a_different_seed_reshuffles_within_each_class(self) -> None:
        a = stratified_splits(IMBALANCED, seed=1, fractions=FRACTIONS)
        b = stratified_splits(IMBALANCED, seed=2, fractions=FRACTIONS)
        assert a != b
        # ...but the per-class proportions survive the reshuffle.
        for assignment in (a, b):
            train_a = _rows_of_class_in(assignment, "a")
            assert abs(train_a / 100 - FRACTIONS["train"]) < 0.06

    def test_only_ever_returns_a_configured_bucket_name(self) -> None:
        assignment = stratified_splits(IMBALANCED, seed=4, fractions=FRACTIONS)
        assert set(assignment) <= set(FRACTIONS)
        assert len(assignment) == len(IMBALANCED)

    def test_named_splits_work_as_well_as_train_val_test(self) -> None:
        fractions = {"fit": 0.5, "holdout": 0.5}
        assignment = stratified_splits(["a"] * 10 + ["b"] * 10, seed=3, fractions=fractions)
        assert set(assignment) == {"fit", "holdout"}

    def test_counts_account_for_every_row(self) -> None:
        counts = stratified_counts(IMBALANCED, seed=6, fractions=FRACTIONS)
        assert set(counts) == set(FRACTIONS)
        total = sum(sum(per_label.values()) for per_label in counts.values())
        assert total == len(IMBALANCED)


def test_the_inlined_stratified_copy_matches_splits_py_bit_for_bit(tmp_path: Path) -> None:
    """The cross-check that matters: the trainer recomputes the assignment
    from the labels rather than being shipped one, so the two
    implementations disagreeing would mean the model trains on a different
    split than the one the platform reported."""
    namespace = _load_train_script_functions(tmp_path)
    inlined = cast(
        Callable[[list[str], int, dict[str, float]], list[str]],
        namespace["_stratified_splits"],
    )

    label_sets = [
        IMBALANCED,
        ["x", "y"] * 50,
        ["only"] * 7,
        [str(i % 11) for i in range(123)],
        ["solo"] + ["pair"] * 2,
    ]
    for seed in (1, 42, 999):
        for labels in label_sets:
            assert inlined(labels, seed, FRACTIONS) == stratified_splits(
                labels, seed, FRACTIONS
            ), f"diverged at seed={seed} for {len(labels)} labels"


def test_the_inlined_split_indices_uses_the_stratified_strategy_when_configured(
    tmp_path: Path,
) -> None:
    namespace = _load_train_script_functions(tmp_path)
    split_indices = cast(
        Callable[..., tuple[list[int], list[int]]],
        namespace["_split_indices"],
    )

    cfg = {"seed": 11, "fractions": FRACTIONS, "strategy": "stratified"}
    train_idx, val_idx = split_indices(len(IMBALANCED), 42, 0.2, cfg, IMBALANCED)

    expected = stratified_splits(IMBALANCED, seed=11, fractions=FRACTIONS)
    assert train_idx == [i for i, b in enumerate(expected) if b == "train"]
    assert val_idx == [i for i, b in enumerate(expected) if b == "val"]
    # And it is genuinely a different assignment than hashing by index.
    by_index, _val = split_indices(len(IMBALANCED), 42, 0.2, {**cfg, "strategy": "hash_by_index"})
    assert train_idx != by_index


def test_the_inlined_split_indices_refuses_to_stratify_without_labels(
    tmp_path: Path,
) -> None:
    """Falling back to hashing by index would train on a different split
    than the user configured and report its metrics as if nothing had
    changed — so this fails loudly instead."""
    namespace = _load_train_script_functions(tmp_path)
    split_indices = cast(
        Callable[..., tuple[list[int], list[int]]],
        namespace["_split_indices"],
    )

    cfg = {"seed": 11, "fractions": FRACTIONS, "strategy": "stratified"}
    with pytest.raises(SystemExit):
        split_indices(len(IMBALANCED), 42, 0.2, cfg, None)
    with pytest.raises(SystemExit):
        split_indices(len(IMBALANCED), 42, 0.2, cfg, IMBALANCED[:5])


def test_a_strategy_newer_than_the_worker_fails_rather_than_guessing(
    tmp_path: Path,
) -> None:
    """A version configured by a newer API than the worker could be split by
    hashing instead, and the run would finish — reporting metrics for a
    split the platform never asked for. A visible, fixable failure is worth
    more than a silently wrong experiment."""
    namespace = _load_train_script_functions(tmp_path)
    split_indices = cast(
        Callable[..., tuple[list[int], list[int]]],
        namespace["_split_indices"],
    )

    cfg = {"seed": 11, "fractions": FRACTIONS, "strategy": "from_the_future"}
    with pytest.raises(SystemExit):
        split_indices(200, 42, 0.2, cfg)
    # An absent strategy is still the original hash_by_index behavior, so
    # every version that predates the strategy field keeps training.
    train_idx, _val = split_indices(200, 42, 0.2, {"seed": 11, "fractions": FRACTIONS})
    assert train_idx == [
        i for i in range(200) if split_for_index(i, 11, FRACTIONS) == "train"
    ]


def test_stratifying_rescues_a_rare_class_that_hashing_strands(tmp_path: Path) -> None:
    """Why the strategy exists, demonstrated through the real template.

    With 6 rows of a rare class in 306, hashing by index can hand every one
    of them to the same bucket — the model then either never sees the class
    or is never scored on it. Stratifying places them across splits by
    construction, so this cannot happen."""
    namespace = _load_train_script_functions(tmp_path)
    split_indices = cast(
        Callable[..., tuple[list[int], list[int]]],
        namespace["_split_indices"],
    )

    labels = ["common"] * 300 + ["rare"] * 6
    rare = set(range(300, 306))
    base = {"fractions": FRACTIONS}

    def rare_in_both(seed: int, strategy: str) -> bool:
        cfg = {**base, "seed": seed, "strategy": strategy}
        train_idx, val_idx = split_indices(len(labels), 42, 0.2, cfg, labels)
        return bool(rare & set(train_idx)) and bool(rare & set(val_idx))

    seeds = range(40)
    assert all(rare_in_both(seed, "stratified") for seed in seeds)
    # And the point: hashing genuinely does strand it, for some seeds.
    assert not all(rare_in_both(seed, "hash_by_index") for seed in seeds)
