"""Cross-split leakage check (R4.4, FR-3.4).

The half of R4.4 that `test_splits.py` does not cover: that one checks
split *assignment* (which bucket does row `i` land in), which needs
nothing but an index. This one checks the question that needs the row's
actual content — whether duplicate rows end up on both sides of the
train/holdout boundary, which inflates every metric the UI shows.

All pure: no DB, no object storage. The one piece that touches a session
(`_record`, the idempotency guarantee) is exercised against a fake session
rather than skipped, because "a redelivered job must not double-report" is
exactly the kind of thing that only breaks in production.
"""

import uuid
from pathlib import Path
from typing import Any

import pytest

from studio_api.datasets.leakage import FINDING_KIND, _build_finding, _record
from studio_api.datasets.profilers import (
    ID_LIKE_MIN_ROWS,
    content_columns,
    row_content_keys,
    tabular_content_keys,
)
from studio_api.datasets.splits import (
    assign_splits,
    cross_split_leakage,
    duplicate_groups,
    leakage_severity,
    reference_split,
    split_for_index,
)

FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}
SEED = 11


def keys_with_a_duplicate_across(
    num_rows: int, first_split: str, second_split: str, *, seed: int = SEED
) -> tuple[list[str], int, int]:
    """Content keys where exactly one pair of rows is a duplicate, placed so
    the pair straddles `first_split` and `second_split`.

    Found by asking `split_for_index` rather than hardcoding indices that
    happen to work: a change to the hash would otherwise turn this into a
    test that passes while measuring nothing."""
    buckets = [split_for_index(i, seed, FRACTIONS) for i in range(num_rows)]
    first = next(i for i, b in enumerate(buckets) if b == first_split)
    second = next(i for i, b in enumerate(buckets) if b == second_split)
    keys = [f"row-{i}" for i in range(num_rows)]
    keys[second] = keys[first]
    return keys, first, second


def keys_with_a_duplicate_inside(split: str, num_rows: int = 200) -> list[str]:
    """Content keys whose only duplicate pair sits wholly inside one split."""
    buckets = [split_for_index(i, SEED, FRACTIONS) for i in range(num_rows)]
    pair = [i for i, b in enumerate(buckets) if b == split][:2]
    keys = [f"row-{i}" for i in range(num_rows)]
    keys[pair[1]] = keys[pair[0]]
    return keys


class TestDuplicateGroups:
    def test_groups_identical_keys_and_drops_singletons(self) -> None:
        assert duplicate_groups(["a", "b", "a", "c", "b", "a"]) == [[0, 2, 5], [1, 4]]

    def test_no_duplicates_is_no_groups(self) -> None:
        assert duplicate_groups(["a", "b", "c"]) == []

    def test_keeps_first_appearance_order(self) -> None:
        # Not sorted by group size or key: the examples a user reads should
        # follow the file, so the first reported group is the first one they
        # would find scrolling the CSV.
        assert duplicate_groups(["z", "a", "z", "a"]) == [[0, 2], [1, 3]]


class TestReferenceSplit:
    def test_prefers_a_split_actually_named_train(self) -> None:
        assert reference_split({"val": 0.6, "train": 0.4}) == "train"

    def test_falls_back_to_the_largest_fraction_for_named_splits(self) -> None:
        # R4.4 lifted the train/val/test restriction, so "train" may not
        # exist at all; the biggest split is the only honest guess at which
        # rows the model learns from.
        assert reference_split({"fit": 0.8, "holdout": 0.2}) == "fit"


class TestCrossSplitLeakage:
    def test_no_duplicate_rows_reports_nothing(self) -> None:
        keys = [f"row-{i}" for i in range(200)]
        assert cross_split_leakage(keys, SEED, FRACTIONS) is None

    def test_a_train_val_duplicate_is_counted_as_a_leaked_row(self) -> None:
        keys, train_i, val_i = keys_with_a_duplicate_across(200, "train", "val")
        report = cross_split_leakage(keys, SEED, FRACTIONS)
        assert report is not None
        assert report["spanning_groups"] == 1
        # The train row is not the leak — it was legitimately trained on.
        # The val row is, because it is now scored having been seen.
        assert report["leaked_rows"] == 1
        assert report["by_split"] == {"val": 1}
        assert report["examples"][0]["rows"] == sorted([train_i, val_i])
        assert report["examples"][0]["trained_on"] is True

    def test_duplicates_inside_one_split_are_reported_but_not_as_a_leak(self) -> None:
        report = cross_split_leakage(keys_with_a_duplicate_inside("train"), SEED, FRACTIONS)
        # A report, not None: "this dataset has duplicates that happen to
        # stay inside one split" is a different statement from "no
        # duplicates", and the user should be able to tell them apart.
        assert report is not None
        assert report["duplicate_groups"] == 1
        assert report["spanning_groups"] == 0
        assert report["leaked_rows"] == 0

    def test_a_val_test_duplicate_spans_splits_without_inflating_metrics(self) -> None:
        keys, _val_i, _test_i = keys_with_a_duplicate_across(200, "val", "test")
        report = cross_split_leakage(keys, SEED, FRACTIONS)
        assert report is not None
        assert report["spanning_groups"] == 1
        assert report["leaked_rows"] == 0  # no train row in the group
        assert report["examples"][0]["trained_on"] is False

    def test_caps_the_examples_it_carries(self) -> None:
        # Evidence goes into a JSONB column and onto a page; a dataset that
        # is mostly copies must not write a huge list into either.
        keys = [f"pair-{i // 2}" for i in range(80)]
        report = cross_split_leakage(keys, SEED, FRACTIONS)
        assert report is not None
        assert report["duplicate_groups"] == 40
        assert len(report["examples"]) <= 5

    def test_records_the_dataset_size_it_judged(self) -> None:
        keys, _a, _b = keys_with_a_duplicate_across(300, "train", "test")
        report = cross_split_leakage(keys, SEED, FRACTIONS)
        assert report is not None
        assert report["num_rows"] == 300
        assert report["train_split"] == "train"


class TestLeakageSeverity:
    def test_no_leaked_rows_is_only_info(self) -> None:
        assert leakage_severity({"leaked_rows": 0, "spanning_groups": 3, "num_rows": 100}) == "info"

    def test_scales_by_dataset_size_not_a_flat_count(self) -> None:
        # 40 leaked rows: a tenth of a 400-row dataset, a rounding error in
        # a million-row one. A flat threshold would call both the same.
        small = {"leaked_rows": 40, "spanning_groups": 40, "num_rows": 400}
        large = {"leaked_rows": 40, "spanning_groups": 40, "num_rows": 1_000_000}
        assert leakage_severity(small) == "critical"
        assert leakage_severity(large) == "warning"

    def test_a_single_leaked_row_is_never_silent(self) -> None:
        assert (
            leakage_severity({"leaked_rows": 1, "spanning_groups": 1, "num_rows": 1_000_000})
            == "warning"
        )


class TestContentColumns:
    def test_excludes_the_label_and_keeps_the_features(self) -> None:
        import pandas as pd

        frame = pd.DataFrame({"a": [1, 2], "b": [3, 4], "label": ["x", "y"]})
        used, excluded = content_columns(frame, "label")
        assert used == ["a", "b"]
        assert excluded == ["label"]

    def test_excludes_identifier_columns(self) -> None:
        # The check is worthless without this: one unique `id` column makes
        # every row's key unique, so an exact-match check would report zero
        # duplicates on a dataset that is in fact half copies.
        import pandas as pd

        rows = ID_LIKE_MIN_ROWS + 5
        frame = pd.DataFrame({"id": range(rows), "feature": [1] * rows, "label": ["x"] * rows})
        used, excluded = content_columns(frame, "label")
        assert used == ["feature"]
        assert set(excluded) == {"id", "label"}

    def test_a_tiny_dataset_keeps_its_unique_columns(self) -> None:
        # In 4 rows, "unique per row" is unremarkable — a real feature often
        # is. Mirrors profile_tabular's own id_like_column threshold.
        import pandas as pd

        frame = pd.DataFrame({"a": [1, 2, 3, 4], "label": ["x", "y", "x", "y"]})
        used, _excluded = content_columns(frame, "label")
        assert used == ["a"]

    def test_no_label_column_keeps_every_feature(self) -> None:
        import pandas as pd

        frame = pd.DataFrame({"a": [1, 1], "b": [2, 2]})
        used, excluded = content_columns(frame, None)
        assert used == ["a", "b"]
        assert excluded == []


class TestRowContentKeys:
    def test_identical_rows_share_a_key(self) -> None:
        import pandas as pd

        frame = pd.DataFrame({"a": [1, 2, 1], "b": ["x", "y", "x"]})
        keys = row_content_keys(frame, ["a", "b"])
        assert keys[0] == keys[2]
        assert keys[0] != keys[1]

    def test_float_noise_below_the_rounding_precision_collapses(self) -> None:
        # This is how the check reaches *near*-duplicates without any
        # pairwise distance computation.
        import pandas as pd

        frame = pd.DataFrame({"a": [1.0, 1.0000000001, 1.1]})
        keys = row_content_keys(frame, ["a"])
        assert keys[0] == keys[1]
        assert keys[0] != keys[2]

    def test_string_case_and_whitespace_are_folded(self) -> None:
        import pandas as pd

        frame = pd.DataFrame({"a": ["Yes", " yes ", "yes please", "no"]})
        keys = row_content_keys(frame, ["a"])
        assert keys[0] == keys[1]
        assert keys[0] != keys[2]
        assert keys[2] != keys[3]

    def test_missing_values_match_each_other_but_not_an_empty_string(self) -> None:
        import numpy as np
        import pandas as pd

        frame = pd.DataFrame({"a": ["x", "x"], "b": [np.nan, np.nan]})
        keys = row_content_keys(frame, ["a", "b"])
        assert keys[0] == keys[1]
        blank = pd.DataFrame({"a": ["x"], "b": [""]})
        assert row_content_keys(blank, ["a", "b"])[0] != keys[0]

    def test_column_values_cannot_be_confused_across_a_boundary(self) -> None:
        # Joined with a separator, so ("ab", "c") and ("a", "bc") stay
        # distinct rows rather than both hashing "abc".
        import pandas as pd

        frame = pd.DataFrame({"a": ["ab", "a"], "b": ["c", "bc"]})
        keys = row_content_keys(frame, ["a", "b"])
        assert keys[0] != keys[1]

    def test_no_content_columns_yields_no_keys(self) -> None:
        import pandas as pd

        assert row_content_keys(pd.DataFrame({"a": [1]}), []) == []


class TestTabularContentKeys:
    def test_keys_follow_the_file_in_row_order(self, tmp_path: Path) -> None:
        # The contract the whole check rests on: cross_split_leakage buckets
        # key `i` with split_for_index(i, ...), and the trainer reads the
        # same CSV with the same pd.read_csv in file order. If this ordering
        # ever drifts, every reported leak names the wrong rows.
        csv = tmp_path / "d.csv"
        csv.write_text(
            "feature,label\n" + "".join(f"{v},x\n" for v in [10, 20, 30, 20, 50]),
            encoding="utf-8",
        )
        keys, _labels, meta = tabular_content_keys(csv)
        assert len(keys) == 5
        assert meta["num_rows"] == 5
        # Rows 1 and 3 are the duplicated pair, by position in the file.
        assert duplicate_groups(keys) == [[1, 3]]

    def test_reports_which_columns_it_keyed_on(self, tmp_path: Path) -> None:
        csv = tmp_path / "d.csv"
        rows = ID_LIKE_MIN_ROWS + 5
        csv.write_text(
            "id,feature,label\n" + "".join(f"{i},7,x\n" for i in range(rows)),
            encoding="utf-8",
        )
        _keys, _labels, meta = tabular_content_keys(csv)
        assert meta["columns_used"] == ["feature"]
        assert set(meta["columns_excluded"]) == {"id", "label"}
        assert meta["label_column"] == "label"

    def test_an_id_column_does_not_hide_duplicate_rows(self, tmp_path: Path) -> None:
        # End-to-end version of the exclusion: every row has a distinct id,
        # yet the features repeat, and the check must still see that.
        csv = tmp_path / "d.csv"
        rows = ID_LIKE_MIN_ROWS + 5
        csv.write_text(
            "id,feature,label\n" + "".join(f"{i},{i % 3},x\n" for i in range(rows)),
            encoding="utf-8",
        )
        keys, _labels, _meta = tabular_content_keys(csv)
        assert len(set(keys)) == 3  # three distinct feature values, not 15


class TestBuildFinding:
    def test_a_clean_dataset_produces_no_finding_at_all(self) -> None:
        keys = [f"row-{i}" for i in range(100)]
        assert _build_finding(keys, {}, SEED, FRACTIONS) is None

    def test_a_leak_is_reported_with_its_counts_and_a_remedy(self) -> None:
        keys, _a, _b = keys_with_a_duplicate_across(200, "train", "val")
        found = _build_finding(keys, {"columns_used": ["f"]}, SEED, FRACTIONS)
        assert found is not None
        assert found["kind"] == FINDING_KIND
        assert found["severity"] == "warning"
        assert "1 holdout rows" in found["message"]
        assert "1 in val" in found["message"]
        assert "Deduplicate" in found["message"]
        assert found["evidence"]["columns_used"] == ["f"]
        assert found["evidence"]["by_split"] == {"val": 1}

    def test_holdout_only_duplicates_say_metrics_are_not_inflated(self) -> None:
        keys, _a, _b = keys_with_a_duplicate_across(200, "val", "test")
        found = _build_finding(keys, {}, SEED, FRACTIONS)
        assert found is not None
        assert found["severity"] == "info"
        assert "not inflated" in found["message"]

    def test_duplicates_contained_in_one_split_say_so(self) -> None:
        found = _build_finding(keys_with_a_duplicate_inside("train"), {}, SEED, FRACTIONS)
        assert found is not None
        assert found["severity"] == "info"
        assert "stay within a" in found["message"]

    def test_having_nothing_to_compare_is_said_out_loud(self) -> None:
        # Silence here would read as "no leakage found", which is a
        # different and much more reassuring claim than the truth.
        found = _build_finding([], {"columns_excluded": ["id", "label"]}, SEED, FRACTIONS)
        assert found is not None
        assert found["severity"] == "info"
        assert "Could not check" in found["message"]
        assert found["evidence"]["columns_excluded"] == ["id", "label"]


class FakeAnalysis:
    def __init__(self, findings: list[dict[str, Any]]) -> None:
        self.findings = findings


class FakeSession:
    """Just enough AsyncSession for `_record`: it reads one row, mutates it
    and commits."""

    def __init__(self, analysis: FakeAnalysis | None) -> None:
        self.analysis = analysis
        self.added: list[Any] = []
        self.commits = 0

    async def scalar(self, _statement: Any) -> FakeAnalysis | None:
        return self.analysis

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    async def commit(self) -> None:
        self.commits += 1


FINDING = {"kind": FINDING_KIND, "severity": "warning", "message": "leaky", "evidence": {}}
OTHER = {"kind": "duplicates", "severity": "info", "message": "dupes", "evidence": {}}


class TestRecord:
    @pytest.mark.anyio
    async def test_appends_the_finding_beside_the_profilers_own(self) -> None:
        analysis = FakeAnalysis([OTHER])
        session = FakeSession(analysis)
        await _record(session, uuid.uuid4(), uuid.uuid4(), FINDING)  # type: ignore[arg-type]
        assert analysis.findings == [OTHER, FINDING]
        assert session.commits == 1

    @pytest.mark.anyio
    async def test_a_redelivered_job_does_not_double_report(self) -> None:
        # Jobs run at least once (NFR-3). Appending blindly would leave the
        # user reading the same leakage warning twice.
        analysis = FakeAnalysis([OTHER, FINDING])
        session = FakeSession(analysis)
        await _record(session, uuid.uuid4(), uuid.uuid4(), FINDING)  # type: ignore[arg-type]
        assert analysis.findings == [OTHER, FINDING]

    @pytest.mark.anyio
    async def test_a_dataset_that_became_clean_loses_its_stale_warning(self) -> None:
        analysis = FakeAnalysis([OTHER, FINDING])
        session = FakeSession(analysis)
        await _record(session, uuid.uuid4(), uuid.uuid4(), None)  # type: ignore[arg-type]
        assert analysis.findings == [OTHER]

    @pytest.mark.anyio
    async def test_creates_an_analysis_row_when_the_version_has_none(self) -> None:
        session = FakeSession(None)
        await _record(session, uuid.uuid4(), uuid.uuid4(), FINDING)  # type: ignore[arg-type]
        assert len(session.added) == 1
        assert session.added[0].findings == [FINDING]

    @pytest.mark.anyio
    async def test_writes_nothing_when_there_is_no_analysis_and_no_finding(self) -> None:
        session = FakeSession(None)
        await _record(session, uuid.uuid4(), uuid.uuid4(), None)  # type: ignore[arg-type]
        assert session.added == []
        assert session.commits == 0


class TestStrategyAwareness:
    """A stratified version's rows are bucketed by label group, not by
    hashing their index. Checking one against the other would report leaks
    for rows that were never split that way — a wrong answer dressed up as
    a specific one."""

    def test_the_check_honors_a_supplied_assignment(self) -> None:
        keys = ["same", "same"] + [f"row-{i}" for i in range(2, 10)]
        # Hand-placed buckets: the duplicate pair straddles train and test.
        assignment = ["train", "test"] + ["train"] * 8
        report = cross_split_leakage(keys, SEED, FRACTIONS, assignment=assignment)
        assert report is not None
        assert report["leaked_rows"] == 1
        assert report["by_split"] == {"test": 1}

    def test_a_mismatched_assignment_is_refused_not_silently_truncated(self) -> None:
        with pytest.raises(ValueError):
            cross_split_leakage(["a", "a", "b"], SEED, FRACTIONS, assignment=["train"])

    def test_assign_splits_dispatches_on_strategy(self) -> None:
        labels = ["x"] * 10 + ["y"] * 10
        hashed = assign_splits(20, SEED, FRACTIONS, "hash_by_index")
        stratified = assign_splits(20, SEED, FRACTIONS, "stratified", labels)
        assert hashed != stratified
        assert set(stratified) <= set(FRACTIONS)

    def test_assign_splits_refuses_to_stratify_without_matching_labels(self) -> None:
        with pytest.raises(ValueError):
            assign_splits(20, SEED, FRACTIONS, "stratified", None)
        with pytest.raises(ValueError):
            assign_splits(20, SEED, FRACTIONS, "stratified", ["x"] * 5)

    def test_assign_splits_refuses_an_unknown_strategy(self) -> None:
        with pytest.raises(ValueError):
            assign_splits(20, SEED, FRACTIONS, "from_the_future")

    def test_a_stratified_version_is_checked_against_its_own_buckets(self) -> None:
        # Two identical rows in the same class: under stratification they are
        # placed by position within that class, which is a different question
        # from where hashing their indices would have put them.
        labels = ["a"] * 20 + ["b"] * 20
        keys = [f"row-{i}" for i in range(40)]
        keys[1] = keys[0]  # a duplicate pair inside class "a"
        found = _build_finding(keys, {}, SEED, FRACTIONS, "stratified", labels)
        expected = cross_split_leakage(
            keys, SEED, FRACTIONS,
            assignment=assign_splits(40, SEED, FRACTIONS, "stratified", labels),
        )
        if expected is None:
            assert found is None
        else:
            assert found is not None
            assert found["evidence"]["leaked_rows"] == expected["leaked_rows"]
            assert found["evidence"]["strategy"] == "stratified"

    def test_labels_that_do_not_match_the_rows_are_reported_not_guessed(self) -> None:
        found = _build_finding(["a", "a"], {}, SEED, FRACTIONS, "stratified", ["x"] * 5)
        assert found is not None
        assert found["severity"] == "info"
        assert "Could not check" in found["message"]
