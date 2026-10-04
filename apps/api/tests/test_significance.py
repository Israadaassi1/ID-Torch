"""Statistical significance across seeded reruns (FR-8.3). Pure — no DB."""

import uuid

import pytest

from studio_api.experiments.significance import (
    MIN_SEEDS,
    compute_significance,
    group_by_config,
    welch_t_test,
)
from studio_api.models import Run


def _run(config: dict[str, object]) -> Run:
    return Run(id=uuid.uuid4(), config=config)


class TestWelchTTest:
    def test_matches_scipys_welch_t_test_on_a_clearly_different_pair(self) -> None:
        # Cross-checked against scipy.stats.ttest_ind(..., equal_var=False)
        # while writing this module: t=9.170605, p=0.001534 (6 dp).
        a, b = [0.9, 0.91, 0.89], [0.8, 0.82, 0.79]
        t_stat, p_value = welch_t_test(a, b)
        assert t_stat == pytest.approx(9.170605, abs=1e-5)
        assert p_value == pytest.approx(0.001534, abs=1e-5)

    def test_matches_scipy_on_an_overlapping_pair(self) -> None:
        a, b = [0.9, 0.91, 0.89, 0.92], [0.89, 0.90, 0.91, 0.885]
        t_stat, p_value = welch_t_test(a, b)
        assert t_stat == pytest.approx(1.028374, abs=1e-5)
        assert p_value == pytest.approx(0.344296, abs=1e-5)

    def test_identical_values_on_both_sides_is_not_significant_not_nan(self) -> None:
        # scipy itself returns nan here (zero-variance catastrophic
        # cancellation) — this is the sensible answer instead.
        t_stat, p_value = welch_t_test([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        assert t_stat == 0.0
        assert p_value == 1.0

    def test_p_value_always_stays_within_zero_and_one(self) -> None:
        cases = [
            ([1.0, 2.0, 3.0], [1.1, 2.1, 3.1]),
            ([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]),
            ([1.0] * 5, [1.0, 1.0, 1.0, 1.0, 2.0]),
        ]
        for a, b in cases:
            _, p_value = welch_t_test(a, b)
            assert 0.0 <= p_value <= 1.0


class TestGroupByConfig:
    def test_groups_runs_whose_config_differs_only_by_seed(self) -> None:
        runs = [
            _run({"lr": 0.01, "seed": 1}),
            _run({"lr": 0.01, "seed": 2}),
            _run({"lr": 0.1, "seed": 1}),
        ]
        groups = group_by_config(runs)
        assert len(groups) == 2
        assert {len(v) for v in groups.values()} == {2, 1}

    def test_ignores_key_order_and_nested_structure_consistently(self) -> None:
        runs = [
            _run({"lr": 0.01, "layers": [1, 2], "seed": 1}),
            _run({"seed": 2, "layers": [1, 2], "lr": 0.01}),
        ]
        assert len(group_by_config(runs)) == 1


class TestComputeSignificance:
    def _finals(
        self, runs: list[Run], key: str, values: list[float]
    ) -> dict[str, dict[str, float]]:
        return {str(r.id): {key: v} for r, v in zip(runs, values, strict=True)}

    def test_fires_for_exactly_two_groups_with_enough_seeds(self) -> None:
        group_a = [_run({"lr": 0.01, "seed": s}) for s in range(3)]
        group_b = [_run({"lr": 0.1, "seed": s}) for s in range(3)]
        groups = {"a": group_a, "b": group_b}
        finals = {
            **self._finals(group_a, "val/accuracy", [0.9, 0.91, 0.89]),
            **self._finals(group_b, "val/accuracy", [0.8, 0.82, 0.79]),
        }
        results = compute_significance(groups, finals)
        assert len(results) == 1
        assert results[0].key == "val/accuracy"
        assert results[0].significant is True
        assert results[0].group_a_mean == pytest.approx(0.9, abs=1e-6)
        assert results[0].group_b_mean == pytest.approx(0.803333, abs=1e-5)

    def test_empty_with_only_one_group(self) -> None:
        group = [_run({"lr": 0.01, "seed": s}) for s in range(3)]
        groups = {"a": group}
        finals = self._finals(group, "val/accuracy", [0.9, 0.91, 0.89])
        assert compute_significance(groups, finals) == []

    def test_empty_with_more_than_two_groups(self) -> None:
        groups = {
            "a": [_run({"lr": 0.01, "seed": s}) for s in range(3)],
            "b": [_run({"lr": 0.1, "seed": s}) for s in range(3)],
            "c": [_run({"lr": 1.0, "seed": s}) for s in range(3)],
        }
        finals: dict[str, dict[str, float]] = {}
        for runs in groups.values():
            finals.update(self._finals(runs, "val/accuracy", [0.9, 0.9, 0.9]))
        assert compute_significance(groups, finals) == []

    def test_empty_when_a_group_has_fewer_than_min_seeds(self) -> None:
        group_a = [_run({"lr": 0.01, "seed": s}) for s in range(MIN_SEEDS - 1)]
        group_b = [_run({"lr": 0.1, "seed": s}) for s in range(MIN_SEEDS)]
        groups = {"a": group_a, "b": group_b}
        finals = {
            **self._finals(group_a, "val/accuracy", [0.9] * len(group_a)),
            **self._finals(group_b, "val/accuracy", [0.8] * len(group_b)),
        }
        assert compute_significance(groups, finals) == []

    def test_only_reports_metrics_present_with_enough_seeds_on_both_sides(self) -> None:
        group_a = [_run({"lr": 0.01, "seed": s}) for s in range(3)]
        group_b = [_run({"lr": 0.1, "seed": s}) for s in range(3)]
        groups = {"a": group_a, "b": group_b}
        finals = {
            **self._finals(group_a, "val/accuracy", [0.9, 0.91, 0.89]),
            **self._finals(group_b, "val/accuracy", [0.8, 0.82, 0.79]),
        }
        # Only one of group_a's runs logged a second metric — not enough
        # seeds on that side to say anything about it.
        finals[str(group_a[0].id)]["val/f1"] = 0.7
        results = compute_significance(groups, finals)
        assert [r.key for r in results] == ["val/accuracy"]
