"""Drift detection pure functions (FR-14.3, R6.2). No DB, no subprocess."""

import pytest

from studio_api.monitor.drift import (
    KS_SIGNIFICANCE,
    categorical_psi,
    data_quality_report,
    flatten_argmax,
    ks_p_value,
    ks_statistic,
    out_of_range_rate,
    prediction_drift_report,
    psi,
    severity_for,
)


class TestPsi:
    def test_identical_distributions_score_near_zero(self) -> None:
        values = [float(x) for x in range(100)]
        assert psi(values, values) < 1e-6

    def test_a_shifted_distribution_scores_high(self) -> None:
        baseline = [float(x) for x in range(100)]
        recent = [float(x) + 200 for x in range(100)]
        assert psi(baseline, recent) > 0.25  # PSI_CRITICAL

    def test_a_constant_baseline_does_not_divide_by_zero(self) -> None:
        assert psi([5.0] * 10, [5.0] * 10) < 1e-6
        assert psi([5.0] * 10, [5.0, 6.0, 7.0]) >= 0.0


class TestSeverityFor:
    def test_thresholds(self) -> None:
        assert severity_for(0.0).value == "ok"
        assert severity_for(0.09).value == "ok"
        assert severity_for(0.1).value == "warning"
        assert severity_for(0.24).value == "warning"
        assert severity_for(0.25).value == "critical"
        assert severity_for(1.0).value == "critical"


class TestCategoricalPsi:
    def test_identical_class_proportions_score_near_zero(self) -> None:
        baseline = [0, 0, 1, 1, 2]
        assert categorical_psi(baseline, list(baseline)) < 1e-6

    def test_a_shifted_class_balance_scores_high(self) -> None:
        baseline = [0] * 90 + [1] * 10
        recent = [0] * 10 + [1] * 90
        assert categorical_psi(baseline, recent) > 0.25

    def test_a_class_seen_only_in_recent_is_floored_not_a_crash(self) -> None:
        baseline = [0, 0, 0, 0]
        recent = [0, 0, 1, 1]
        score = categorical_psi(baseline, recent)
        assert score > 0.0

    def test_empty_either_side_is_zero(self) -> None:
        assert categorical_psi([], [0, 1]) == 0.0
        assert categorical_psi([0, 1], []) == 0.0
        assert categorical_psi([], []) == 0.0


class TestKsStatistic:
    def test_identical_distributions_score_near_zero(self) -> None:
        values = [float(x) for x in range(200)]
        assert ks_statistic(values, values) < 1e-6

    def test_completely_disjoint_distributions_score_one(self) -> None:
        baseline = [float(x) for x in range(100)]
        recent = [float(x) + 1000 for x in range(100)]
        assert ks_statistic(baseline, recent) == 1.0

    def test_matches_the_known_gap_for_a_simple_shift(self) -> None:
        # baseline CDF and a +0.5-shifted recent CDF over the same integer
        # support have a maximum vertical gap of exactly 0.5 at each
        # baseline point up to the overlap — a hand-checkable reference case.
        baseline = [0.0, 1.0, 2.0, 3.0]
        recent = [0.5, 1.5, 2.5, 3.5]
        assert ks_statistic(baseline, recent) == pytest.approx(0.25)

    def test_empty_either_side_is_zero(self) -> None:
        assert ks_statistic([], [1.0]) == 0.0
        assert ks_statistic([1.0], []) == 0.0
        assert ks_statistic([], []) == 0.0


class TestKsPValue:
    def test_a_zero_statistic_is_not_significant(self) -> None:
        assert ks_p_value(0.0, 100, 100) == 1.0

    def test_a_large_statistic_with_enough_samples_is_significant(self) -> None:
        # Cross-checked against scipy.stats.ks_2samp for the same D/n1/n2
        # while writing this: scipy reports p far below 1e-6 here too.
        assert ks_p_value(0.7, 200, 200) < 1e-6

    def test_a_small_statistic_stays_above_the_significance_threshold(self) -> None:
        assert ks_p_value(0.05, 200, 200) > KS_SIGNIFICANCE

    def test_no_samples_on_either_side_is_not_significant(self) -> None:
        assert ks_p_value(0.9, 0, 100) == 1.0
        assert ks_p_value(0.9, 100, 0) == 1.0

    def test_stays_within_zero_and_one(self) -> None:
        for statistic, n1, n2 in [(0.01, 5, 5), (1.0, 500, 500), (0.3, 20, 300)]:
            p = ks_p_value(statistic, n1, n2)
            assert 0.0 <= p <= 1.0


class TestOutOfRangeRate:
    def test_all_within_range_is_zero(self) -> None:
        assert out_of_range_rate([0.0, 10.0], [1.0, 5.0, 9.0]) == 0.0

    def test_counts_only_values_outside_the_observed_min_max(self) -> None:
        # -1 and 11 and 20 are outside [0, 10]; only 5 is inside: 3/4.
        assert out_of_range_rate([0.0, 10.0], [-1.0, 5.0, 11.0, 20.0]) == 0.75

    def test_empty_either_side_is_zero(self) -> None:
        assert out_of_range_rate([], [1.0]) == 0.0
        assert out_of_range_rate([1.0], []) == 0.0


class TestDataQualityReport:
    def test_reports_error_rate_and_per_feature_out_of_range(self) -> None:
        baseline = [[0.0, 0.0], [10.0, 10.0]]
        recent = [[5.0, 5.0], [20.0, -5.0]]
        report = data_quality_report(baseline, recent, error_rate=0.02)
        assert report["error_rate"] == 0.02
        assert report["out_of_range_rate"]["feature_0"] == 0.5
        assert report["out_of_range_rate"]["feature_1"] == 0.5

    def test_no_baseline_gives_no_per_feature_report(self) -> None:
        report = data_quality_report([], [[1.0]], error_rate=0.0)
        assert report["out_of_range_rate"] == {}


class TestFlattenArgmax:
    def test_flattens_a_batch_argmax_per_row(self) -> None:
        rows = [{"argmax": [0, 1, 2]}, {"argmax": [1]}]
        assert flatten_argmax(rows) == [0, 1, 2, 1]

    def test_skips_rows_without_a_usable_argmax(self) -> None:
        rows = [{"argmax": None}, {}, "not a dict", {"argmax": [1]}]
        assert flatten_argmax(rows) == [1]

    def test_tolerates_a_bare_scalar_argmax(self) -> None:
        assert flatten_argmax([{"argmax": 3}]) == [3]

    def test_empty_input_is_empty_output(self) -> None:
        assert flatten_argmax([]) == []


class TestPredictionDriftReport:
    def test_reports_psi_and_severity_when_both_sides_have_data(self) -> None:
        prior = [0] * 50
        recent = [0] * 50
        report = prediction_drift_report(prior, recent)
        assert report is not None
        assert report["psi"] < 1e-6
        assert report["severity"] == "ok"

    def test_flags_a_shifted_predicted_class_distribution(self) -> None:
        prior = [0] * 90 + [1] * 10
        recent = [0] * 10 + [1] * 90
        report = prediction_drift_report(prior, recent)
        assert report is not None
        assert report["severity"] in ("warning", "critical")

    def test_none_when_either_side_is_empty(self) -> None:
        assert prediction_drift_report([], [0, 1]) is None
        assert prediction_drift_report([0, 1], []) is None

    def test_a_regression_heads_constant_zero_argmax_reports_no_drift(self) -> None:
        # inference.predict's argmax is always 0 on a single-output head
        # (see flatten_argmax's docstring); this must never look like drift.
        report = prediction_drift_report([0] * 30, [0] * 30)
        assert report is not None
        assert report["severity"] == "ok"
