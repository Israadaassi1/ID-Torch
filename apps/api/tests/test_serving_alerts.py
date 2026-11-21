"""Serving alert rules (R6.3, FR-14.4). Pure — no DB, no job runtime."""

from studio_api.models import AlertSeverity
from studio_api.monitor.serving_alerts import (
    ANOMALY_MIN_BASELINE_MS,
    ANOMALY_MULTIPLIER,
    CRITICAL_ERROR_RATE,
    DEFAULT_ERROR_RATE,
    DEFAULT_P95_LATENCY_MS,
    MIN_REQUESTS_FOR_ALERT,
    MIN_REQUESTS_FOR_BASELINE,
    evaluate_error_rate_rule,
    evaluate_latency_anomaly_rule,
    evaluate_latency_rule,
)


class TestEvaluateLatencyRule:
    def test_none_when_under_threshold(self) -> None:
        assert evaluate_latency_rule(500.0, requests=100) is None

    def test_none_when_at_exactly_the_threshold(self) -> None:
        assert evaluate_latency_rule(DEFAULT_P95_LATENCY_MS, requests=100) is None

    def test_fires_a_warning_above_threshold(self) -> None:
        rule = evaluate_latency_rule(DEFAULT_P95_LATENCY_MS + 1, requests=100)
        assert rule is not None
        assert rule.severity == AlertSeverity.warning
        assert rule.kind == "High latency"

    def test_none_below_the_minimum_request_count_even_if_slow(self) -> None:
        # A single 10-second request must not page anyone.
        assert evaluate_latency_rule(10_000.0, requests=MIN_REQUESTS_FOR_ALERT - 1) is None

    def test_fires_right_at_the_minimum_request_count(self) -> None:
        rule = evaluate_latency_rule(DEFAULT_P95_LATENCY_MS + 1, requests=MIN_REQUESTS_FOR_ALERT)
        assert rule is not None

    def test_a_custom_threshold_is_respected(self) -> None:
        assert evaluate_latency_rule(600.0, requests=100, threshold_ms=500.0) is not None
        assert evaluate_latency_rule(400.0, requests=100, threshold_ms=500.0) is None


class TestEvaluateErrorRateRule:
    def test_none_when_under_threshold(self) -> None:
        assert evaluate_error_rate_rule(errors=1, requests=100) is None

    def test_none_below_the_minimum_request_count(self) -> None:
        # 1/2 = 50% error rate, but far too few requests to say anything.
        assert evaluate_error_rate_rule(errors=1, requests=2) is None

    def test_fires_a_warning_just_above_threshold(self) -> None:
        errors = int(DEFAULT_ERROR_RATE * 100) + 1
        rule = evaluate_error_rate_rule(errors=errors, requests=100)
        assert rule is not None
        assert rule.severity == AlertSeverity.warning
        assert rule.kind == "High error rate"

    def test_fires_critical_at_the_critical_rate(self) -> None:
        errors = int(CRITICAL_ERROR_RATE * 100)
        rule = evaluate_error_rate_rule(errors=errors, requests=100)
        assert rule is not None
        assert rule.severity == AlertSeverity.critical

    def test_zero_requests_never_divides_by_zero(self) -> None:
        assert evaluate_error_rate_rule(errors=0, requests=0) is None

    def test_a_custom_threshold_is_respected(self) -> None:
        assert evaluate_error_rate_rule(errors=20, requests=100, threshold=0.5) is None
        assert evaluate_error_rate_rule(errors=60, requests=100, threshold=0.5) is not None


class TestEvaluateLatencyAnomalyRule:
    """R6.3: genuinely distinct from the fixed-threshold rule above — this
    one compares against a deployment's own recent history, so it can fire
    (or not) at latencies the fixed rule would never even look at twice."""

    def test_none_when_close_to_its_own_baseline(self) -> None:
        assert (
            evaluate_latency_anomaly_rule(
                current_p95_ms=60.0, current_requests=20,
                baseline_p95_ms=50.0, baseline_requests=50,
            )
            is None
        )

    def test_fires_on_a_real_relative_spike_far_under_the_fixed_threshold(self) -> None:
        # 20ms -> 400ms: a real 20x regression, but 400ms alone would never
        # trip the fixed 2000ms rule.
        rule = evaluate_latency_anomaly_rule(
            current_p95_ms=400.0, current_requests=20,
            baseline_p95_ms=20.0, baseline_requests=50,
        )
        assert rule is not None
        assert rule.kind == "Latency anomaly"
        assert rule.severity == AlertSeverity.warning
        assert "20.0x" in rule.body_md  # the ratio shown matches the real baseline, not the floor

    def test_a_tiny_baseline_does_not_alert_on_noise(self) -> None:
        # 2ms -> 8ms is a 4x ratio but trivial in absolute terms — the
        # ANOMALY_MIN_BASELINE_MS floor must suppress this, not just the
        # multiplier check alone.
        assert (
            evaluate_latency_anomaly_rule(
                current_p95_ms=8.0, current_requests=20,
                baseline_p95_ms=2.0, baseline_requests=50,
            )
            is None
        )

    def test_none_below_the_minimum_current_request_count(self) -> None:
        assert (
            evaluate_latency_anomaly_rule(
                current_p95_ms=400.0, current_requests=MIN_REQUESTS_FOR_ALERT - 1,
                baseline_p95_ms=20.0, baseline_requests=50,
            )
            is None
        )

    def test_none_below_the_minimum_baseline_request_count(self) -> None:
        # Not enough history to call anything a "baseline" yet.
        assert (
            evaluate_latency_anomaly_rule(
                current_p95_ms=400.0, current_requests=20,
                baseline_p95_ms=20.0, baseline_requests=MIN_REQUESTS_FOR_BASELINE - 1,
            )
            is None
        )

    def test_exactly_at_the_multiplier_does_not_fire(self) -> None:
        baseline = ANOMALY_MIN_BASELINE_MS * 2  # above the floor, so it's the operative baseline
        assert (
            evaluate_latency_anomaly_rule(
                current_p95_ms=baseline * ANOMALY_MULTIPLIER, current_requests=20,
                baseline_p95_ms=baseline, baseline_requests=50,
            )
            is None
        )
        rule = evaluate_latency_anomaly_rule(
            current_p95_ms=baseline * ANOMALY_MULTIPLIER + 1, current_requests=20,
            baseline_p95_ms=baseline, baseline_requests=50,
        )
        assert rule is not None
