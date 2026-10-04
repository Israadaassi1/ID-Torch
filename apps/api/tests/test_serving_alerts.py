"""Serving alert rules (R6.3, FR-14.4). Pure — no DB, no job runtime."""

from studio_api.models import AlertSeverity
from studio_api.monitor.serving_alerts import (
    CRITICAL_ERROR_RATE,
    DEFAULT_ERROR_RATE,
    DEFAULT_P95_LATENCY_MS,
    MIN_REQUESTS_FOR_ALERT,
    evaluate_error_rate_rule,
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
