"""Monitoring tests (FR-14): prediction logging, metrics, drift + alerts.

The PSI math is unit-tested pure; the pipeline is driven by real
predictions against a deployed endpoint (reusing the deploy helpers)."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from sqlalchemy import select

from helpers import make_project, make_user
from studio_api import quotas
from studio_api.agent import llm_client
from studio_api.agent.llm_client import LlmUsage
from studio_api.datasets.ingest import _sessions
from studio_api.models import (
    AiUsage,
    Alert,
    AlertSeverity,
    DriftReport,
    DriftSeverity,
    PredictionLog,
)
from studio_api.monitor import drift, serving_alerts
from studio_api.monitor.drift import (
    missing_shares,
    missing_values_rule,
    psi,
    read_table,
    severity_for,
)
from test_datasets import create_dataset, upload_and_complete
from test_deploy import _registered_version

# --- PSI (pure) --------------------------------------------------------------


def test_psi_zero_for_identical() -> None:
    sample = [float(i % 10) for i in range(200)]
    assert psi(sample, sample) < 1e-6


def test_psi_grows_with_shift() -> None:
    baseline = [0.0 + (i % 5) * 0.1 for i in range(200)]  # ~[0,0.4]
    shifted = [3.0 + (i % 5) * 0.1 for i in range(200)]   # ~[3,3.4]
    assert psi(baseline, shifted) > 0.25  # significant


def test_severity_bands() -> None:
    assert severity_for(0.05) == DriftSeverity.ok
    assert severity_for(0.15) == DriftSeverity.warning
    assert severity_for(0.40) == DriftSeverity.critical


# --- Pipeline ----------------------------------------------------------------


async def _deployed_endpoint(
    client: httpx.AsyncClient, user: dict[str, Any], pid: str
) -> tuple[str, str, str]:
    """Returns (deployment_id, slug, endpoint_key)."""
    version = await _registered_version(client, user, pid)
    d = (await client.post(
        f"/api/v1/projects/{pid}/deployments",
        json={"registry_version_id": version, "name": "mon"},
        headers=user["headers"],
    )).json()
    assert d["status"] == "healthy", d
    key = (await client.post(
        f"/api/v1/deployments/{d['id']}/keys",
        json={"name": "k"}, headers=user["headers"],
    )).json()["key"]
    return d["id"], d["slug"], key


async def test_predictions_are_logged_and_metrics_computed(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "monitor")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)

        for _ in range(5):
            r = await client.post(
                f"/api/v1/endpoints/{slug}/predict",
                json={"inputs": [1.0, 1.0]},
                headers={"x-endpoint-key": key},
            )
            assert r.status_code == 200

        r = await client.get(
            f"/api/v1/deployments/{deployment_id}/metrics", headers=user["headers"]
        )
        assert r.status_code == 200, r.text
        metrics = r.json()
        assert metrics["total_predictions"] == 5
        assert metrics["requests_window"] == 5
        assert metrics["errors_window"] == 0
        assert metrics["p95_ms"] >= 0


async def test_an_open_window_counts_rows_stamped_ahead_of_this_hosts_clock(
    client: httpx.AsyncClient, db_session: Any,
) -> None:
    """created_at comes from the database's clock, which may run ahead."""
    import uuid as uuid_mod
    from datetime import UTC, datetime, timedelta

    from studio_api.models import PredictionLog
    from studio_api.monitor.service import rollup_metrics

    async with client:
        user = await make_user(client, "monitor-skew")
        pid = await make_project(client, user)
        deployment_id, _slug, _key = await _deployed_endpoint(client, user, pid)
        deployment = uuid_mod.UUID(deployment_id)

        db_session.add(PredictionLog(
            deployment_id=deployment, inputs=[1.0, 1.0], prediction={}, latency_ms=1.0,
            is_error=False, created_at=datetime.now(UTC) + timedelta(seconds=30),
        ))
        await db_session.commit()

        assert (await rollup_metrics(db_session, deployment)).requests == 1
        bounded = await rollup_metrics(db_session, deployment, window_end=datetime.now(UTC))
        assert bounded.requests == 0  # an explicit end still bounds the window


async def test_requests_per_minute_is_a_rate_not_a_raw_count(
    client: httpx.AsyncClient,
) -> None:
    """R6.4: comparable across windows of different lengths, unlike the
    existing raw requests_window count."""
    async with client:
        user = await make_user(client, "monitor-rate")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)

        for _ in range(3):
            r = await client.post(
                f"/api/v1/endpoints/{slug}/predict",
                json={"inputs": [1.0, 1.0]},
                headers={"x-endpoint-key": key},
            )
            assert r.status_code == 200, r.text

        r = await client.get(
            f"/api/v1/deployments/{deployment_id}/metrics", headers=user["headers"]
        )
        metrics = r.json()
        assert metrics["requests_window"] == 3
        assert metrics["requests_per_minute"] == round(3 / 60, 2)  # default window: 60 min


async def test_feature_statistics_reflects_real_traffic(
    client: httpx.AsyncClient,
) -> None:
    """R6.4, FR-14.2: per-feature stats from the endpoint's real recent
    inputs, distinct from drift's "vs. the training baseline" question."""
    async with client:
        user = await make_user(client, "monitor-features")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)

        for inputs in ([0.0, 10.0], [2.0, 20.0], [4.0, 30.0]):
            r = await client.post(
                f"/api/v1/endpoints/{slug}/predict",
                json={"inputs": inputs},
                headers={"x-endpoint-key": key},
            )
            assert r.status_code == 200, r.text

        r = await client.get(
            f"/api/v1/deployments/{deployment_id}/feature-statistics",
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        stats = r.json()
        assert len(stats) == 2
        assert stats[0]["feature_index"] == 0
        assert stats[0]["count"] == 3
        assert stats[0]["mean"] == 2.0  # (0+2+4)/3
        assert stats[0]["min"] == 0.0
        assert stats[0]["max"] == 4.0
        assert stats[1]["mean"] == 20.0  # (10+20+30)/3


async def test_sampling_rate_zero_skips_successes_but_always_logs_errors(
    client: httpx.AsyncClient,
) -> None:
    """R6.4: sampling thins out routine successful traffic to save
    storage/query cost, but must never hide a real error."""
    async with client:
        user = await make_user(client, "monitor-sampling")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)

        r = await client.patch(
            f"/api/v1/deployments/{deployment_id}/sampling-rate",
            json={"sampling_rate": 0.0},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        assert r.json()["sampling_rate"] == 0.0

        for _ in range(4):
            r = await client.post(
                f"/api/v1/endpoints/{slug}/predict",
                json={"inputs": [1.0, 1.0]},
                headers={"x-endpoint-key": key},
            )
            assert r.status_code == 200, r.text

        # The model expects 2 features; 4 fails inside the forward pass —
        # the same real-error trigger test_high_error_rate_raises_a_serving_alert uses.
        await client.post(
            f"/api/v1/endpoints/{slug}/predict",
            json={"inputs": [0.0, 0.0, 0.0, 0.0]},
            headers={"x-endpoint-key": key},
        )

        r = await client.get(
            f"/api/v1/deployments/{deployment_id}/metrics", headers=user["headers"]
        )
        metrics = r.json()
        assert metrics["total_predictions"] == 1  # only the error; 4 successes sampled out
        assert metrics["errors_window"] == 1


async def test_set_sampling_rate_requires_editor(client: httpx.AsyncClient) -> None:
    async with client:
        from helpers import add_member

        owner = await make_user(client, "sampling-owner")
        viewer = await make_user(client, "sampling-viewer")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, viewer, "viewer")
        deployment_id, _slug, _key = await _deployed_endpoint(client, owner, pid)

        r = await client.patch(
            f"/api/v1/deployments/{deployment_id}/sampling-rate",
            json={"sampling_rate": 0.5},
            headers=viewer["headers"],
        )
        assert r.status_code == 403


async def test_drift_detected_and_alert_raised(
    client: httpx.AsyncClient, db_session: Any
) -> None:
    async with client:
        user = await make_user(client, "drifter")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)

        # The training data lives around [0,1] and [3,4]. Send a burst of
        # far-out-of-distribution inputs to force input drift.
        for _ in range(40):
            await client.post(
                f"/api/v1/endpoints/{slug}/predict",
                json={"inputs": [50.0, 50.0]},
                headers={"x-endpoint-key": key},
            )

        # Trigger drift (runs eagerly).
        r = await client.post(
            f"/api/v1/deployments/{deployment_id}/drift-check", headers=user["headers"]
        )
        assert r.status_code == 202, r.text

        r = await client.get(
            f"/api/v1/deployments/{deployment_id}/drift-reports", headers=user["headers"]
        )
        reports = r.json()
        assert len(reports) == 1
        report = reports[0]
        assert report["severity"] in ("warning", "critical")
        assert report["input_drift"]["max_psi"] > 0.1
        stored = await db_session.scalar(
            select(DriftReport.data_quality).where(DriftReport.id == uuid.UUID(report["id"]))
        )
        assert stored["missing_rate"] == {"feature_0": 0.0, "feature_1": 0.0}

        # An alert was raised and is listed.
        r = await client.get(f"/api/v1/projects/{pid}/alerts", headers=user["headers"])
        alerts = [a for a in r.json() if "drift" in a["title"].lower()]
        assert len(alerts) == 1
        alert_id = alerts[0]["id"]

        # Acknowledge it → drops off the open list.
        r = await client.post(
            f"/api/v1/alerts/{alert_id}/ack", headers=user["headers"]
        )
        assert r.status_code == 200
        r = await client.get(f"/api/v1/projects/{pid}/alerts", headers=user["headers"])
        assert alert_id not in [a["id"] for a in r.json()]


async def test_drift_skips_without_enough_samples(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "sparse")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)

        # Only 2 predictions — below MIN_RECENT → no report, no alert.
        for _ in range(2):
            await client.post(
                f"/api/v1/endpoints/{slug}/predict",
                json={"inputs": [1.0, 1.0]},
                headers={"x-endpoint-key": key},
            )
        await client.post(
            f"/api/v1/deployments/{deployment_id}/drift-check", headers=user["headers"]
        )
        r = await client.get(
            f"/api/v1/deployments/{deployment_id}/drift-reports", headers=user["headers"]
        )
        assert r.json() == []


# --- Serving alerts (R6.3) ----------------------------------------------------


async def test_high_error_rate_raises_a_serving_alert(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "flaky")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)

        # The model expects 2 features; sending 4 fails inside the forward
        # pass, which log_prediction records as is_error=True (deploy/
        # router.py's endpoint_predict). 12 failures clears both
        # MIN_REQUESTS_FOR_ALERT and DEFAULT_ERROR_RATE.
        for _ in range(12):
            await client.post(
                f"/api/v1/endpoints/{slug}/predict",
                json={"inputs": [0.0, 0.0, 0.0, 0.0]},
                headers={"x-endpoint-key": key},
            )

        r = await client.post(
            f"/api/v1/deployments/{deployment_id}/serving-alert-check", headers=user["headers"]
        )
        assert r.status_code == 202, r.text

        r = await client.get(f"/api/v1/projects/{pid}/alerts", headers=user["headers"])
        alerts = r.json()
        assert len(alerts) == 1
        assert "error rate" in alerts[0]["title"].lower()
        assert alerts[0]["severity"] == "critical"  # 100% error rate >= CRITICAL_ERROR_RATE


async def test_a_repeat_check_does_not_duplicate_an_unresolved_alert(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "flaky2")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)

        for _ in range(12):
            await client.post(
                f"/api/v1/endpoints/{slug}/predict",
                json={"inputs": [0.0, 0.0, 0.0, 0.0]},
                headers={"x-endpoint-key": key},
            )

        for _ in range(2):
            await client.post(
                f"/api/v1/deployments/{deployment_id}/serving-alert-check",
                headers=user["headers"],
            )

        r = await client.get(f"/api/v1/projects/{pid}/alerts", headers=user["headers"])
        assert len(r.json()) == 1  # not two — the second check saw a still-open alert


async def test_latency_anomaly_fires_even_though_far_under_the_fixed_threshold(
    client: httpx.AsyncClient, db_session: Any,
) -> None:
    """R6.3: a real 20x relative regression against the deployment's own
    recent baseline — only the anomaly rule can catch this, since 400ms is
    nowhere near the fixed 2000ms threshold. latency_ms/created_at aren't
    settable through the real endpoint (actual inference is near-instant
    and timestamps are server-generated), so the two windows are built with
    direct DB writes — the same kind of setup the HPO promote-gate test
    already uses for a state no API call can reach."""
    import uuid as uuid_mod
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import update

    from studio_api.models import PredictionLog

    async with client:
        user = await make_user(client, "anomaly")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)

        for _ in range(40):
            r = await client.post(
                f"/api/v1/endpoints/{slug}/predict",
                json={"inputs": [1.0, 1.0]},
                headers={"x-endpoint-key": key},
            )
            assert r.status_code == 200, r.text

        now = datetime.now(UTC)
        baseline_time = now - timedelta(hours=2)  # inside the 24h baseline window
        await db_session.execute(
            update(PredictionLog)
            .where(PredictionLog.deployment_id == uuid_mod.UUID(deployment_id))
            .values(created_at=baseline_time, latency_ms=20.0)
        )
        await db_session.commit()

        for _ in range(20):
            r = await client.post(
                f"/api/v1/endpoints/{slug}/predict",
                json={"inputs": [1.0, 1.0]},
                headers={"x-endpoint-key": key},
            )
            assert r.status_code == 200, r.text
        await db_session.execute(
            update(PredictionLog)
            .where(
                PredictionLog.deployment_id == uuid_mod.UUID(deployment_id),
                PredictionLog.created_at > baseline_time,
            )
            .values(latency_ms=400.0)
        )
        await db_session.commit()

        r = await client.post(
            f"/api/v1/deployments/{deployment_id}/serving-alert-check", headers=user["headers"]
        )
        assert r.status_code == 202, r.text

        r = await client.get(f"/api/v1/projects/{pid}/alerts", headers=user["headers"])
        alerts = r.json()
        assert any("Latency anomaly" in a["title"] for a in alerts), alerts


async def test_healthy_traffic_raises_no_serving_alert(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "healthy")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)

        for _ in range(12):
            await client.post(
                f"/api/v1/endpoints/{slug}/predict",
                json={"inputs": [0.0, 0.0]},
                headers={"x-endpoint-key": key},
            )

        r = await client.post(
            f"/api/v1/deployments/{deployment_id}/serving-alert-check", headers=user["headers"]
        )
        assert r.status_code == 202

        r = await client.get(f"/api/v1/projects/{pid}/alerts", headers=user["headers"])
        assert r.json() == []


# --- Missing values in live inputs (FR-14.3) ----------------------------------


async def _send(
    client: httpx.AsyncClient, slug: str, key: str, body: bytes, times: int
) -> list[int]:
    """Raw bytes: `json=` cannot send the NaN literal the endpoint accepts."""
    codes = []
    for _ in range(times):
        r = await client.post(
            f"/api/v1/endpoints/{slug}/predict",
            content=body,
            headers={"x-endpoint-key": key, "content-type": "application/json"},
        )
        codes.append(r.status_code)
    return codes


async def _check_and_list_alerts(
    client: httpx.AsyncClient, user: dict[str, Any], pid: str, deployment_id: str
) -> list[dict[str, Any]]:
    r = await client.post(
        f"/api/v1/deployments/{deployment_id}/drift-check", headers=user["headers"]
    )
    assert r.status_code == 202, r.text
    r = await client.get(f"/api/v1/projects/{pid}/alerts", headers=user["headers"])
    return [a for a in r.json() if a["title"].startswith("Missing input values")]


async def test_missing_values_raise_one_alert_even_with_no_successful_request(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "nulls")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)

        assert set(await _send(client, slug, key, b'{"inputs": [NaN, 1.0]}', 25)) == {422}
        alerts = await _check_and_list_alerts(client, user, pid, deployment_id)
        assert len(alerts) == 1
        assert alerts[0]["severity"] == "critical"
        assert "100%" in alerts[0]["body_md"]

        # Still open: a second check does not raise it again.
        assert len(await _check_and_list_alerts(client, user, pid, deployment_id)) == 1


async def test_one_missing_value_or_too_few_samples_raise_no_alert(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "fewnulls")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)

        await _send(client, slug, key, b'{"inputs": [NaN, 1.0]}', 10)  # below MIN_RECENT
        assert await _check_and_list_alerts(client, user, pid, deployment_id) == []

        await _send(client, slug, key, b'{"inputs": [1.0, 1.0]}', 200)  # 10/210 < 5%
        assert await _check_and_list_alerts(client, user, pid, deployment_id) == []


async def test_a_json_null_is_refused_before_it_is_logged(client: httpx.AsyncClient) -> None:
    """The limit of the check: only NaN and Infinity reach the prediction log."""
    async with client:
        user = await make_user(client, "jsonnull")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)

        assert await _send(client, slug, key, b'{"inputs": [null, 1.0]}', 1) == [422]
        r = await client.get(
            f"/api/v1/deployments/{deployment_id}/metrics", headers=user["headers"]
        )
        assert r.json()["total_predictions"] == 0


def test_missing_shares_allows_for_thinned_successful_traffic() -> None:
    """Errors are always logged, successes only at the sampling rate."""
    rows = [([None, 1.0], True)] * 4 + [([1.0, 1.0], False)] * 20
    found = missing_shares(rows, 2, 0.1)
    assert found is not None
    shares, counts, samples = found
    assert shares == [pytest.approx(4 / 204), 0.0]
    assert counts == [4, 0]
    assert samples == 24
    assert missing_shares(rows, 2, 0.0) is None  # successes were never logged


def test_missing_shares_reads_batches_and_skips_other_widths() -> None:
    rows = [([[None, 1.0], [1.0, None]], True), ([None, None, None], True), ([], True)]
    assert missing_shares(rows, 2, 1.0) == ([0.5, 0.5], [1, 1], 2)


@pytest.mark.parametrize(
    ("training", "live", "count", "expected"),
    [
        (0.5, 0.5, 10, None),  # no more missing than in training
        (0.0, 0.5, 10, AlertSeverity.critical),
        (0.0, 0.1, 2, None),  # too few missing values to be a trend
        (0.0, 0.15, 3, AlertSeverity.warning),
    ],
)
def test_missing_values_rule_compares_with_training(
    training: float, live: float, count: int, expected: AlertSeverity | None
) -> None:
    rule = missing_values_rule(["a"], [training], [live], [count], 20)
    assert (rule.severity if rule else None) == expected


async def test_old_missing_values_are_not_alerted_about_again(
    client: httpx.AsyncClient, db_session: Any
) -> None:
    async with client:
        user = await make_user(client, "oldnulls")
        pid = await make_project(client, user)
        deployment_id, _, _ = await _deployed_endpoint(client, user, pid)

        then = datetime.now(UTC) - timedelta(hours=7)
        db_session.add_all(
            PredictionLog(
                deployment_id=uuid.UUID(deployment_id), inputs=[None, 1.0], prediction={},
                latency_ms=1.0, is_error=True, created_at=then,
            )
            for _ in range(25)
        )
        await db_session.commit()
        assert await _check_and_list_alerts(client, user, pid, deployment_id) == []


def test_training_data_missing_values_are_counted_per_column() -> None:
    rows, missing = read_table("a,b,label\n1,2,x\n,3,y\nNA,nan,x\n4,5,y\n", ["a", "b"])
    assert rows == [[1.0, 2.0], [4.0, 5.0]]
    assert missing == [0.5, 0.25]


# --- AI explanation of alerts (FR-14.4) ----------------------------------------

_AI_USAGE = LlmUsage(
    model="claude-haiku-4-5", input_tokens=50, output_tokens=20,
    cache_read_tokens=0, cache_write_tokens=0,
)


class _Ai:
    """Stands in for the model and the mail server, and notes the order."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, behave: str = "answer") -> None:
        self.events: list[str] = []
        self.prompts: list[str] = []
        self.alerts_committed: list[int] = []
        self.behave = behave
        self.deployment_id = ""
        monkeypatch.setattr(llm_client, "is_configured", lambda: True)
        monkeypatch.setattr(llm_client, "generate_structured", self.generate)
        monkeypatch.setattr(serving_alerts, "send_email", self.send_email)

    async def send_email(self, to: str, subject: str, body: str) -> bool:
        self.events.append("email")
        return True

    async def generate(
        self, schema: type[Any], system: str, user_content: str, **kw: Any
    ) -> tuple[Any, LlmUsage]:
        self.events.append("ai")
        self.prompts.append(user_content)  # before any await the timeout could cut
        if self.behave == "fail":
            raise RuntimeError("provider down")
        if self.behave == "hang":
            await asyncio.sleep(5)
        engine, sessions = _sessions()
        async with sessions() as session:
            mine = select(Alert)
            if self.deployment_id:
                mine = mine.where(Alert.deployment_id == uuid.UUID(self.deployment_id))
            self.alerts_committed.append(len((await session.scalars(mine)).all()))
        await engine.dispose()
        return schema(explanation="Requests are failing.", recommended_action="Check them."), (
            _AI_USAGE
        )


async def _failing_endpoint_alerts(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, name: str, behave: str = "answer"
) -> tuple[_Ai, dict[str, Any], str, str, list[dict[str, Any]]]:
    """Two rules fire at once: slow and failing. The fake AI is installed after
    the upload, which has its own AI report."""
    user = await make_user(client, name)
    pid = await make_project(client, user)
    deployment_id, slug, key = await _deployed_endpoint(client, user, pid)
    # Wrong width: a failed, logged request carrying a recognisable value.
    await _send(client, slug, key, b'{"inputs": [777.25, 1.0, 1.0]}', 1)

    async def bad_metrics(*args: Any) -> dict[str, Any]:
        return {"p95_ms": 5000.0, "requests_window": 20, "errors_window": 20}

    monkeypatch.setattr(serving_alerts, "live_metrics", bad_metrics)
    ai = _Ai(monkeypatch, behave)
    ai.deployment_id = deployment_id
    return ai, user, pid, deployment_id, await _serving_check(client, user, pid, deployment_id)


async def _serving_check(
    client: httpx.AsyncClient, user: dict[str, Any], pid: str, deployment_id: str
) -> list[dict[str, Any]]:
    r = await client.post(
        f"/api/v1/deployments/{deployment_id}/serving-alert-check", headers=user["headers"]
    )
    assert r.status_code == 202, r.text
    r = await client.get(f"/api/v1/projects/{pid}/alerts", headers=user["headers"])
    alerts: list[dict[str, Any]] = r.json()
    return alerts


async def test_alerts_are_stored_and_emailed_before_each_is_explained_once(
    client: httpx.AsyncClient, db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with client:
        ai, user, pid, deployment_id, alerts = await _failing_endpoint_alerts(
            client, monkeypatch, "explained"
        )
        assert ai.events == ["email", "email", "ai", "ai"]
        assert ai.alerts_committed == [2, 2]
        assert {a["ai_recommendation_md"] for a in alerts} == {
            "Requests are failing. Recommended action: Check them."
        }
        assert all("above the" in a["body_md"] for a in alerts)  # fixed text stays
        assert not any("777" in prompt for prompt in ai.prompts)
        mine = select(AiUsage).where(AiUsage.project_id == uuid.UUID(pid))
        usage = (await db_session.scalars(mine.where(AiUsage.purpose == "alert"))).all()
        assert [u.input_tokens for u in usage] == [50, 50]

        await _serving_check(client, user, pid, deployment_id)
        assert len(ai.prompts) == 2


@pytest.mark.parametrize("behave", ["fail", "hang", "over_quota"])
async def test_alerts_keep_their_fixed_text_when_ai_cannot_answer(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, behave: str
) -> None:
    async with client:
        monkeypatch.setattr(serving_alerts, "AI_TIMEOUT_SECONDS", 0.05)
        if behave == "over_quota":

            async def no_quota(*args: Any) -> bool:
                return False

            monkeypatch.setattr(quotas, "ai_quota_ok", no_quota)

        ai, *_, alerts = await _failing_endpoint_alerts(
            client, monkeypatch, f"ai{behave}"[:12], behave
        )
        assert len(alerts) == 2
        assert [a["ai_recommendation_md"] for a in alerts] == [None, None]
        assert ai.events.count("email") == 2
        assert len(ai.prompts) == (0 if behave == "over_quota" else 2)


async def test_the_missing_values_alert_is_explained(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with client:
        user = await make_user(client, "nullsai")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)

        await _send(client, slug, key, b'{"inputs": [NaN, 1.0]}', 25)
        ai = _Ai(monkeypatch)
        alerts = await _check_and_list_alerts(client, user, pid, deployment_id)
        assert alerts[0]["ai_recommendation_md"].startswith("Requests are failing.")
        assert ai.events == ["email", "ai"]


# --- Review round 2 -----------------------------------------------------------


async def _deployed_with_numeric_target(
    client: httpx.AsyncClient, user: dict[str, Any], pid: str
) -> tuple[str, str, str]:
    """Trained with `target`, a numeric column, as the label."""
    dataset = await create_dataset(client, user["headers"], pid, "num")
    csv = b"f1,f2,target\n0,0,0\n1,1,1\n3,3,0\n4,4,1\n0.2,0.1,0\n3.8,3.9,1\n"
    r = await upload_and_complete(client, user["headers"], dataset["id"], "d.csv", csv)
    dataset_version = r.json()["id"]
    r = await client.post(
        f"/api/v1/projects/{pid}/models",
        json={"name": "mlp", "task": "tabular_classification", "template": "tabular_mlp",
              "template_params": {"num_features": 2, "num_outputs": 2}},
        headers=user["headers"],
    )
    r = await client.post(
        f"/api/v1/projects/{pid}/runs",
        json={"model_version_id": r.json()["id"], "dataset_version_id": dataset_version,
              "config": {"epochs": 1, "label_column": "target"}},
        headers=user["headers"],
    )
    run = r.json()
    assert run["status"] == "succeeded", r.text
    r = await client.post(
        f"/api/v1/projects/{pid}/registry", json={"name": "num"}, headers=user["headers"]
    )
    r = await client.post(
        f"/api/v1/registry/{r.json()['id']}/versions",
        json={"run_id": run["id"]}, headers=user["headers"],
    )
    d = (await client.post(
        f"/api/v1/projects/{pid}/deployments",
        json={"registry_version_id": r.json()["id"], "name": "num"}, headers=user["headers"],
    )).json()
    assert d["status"] == "healthy", d
    key = (await client.post(
        f"/api/v1/deployments/{d['id']}/keys", json={"name": "k"}, headers=user["headers"]
    )).json()["key"]
    return d["id"], d["slug"], key


async def test_a_numeric_label_is_not_read_as_a_feature(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "numtarget")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_with_numeric_target(client, user, pid)

        await _send(client, slug, key, b'{"inputs": [NaN, 1.0]}', 25)
        assert len(await _check_and_list_alerts(client, user, pid, deployment_id)) == 1


def _logged(monkeypatch: pytest.MonkeyPatch, level: str) -> list[str]:
    """Not caplog: the app's logging setup drops its handler."""
    lines: list[str] = []
    monkeypatch.setattr(
        drift.logger, level, lambda message, *args, **kwargs: lines.append(message % args)
    )
    return lines


async def test_a_width_the_training_columns_do_not_have_is_logged(
    client: httpx.AsyncClient, db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    warned = _logged(monkeypatch, "warning")
    async with client:
        user = await make_user(client, "widths")
        pid = await make_project(client, user)
        deployment_id, _, _ = await _deployed_endpoint(client, user, pid)
        db_session.add_all(
            PredictionLog(
                deployment_id=uuid.UUID(deployment_id), inputs=[1.0, 1.0, 1.0],
                prediction={}, latency_ms=1.0, is_error=False,
            )
            for _ in range(25)
        )
        await db_session.commit()
        await _check_and_list_alerts(client, user, pid, deployment_id)
        assert any("do not match the 2 training columns" in line for line in warned)
        r = await client.get(
            f"/api/v1/deployments/{deployment_id}/drift-reports", headers=user["headers"]
        )
        assert r.json() == []  # nothing comparable: no report on wrong columns


async def test_overlapping_checks_raise_one_alert(
    client: httpx.AsyncClient, db_session: Any
) -> None:
    async with client:
        user = await make_user(client, "overlap")
        pid = await make_project(client, user)
        deployment_id, _, _ = await _deployed_endpoint(client, user, pid)
    engine, sessions = _sessions()
    try:
        for attempt in range(5):
            rule = serving_alerts.AlertRule(
                kind=f"Race {attempt}", title=f"Race {attempt}", body_md="b",
                severity=AlertSeverity.warning,
            )
            made = await asyncio.gather(
                *(
                    serving_alerts.raise_alert(
                        sessions, uuid.UUID(pid), uuid.UUID(deployment_id), rule
                    )
                    for _ in range(2)
                )
            )
            assert len([m for m in made if m is not None]) == 1
    finally:
        await engine.dispose()


async def test_a_warning_that_turns_critical_is_alerted_again(
    client: httpx.AsyncClient, db_session: Any
) -> None:
    async with client:
        user = await make_user(client, "escalate")
        pid = await make_project(client, user)
        deployment_id, _, _ = await _deployed_endpoint(client, user, pid)
    engine, sessions = _sessions()

    async def check(severity: AlertSeverity) -> bool:
        rule = serving_alerts.AlertRule(kind="Drift", title="Drift", body_md="b", severity=severity)
        made = await serving_alerts.raise_alert(
            sessions, uuid.UUID(pid), uuid.UUID(deployment_id), rule
        )
        return made is not None

    try:
        assert await check(AlertSeverity.warning)
        assert not await check(AlertSeverity.warning)
        assert await check(AlertSeverity.critical)
        assert not await check(AlertSeverity.critical)
        assert not await check(AlertSeverity.warning)
    finally:
        await engine.dispose()


async def _drifting_endpoint(
    client: httpx.AsyncClient, name: str
) -> tuple[dict[str, Any], str, str]:
    user = await make_user(client, name)
    pid = await make_project(client, user)
    deployment_id, slug, key = await _deployed_endpoint(client, user, pid)
    await _send(client, slug, key, b'{"inputs": [50.0, 50.0]}', 25)
    return user, pid, deployment_id


async def _drift_state(
    client: httpx.AsyncClient, user: dict[str, Any], pid: str, deployment_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Runs a check; returns (reports, input-drift alerts)."""
    await _check_and_list_alerts(client, user, pid, deployment_id)
    reports = (await client.get(
        f"/api/v1/deployments/{deployment_id}/drift-reports", headers=user["headers"]
    )).json()
    alerts = (await client.get(
        f"/api/v1/projects/{pid}/alerts", headers=user["headers"]
    )).json()
    return reports, [a for a in alerts if a["title"].startswith("Input drift")]


@pytest.mark.parametrize("behave", ["fail", "hang"])
async def test_a_drift_alert_survives_an_ai_that_cannot_answer(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, behave: str
) -> None:
    async with client:
        user, pid, deployment_id = await _drifting_endpoint(client, f"drift{behave}")
        ai = _Ai(monkeypatch, behave)
        monkeypatch.setattr(serving_alerts, "AI_TIMEOUT_SECONDS", 0.05)
        reports, alerts = await _drift_state(client, user, pid, deployment_id)
        assert len(reports) == 1 and len(alerts) == 1
        assert reports[0]["narrative_md"] is None
        assert alerts[0]["ai_recommendation_md"] is None
        assert "email" in ai.events


async def test_a_drift_alert_is_explained_once_and_not_repeated(
    client: httpx.AsyncClient, db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with client:
        user, pid, deployment_id = await _drifting_endpoint(client, "driftok")
        ai = _Ai(monkeypatch)
        reports, alerts = await _drift_state(client, user, pid, deployment_id)
        assert alerts[0]["ai_recommendation_md"].startswith("Requests are failing.")
        assert reports[0]["narrative_md"] == alerts[0]["ai_recommendation_md"]
        assert ai.events[0] == "email"
        assert any("f1" in prompt and "PSI" in prompt for prompt in ai.prompts)
        calls = len(ai.prompts)

        reports, alerts = await _drift_state(client, user, pid, deployment_id)
        assert len(reports) == 2 and len(alerts) == 1
        assert len(ai.prompts) == calls
        usage = await db_session.scalars(
            select(AiUsage).where(
                AiUsage.project_id == uuid.UUID(pid), AiUsage.purpose == "alert"
            )
        )
        assert len(usage.all()) == calls


async def test_one_bad_batch_is_not_a_trend(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "onebatch")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)
        batch = b'{"inputs": [' + b",".join([b"[NaN, 1.0]"] * 25) + b"]}"
        await _send(client, slug, key, batch, 1)
        assert await _check_and_list_alerts(client, user, pid, deployment_id) == []


@pytest.mark.parametrize(("value", "expected"), [(50.0, 1), (2.0, 0)])
async def test_values_outside_the_training_range_raise_an_alert(
    client: httpx.AsyncClient, value: float, expected: int
) -> None:
    async with client:
        user = await make_user(client, f"range{expected}")
        pid = await make_project(client, user)
        deployment_id, slug, key = await _deployed_endpoint(client, user, pid)
        await _send(client, slug, key, b'{"inputs": [%r, 1.0]}' % value, 25)
        await _check_and_list_alerts(client, user, pid, deployment_id)
        alerts = (await client.get(
            f"/api/v1/projects/{pid}/alerts", headers=user["headers"]
        )).json()
        found = [a for a in alerts if a["title"].startswith("Out-of-range input values")]
        assert len(found) == expected
        assert all("f1" in a["body_md"] and "f2" not in a["body_md"] for a in found)


async def test_a_check_with_sampling_off_says_so(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    noted = _logged(monkeypatch, "info")
    async with client:
        user = await make_user(client, "nosample")
        pid = await make_project(client, user)
        deployment_id, _, _ = await _deployed_endpoint(client, user, pid)
        r = await client.patch(
            f"/api/v1/deployments/{deployment_id}/sampling-rate",
            json={"sampling_rate": 0}, headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        await _check_and_list_alerts(client, user, pid, deployment_id)
        assert any("sampling rate is 0" in line for line in noted)
