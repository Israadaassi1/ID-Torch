"""Monitoring tests (FR-14): prediction logging, metrics, drift + alerts.

The PSI math is unit-tested pure; the pipeline is driven by real
predictions against a deployed endpoint (reusing the deploy helpers)."""

from typing import Any

import httpx

from helpers import make_project, make_user
from studio_api.models import DriftSeverity
from studio_api.monitor.drift import psi, severity_for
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

        # An alert was raised and is listed.
        r = await client.get(f"/api/v1/projects/{pid}/alerts", headers=user["headers"])
        alerts = r.json()
        assert len(alerts) == 1
        alert_id = alerts[0]["id"]
        assert "drift" in alerts[0]["title"].lower()

        # Acknowledge it → drops off the open list.
        r = await client.post(
            f"/api/v1/alerts/{alert_id}/ack", headers=user["headers"]
        )
        assert r.status_code == 200
        r = await client.get(f"/api/v1/projects/{pid}/alerts", headers=user["headers"])
        assert r.json() == []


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
