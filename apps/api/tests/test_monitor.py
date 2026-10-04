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
