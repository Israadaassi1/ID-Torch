"""Serving alert rules (R6.3, FR-14.4): latency and error-rate thresholds.

Evaluated against the same rollup metrics already computed for the Deploy
page's console (monitor/service.py's rollup_metrics) — no new telemetry,
just a threshold check that nothing previously performed: alerts only ever
came from drift.py's input-drift check, never from a slow or failing
endpoint. Mirrors drift.py's own Alert-creation/email/event pattern closely
on purpose, rather than inventing a second convention for the same model."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from studio_api.email import send_email
from studio_api.events.service import emit
from studio_api.jobs.runtime import JobContext, job_handler
from studio_api.models import Alert, AlertSeverity, Deployment, Project, User
from studio_api.monitor.service import live_metrics

DEFAULT_P95_LATENCY_MS = 2000.0
DEFAULT_ERROR_RATE = 0.05  # 5%
CRITICAL_ERROR_RATE = 0.25  # 25% — matches drift's PSI warning/critical split in spirit
# Below this many requests in the window, a threshold breach is as likely
# to be one slow/failed request as a real trend — not enough signal yet.
MIN_REQUESTS_FOR_ALERT = 10
# An unacknowledged alert of the same kind raised this recently is treated
# as still open — re-raising every hour on an unresolved problem would just
# spam the inbox the badge and email already cover.
SUPPRESS_REPEAT_WITHIN = timedelta(hours=6)


@dataclass
class AlertRule:
    kind: str  # stable prefix for de-duplication, e.g. "High latency"
    title: str
    body_md: str
    severity: AlertSeverity


def evaluate_latency_rule(
    p95_ms: float, requests: int, threshold_ms: float = DEFAULT_P95_LATENCY_MS
) -> AlertRule | None:
    if requests < MIN_REQUESTS_FOR_ALERT or p95_ms <= threshold_ms:
        return None
    return AlertRule(
        kind="High latency",
        title=f"High latency: p95 {p95_ms:.0f}ms",
        body_md=(
            f"p95 latency over the last hour was {p95_ms:.0f}ms, above the "
            f"{threshold_ms:.0f}ms threshold, across {requests} requests."
        ),
        severity=AlertSeverity.warning,
    )


def evaluate_error_rate_rule(
    errors: int, requests: int, threshold: float = DEFAULT_ERROR_RATE
) -> AlertRule | None:
    if requests < MIN_REQUESTS_FOR_ALERT:
        return None
    rate = errors / requests
    if rate <= threshold:
        return None
    return AlertRule(
        kind="High error rate",
        title=f"High error rate: {rate:.1%}",
        body_md=(
            f"{errors} of {requests} requests failed in the last hour "
            f"({rate:.1%}), above the {threshold:.1%} threshold."
        ),
        severity=AlertSeverity.critical if rate >= CRITICAL_ERROR_RATE else AlertSeverity.warning,
    )


@job_handler("analysis.serving_alert_check")
async def serving_alert_check(ctx: JobContext) -> None:
    from studio_api.datasets.ingest import _sessions

    deployment_id = uuid.UUID(str(ctx.args["deployment_id"]))
    engine, sessions = _sessions()
    try:
        await _check_serving_alerts(sessions, deployment_id)
    finally:
        await engine.dispose()


async def _check_serving_alerts(
    sessions: async_sessionmaker[AsyncSession],
    deployment_id: uuid.UUID,
) -> None:
    async with sessions() as session:
        deployment = await session.get(Deployment, deployment_id)
        if deployment is None:
            return
        project_id = deployment.project_id
        metrics = await live_metrics(session, deployment_id)

    rules = [
        evaluate_latency_rule(metrics["p95_ms"], metrics["requests_window"]),
        evaluate_error_rate_rule(metrics["errors_window"], metrics["requests_window"]),
    ]
    for rule in rules:
        if rule is None:
            continue
        async with sessions() as session:
            recent = await session.scalar(
                select(Alert).where(
                    Alert.deployment_id == deployment_id,
                    Alert.title.startswith(rule.kind),
                    Alert.created_at >= datetime.now(UTC) - SUPPRESS_REPEAT_WITHIN,
                )
            )
            if recent is not None:
                continue

            session.add(
                Alert(
                    project_id=project_id,
                    deployment_id=deployment_id,
                    severity=rule.severity,
                    title=rule.title,
                    body_md=rule.body_md,
                )
            )
            await session.commit()

            project = await session.get(Project, project_id)
            owner = await session.get(User, project.owner_id) if project is not None else None
            if project is not None and owner is not None:
                await send_email(
                    owner.email,
                    f"[{rule.severity.value.title()}] {rule.title} in {project.name}",
                    f"{rule.body_md} Review the alert in Studio for details.",
                )

        await emit(
            None,
            event="deployment.serving_alert",
            project_id=project_id,
            payload={"deployment_id": str(deployment_id), "kind": rule.kind},
            record_activity=False,
        )
