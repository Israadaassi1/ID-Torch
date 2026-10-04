"""Outbound email (FR-16.1 invitations, FR-14.4 alerts).

Uses smtplib directly — no new dependency — run off the event loop via
asyncio.to_thread, the same pattern used everywhere else in this codebase
for a sync library (e.g. explain/predict.py's torch calls). Without SMTP
configured (the default), sends are skipped and logged: the same
degrade-mode philosophy as agent/llm_client.py's is_configured() — an
invitation still works via its copyable link, an alert still lands in the
in-app inbox, so a missing/broken mail server must never fail the action
that triggered it."""

import asyncio
import logging
import smtplib
from email.message import EmailMessage

from studio_api.settings import get_settings

logger = logging.getLogger("studio.email")


def is_configured() -> bool:
    return bool(get_settings().smtp_host)


def _send_sync(to: str, subject: str, body: str) -> None:
    settings = get_settings()
    message = EmailMessage()
    message["From"] = settings.smtp_from
    message["To"] = to
    message["Subject"] = subject
    message.set_content(body)

    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=10) as smtp:
        if settings.smtp_use_tls:
            smtp.starttls()
        if settings.smtp_user:
            smtp.login(settings.smtp_user, settings.smtp_password)
        smtp.send_message(message)


async def send_email(to: str, subject: str, body: str) -> bool:
    """Best-effort. Returns whether a send was attempted and succeeded —
    callers use this for logging/telemetry, never to gate the action that
    triggered the email (that already happened by the time this runs)."""
    if not is_configured():
        logger.info("SMTP not configured — skipping email to %s: %s", to, subject)
        return False
    try:
        await asyncio.to_thread(_send_sync, to, subject, body)
        return True
    except Exception:  # noqa: BLE001 — a mail server failure is data, not a crash
        logger.warning("failed to send email to %s", to, exc_info=True)
        return False
