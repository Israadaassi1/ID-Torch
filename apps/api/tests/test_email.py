"""Email delivery (FR-16.1, FR-14.4). Pure logic + mocked smtplib. No DB."""

from unittest.mock import MagicMock

import pytest

from studio_api import email
from studio_api.settings import get_settings


@pytest.fixture
def smtp_env(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("STUDIO_SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("STUDIO_SMTP_FROM", "noreply@example.com")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_is_configured_false_by_default() -> None:
    assert email.is_configured() is False


def test_is_configured_true_once_smtp_host_is_set(smtp_env: None) -> None:
    assert email.is_configured() is True


async def test_send_email_skips_and_returns_false_when_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    smtp_cls = MagicMock()
    monkeypatch.setattr("studio_api.email.smtplib.SMTP", smtp_cls)

    sent = await email.send_email("user@example.com", "Subject", "Body")

    assert sent is False
    smtp_cls.assert_not_called()


async def test_send_email_delivers_via_smtp_when_configured(
    smtp_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    smtp_instance = MagicMock()
    smtp_instance.__enter__ = MagicMock(return_value=smtp_instance)
    smtp_instance.__exit__ = MagicMock(return_value=False)
    smtp_cls = MagicMock(return_value=smtp_instance)
    monkeypatch.setattr("studio_api.email.smtplib.SMTP", smtp_cls)

    sent = await email.send_email("user@example.com", "Subject", "Body")

    assert sent is True
    smtp_cls.assert_called_once_with("smtp.example.com", 587, timeout=10)
    smtp_instance.starttls.assert_called_once()
    sent_message = smtp_instance.send_message.call_args[0][0]
    assert sent_message["To"] == "user@example.com"
    assert sent_message["From"] == "noreply@example.com"
    assert sent_message["Subject"] == "Subject"


async def test_send_email_swallows_smtp_errors_and_returns_false(
    smtp_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    smtp_cls = MagicMock(side_effect=OSError("connection refused"))
    monkeypatch.setattr("studio_api.email.smtplib.SMTP", smtp_cls)

    sent = await email.send_email("user@example.com", "Subject", "Body")

    assert sent is False


async def test_send_email_skips_login_when_no_smtp_user(
    smtp_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    smtp_instance = MagicMock()
    smtp_instance.__enter__ = MagicMock(return_value=smtp_instance)
    smtp_instance.__exit__ = MagicMock(return_value=False)
    smtp_cls = MagicMock(return_value=smtp_instance)
    monkeypatch.setattr("studio_api.email.smtplib.SMTP", smtp_cls)

    await email.send_email("user@example.com", "Subject", "Body")

    smtp_instance.login.assert_not_called()


async def test_send_email_logs_in_when_smtp_user_is_set(
    smtp_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STUDIO_SMTP_USER", "svc")
    monkeypatch.setenv("STUDIO_SMTP_PASSWORD", "secret")
    get_settings.cache_clear()

    smtp_instance = MagicMock()
    smtp_instance.__enter__ = MagicMock(return_value=smtp_instance)
    smtp_instance.__exit__ = MagicMock(return_value=False)
    smtp_cls = MagicMock(return_value=smtp_instance)
    monkeypatch.setattr("studio_api.email.smtplib.SMTP", smtp_cls)

    await email.send_email("user@example.com", "Subject", "Body")

    smtp_instance.login.assert_called_once_with("svc", "secret")
