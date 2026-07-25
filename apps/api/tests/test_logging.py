"""JsonFormatter — the sink every log line flows through (NFR-6)."""

import json
import logging
import re
from typing import Any

from studio_api.logging import JsonFormatter, request_id_var


def _record(msg: str = "hello", exc_info: Any = None) -> logging.LogRecord:
    return logging.LogRecord(
        name="studio.test", level=logging.INFO, pathname=__file__, lineno=1,
        msg=msg, args=(), exc_info=exc_info,
    )


def test_emits_iso8601_utc_millisecond_timestamp() -> None:
    payload = json.loads(JsonFormatter().format(_record()))
    # e.g. 2026-07-25T15:30:45.123Z — millisecond precision, explicit UTC.
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", payload["ts"])
    assert payload["level"] == "INFO"
    assert payload["message"] == "hello"


def test_includes_request_id_when_set_and_omits_it_otherwise() -> None:
    fmt = JsonFormatter()
    assert "request_id" not in json.loads(fmt.format(_record()))

    token = request_id_var.set("req-abc")
    try:
        assert json.loads(fmt.format(_record()))["request_id"] == "req-abc"
    finally:
        request_id_var.reset(token)


def test_merges_extra_fields() -> None:
    rec = _record()
    rec.extra_fields = {"project_id": "p1", "count": 3}  # type: ignore[attr-defined]
    payload = json.loads(JsonFormatter().format(rec))
    assert payload["project_id"] == "p1" and payload["count"] == 3


def test_captures_exception_text() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        rec = _record(exc_info=sys.exc_info())
    payload = json.loads(JsonFormatter().format(rec))
    assert "ValueError: boom" in payload["exc"]
