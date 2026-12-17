"""Tests for the health endpoint, request IDs, and JSON log lines. No real services are called."""

import json
import logging
from types import SimpleNamespace

from fastapi import Depends
from fastapi.testclient import TestClient
from opentelemetry import context as otel_context
from opentelemetry import trace
from pydantic import SecretStr

from app.api import auth, main
from app.api.main import app
from app.config.settings import get_settings
from app.db.connection import get_db
from app.observability import configure_logging, get_logger, logs, tracing

client = TestClient(app)


def find_json_log(captured: str, event: str) -> dict:
    """Return the JSON log record with the given event name from stdout."""
    for line in captured.splitlines():
        if line.startswith("{"):
            record = json.loads(line)
            if record.get("event") == event:
                return record
    raise AssertionError(f"no JSON log record for event {event!r}")


def test_health_returns_ok_and_echoes_request_id() -> None:
    """A valid client request ID is returned unchanged."""
    response = client.get("/health", headers={"x-request-id": "req-123"})
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["x-request-id"] == "req-123"


def test_request_that_raises_is_logged_as_500(capsys) -> None:  # type: ignore[no-untyped-def]
    """An unhandled error still writes one request log line, with status 500."""

    def boom() -> None:
        """Fail the way a bug in a route would."""
        raise RuntimeError("boom")

    configure_logging("INFO")
    app.add_api_route("/test-boom", boom)
    try:
        response = TestClient(app, raise_server_exceptions=False).get("/test-boom")
    finally:
        app.router.routes.pop()
    assert response.status_code == 500
    record = find_json_log(capsys.readouterr().out, "request_completed")
    assert record["status_code"] == 500
    assert record["path"] == "/test-boom"


def test_get_logger_made_before_configure_logs_json(capsys) -> None:  # type: ignore[no-untyped-def]
    """A module logger made at import time writes JSON once configure_logging has run."""
    early = get_logger("tests.early")
    configure_logging("INFO")
    early.info("early_logger_event", count=2)
    record = find_json_log(capsys.readouterr().out, "early_logger_event")
    assert record["count"] == 2


def test_get_logger_sets_logging_up_from_settings_and_log_stream(capsys, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The first get_logger call configures logging; LOG_STREAM=stderr keeps stdout clean."""
    fake = SimpleNamespace(log_level="INFO", google_cloud_project="", log_stream="stderr")
    monkeypatch.setattr(logs, "get_settings", lambda: fake)
    monkeypatch.setattr(logs, "_configured", False)
    try:
        get_logger("tests.stream").info("stream_event")
        captured = capsys.readouterr()
        assert captured.out == ""
        assert find_json_log(captured.err, "stream_event")["level"] == "info"
    finally:
        configure_logging("INFO")


def test_request_log_line_carries_the_user_id_not_the_email(capsys) -> None:  # type: ignore[no-untyped-def]
    """A signed-in (dev) request logs the user's UUID on its request_completed line."""

    def whoami(user_id: object = Depends(auth.current_user_id)) -> dict:
        """Return nothing; the dependency does the logging."""
        return {}

    configure_logging("INFO")
    app.add_api_route("/test-whoami", whoami)
    app.dependency_overrides[get_db] = lambda: None
    try:
        TestClient(app).get("/test-whoami")
    finally:
        app.router.routes.pop()
        app.dependency_overrides.pop(get_db, None)
    record = find_json_log(capsys.readouterr().out, "request_completed")
    assert record["user_id"] == str(get_settings().dev_user_id)
    assert "@" not in json.dumps(record)


def test_only_a_signed_traceparent_continues_the_callers_trace(capsys, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Our services sign `traceparent`; an unsigned or wrongly signed one starts a new trace."""
    monkeypatch.setattr(main.settings, "langfuse_secret_key", SecretStr("sk-test"))
    caller = trace.SpanContext(int("a" * 32, 16), int("b" * 16, 16), True, trace.TraceFlags(1))
    token = otel_context.attach(trace.set_span_in_context(trace.NonRecordingSpan(caller)))
    try:
        signed = {"traceparent": f"00-{'a' * 32}-{'b' * 16}-01"}
        tracing.sign_trace_headers(signed, "sk-test")
    finally:
        otel_context.detach(token)
    forged = {**signed, tracing.TRACE_SIGNATURE_HEADER: "0" * 64}
    configure_logging("INFO")
    for headers, joins in ((signed, True), (forged, False)):
        client.get("/health", headers=headers)
        record = find_json_log(capsys.readouterr().out, "request_completed")
        assert (record.get("trace_id") == "a" * 32) is joins


def test_libraries_that_print_user_text_log_warnings_only() -> None:
    """NeMo events and httpx URLs stay out of the logs even at DEBUG."""
    configure_logging("DEBUG")
    try:
        for name in ("nemoguardrails.actions", "httpx"):
            assert not logging.getLogger(name).isEnabledFor(logging.INFO)
            assert logging.getLogger(name).isEnabledFor(logging.WARNING)
    finally:
        configure_logging("INFO")
