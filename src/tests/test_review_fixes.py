"""Fixes from the 2026-12-13 code review: abandoned documents, multistep scope, and prices."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.db import jobs
from app.observability.metrics import model_prices
from app.rag.routing import search_scope

pytestmark = pytest.mark.anyio


async def test_only_processing_documents_no_worker_holds_are_failed() -> None:
    """One statement fails the document and its running job, and only when the lock is free."""
    db = SimpleNamespace(execute=AsyncMock())
    collection_id = uuid4()
    await jobs.fail_abandoned(db, collection_id)
    sql, values = db.execute.await_args.args
    assert "status = 'processing'" in sql and "pg_try_advisory_xact_lock" in sql
    assert "status = 'running'" in sql
    assert values == (jobs.ABANDONED, collection_id, jobs.ABANDONED)


def test_a_multistep_question_is_not_narrowed_to_one_document(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Its steps may need other documents; other routes keep the named one."""
    monkeypatch.setattr(search_scope, "named_document", lambda *args: "doc-1")
    for route, expected in (("hybrid", "doc-1"), ("multistep", None)):
        decision = SimpleNamespace(route=route, multihop=False, overview=False)
        assert search_scope.search_options(decision, [], "q")["document_id"] == expected


def test_models_have_prices_unless_overridden() -> None:
    """List prices apply when nothing is configured; configuration wins."""
    settings = SimpleNamespace(
        llm_prices_per_mtok={}, gemini_model="gemini-3.5-flash",
        gemini_input_price_per_mtok=0.0, gemini_output_price_per_mtok=0.0,
    )
    assert model_prices(settings, "gemini-3.5-flash") == (1.50, 9.00)
    assert model_prices(settings, "jev-1.14.0") == (0.042, 0.0)
    assert model_prices(settings, "unknown") == (0.0, 0.0)
    settings.llm_prices_per_mtok = {"gemini-3.5-flash": (1.0, 2.0)}
    assert model_prices(settings, "gemini-3.5-flash") == (1.0, 2.0)
