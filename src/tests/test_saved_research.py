"""Saved QueryMesh conversations: the save route, titles, and the gateway's side of both.

The database, the model, and the RAG are fakes. No test calls a real service.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from async_fakes import aresult
from fastapi import BackgroundTasks, HTTPException

from agents.exceptions import RagError
from agents.interfaces.saved_turns import FinishedTurn, SavedTurns, turns_of
from agents.retrieval.models import ConversationDetail, MessageOut
from app.api import research_history, routes
from app.rag.services import conversation_titles
from app.schema import models

pytestmark = pytest.mark.anyio
SETTINGS = SimpleNamespace(
    mask_pii=True, database_url="postgresql://unused", conversation_title_max_chars=20,
    agent_history_answer_chars=5, agent_max_cost_usd=1.0,
)


def turn_in() -> models.ResearchTurnIn:
    """Build one research turn with personal data in its question."""
    return models.ResearchTurnIn(
        turn_id=uuid4(), question="What did a@b.com write?", answer="An answer.",
        run=models.ResearchRecord(trace_id="t"),
    )


def fake_store(monkeypatch: pytest.MonkeyPatch, title: str | None) -> dict[str, AsyncMock]:
    """Replace the queries the save route uses; `title` None means not the caller's."""
    fakes = {
        "create_research_conversation": AsyncMock(), "save_research_turn": AsyncMock(),
        "conversation_title": AsyncMock(return_value=title),
    }
    for name, fake in fakes.items():
        monkeypatch.setattr(research_history.conversations, name, fake)
    monkeypatch.setattr(conversation_titles, "name_new_conversation", AsyncMock())
    return fakes


async def save(
    body: models.ResearchTurnIn, tasks: BackgroundTasks | None = None
) -> models.ResearchTurnOut:
    """Save the turn with fresh IDs."""
    return await research_history.save_turn(
        None, SETTINGS, uuid4(), uuid4(), "workspace", uuid4(), body, tasks or BackgroundTasks()
    )


async def test_a_turn_is_saved_masked_in_the_callers_conversation(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The question is stored with personal data masked, and the title comes back."""
    fakes = fake_store(monkeypatch, "Email authors")
    tasks = BackgroundTasks()
    assert (await save(turn_in(), tasks)).title == "Email authors"
    assert len(tasks.tasks) == 1  # naming waits until the reply has gone
    conversation_titles.name_new_conversation.assert_not_awaited()
    saved = fakes["save_research_turn"].await_args.kwargs
    assert "a@b.com" not in saved["question"] and saved["record"]["trace_id"] == "t"


async def test_someone_elses_conversation_is_404_and_nothing_is_saved(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """An ID that is another user's (or a chat's) gets 404 before any message is written."""
    fakes = fake_store(monkeypatch, None)
    with pytest.raises(HTTPException) as caught:
        await save(turn_in())
    assert caught.value.status_code == 404
    fakes["save_research_turn"].assert_not_awaited()


async def test_a_chat_is_named_after_its_stream_and_only_when_saved(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The title call needs the saved answer of a `done` frame; a failed turn asks nothing."""
    named = AsyncMock()
    monkeypatch.setattr(conversation_titles, "name_new_conversation", named)
    await routes._after_turn(SETTINGS, uuid4(), "q", {}, "hybrid", None)
    named.assert_not_awaited()
    saved = {"answer": "a", "citations": []}
    await routes._after_turn(SETTINGS, uuid4(), "q", saved, "hybrid", None)
    assert named.await_args.args[2:] == ("q", "a")


def test_a_title_loses_quotes_and_is_cut_at_a_word() -> None:
    """The model's reply becomes one short line."""
    assert conversation_titles.clean_title(' "Corrective RAG."\n', 60) == "Corrective RAG"
    assert conversation_titles.clean_title("Corrective retrieval augmented", 20) == (
        "Corrective retrieval"
    )


async def test_only_the_first_turn_is_titled_and_a_model_failure_is_ignored(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Later turns ask no model; a failed title call keeps the old title."""
    asked = AsyncMock(side_effect=RuntimeError("no reply"))
    stored = AsyncMock()

    @asynccontextmanager
    async def connect(url: str):  # type: ignore[no-untyped-def]
        """Stand in for a database connection."""
        yield None

    monkeypatch.setattr(conversation_titles, "connect_async_db", connect)
    monkeypatch.setattr(conversation_titles, "_ask_title", asked)
    monkeypatch.setattr(conversation_titles.conversations, "set_title", stored)
    for count in (4, 2):
        monkeypatch.setattr(
            conversation_titles.conversations, "message_count", aresult(lambda db, cid: count)
        )
        await conversation_titles.name_new_conversation(SETTINGS, uuid4(), "q", "a")
    assert asked.await_count == 1
    stored.assert_not_awaited()


def test_saved_messages_become_memory_turns() -> None:
    """Each answer is paired with its question and cut; a lone question is left out."""
    said = [("user", "q1"), ("assistant", "a long answer"), ("user", "q2")]
    conversation = ConversationDetail(
        id=uuid4(), messages=[MessageOut(role=role, content=text) for role, text in said]
    )
    assert [(t.question, t.answer) for t in turns_of(conversation, 5)] == [("q1", "a lon")]


async def test_saving_and_loading_never_fail_the_question() -> None:
    """A RAG failure means "not saved"; an unknown conversation loads as None."""
    mesh = SimpleNamespace(call=AsyncMock(side_effect=RagError("down", 503)))
    saved = SavedTurns(mesh, SETTINGS)
    done = {
        "answer": "A.", "citations": [], "suggested_papers": [], "limited_by": None,
        "trace_id": "t",
    }
    assert await saved.save(uuid4(), uuid4(), FinishedTurn("q", done, [], 5)) is False
    assert await saved.load(uuid4(), uuid4()) == []
    mesh.call.side_effect = RagError("unknown", 404)
    assert await saved.load(uuid4(), uuid4()) is None
