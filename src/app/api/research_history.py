"""Saving finished QueryMesh turns in the caller's research conversation.

The gateway sends each turn here (it reaches the RAG over HTTP only), and the web app reads
them back through the conversation routes that Chat uses.
"""

from uuid import UUID

import psycopg
from fastapi import BackgroundTasks, HTTPException

from app.config.settings import Settings
from app.db import conversations
from app.db.database import AsyncDb
from app.rag.services import conversation_titles
from app.schema import models
from app.utils.pii import mask_pii


async def save_turn(
    db: AsyncDb, settings: Settings, collection_id: UUID, conversation_id: UUID,
    workspace_id: str, user_id: UUID, body: models.ResearchTurnIn, tasks: BackgroundTasks,
) -> models.ResearchTurnOut:
    """Save the turn, creating the conversation on its first one; it is named after the reply.

    Personal data in the question is masked here too: the route can be called without the
    gateway. 404 when the ID belongs to another user, collection, or a chat.
    """
    question = mask_pii(body.question)[0] if settings.mask_pii else body.question
    await conversations.create_research_conversation(
        db, conversation_id=conversation_id, workspace_id=workspace_id,
        collection_id=collection_id, user_id=user_id, title=question[:80],
    )
    title = await _require_own(db, conversation_id, collection_id, user_id)
    try:
        await conversations.save_research_turn(
            db, conversation_id=conversation_id, turn_id=body.turn_id, question=question,
            answer=body.answer, record=body.run.model_dump(mode="json"),
        )
    except psycopg.errors.UniqueViolation as exc:  # another turn took this place just now
        raise HTTPException(status_code=409, detail="The conversation changed.") from exc
    tasks.add_task(
        conversation_titles.name_new_conversation, settings, conversation_id, question, body.answer
    )
    return models.ResearchTurnOut(title=title)


async def _require_own(
    db: AsyncDb, conversation_id: UUID, collection_id: UUID, user_id: UUID
) -> str:
    """Return the research conversation's title; 404 when it is not the caller's."""
    title = await conversations.conversation_title(
        db, conversation_id, collection_id, user_id, "research"
    )
    if title is None:
        raise HTTPException(status_code=404, detail="Unknown conversation.")
    return title
