"""Short, content-based titles for new chat and research conversations (owner, 2026-12-12).

The small model names a conversation from its first question and answer. A title is a nicety:
when it cannot be made, the conversation keeps the start of its first question.
"""

from uuid import UUID

import psycopg
from fastapi import HTTPException

from app.config.settings import Settings
from app.db import conversations
from app.db.database import connect_async_db
from app.observability.logs import get_logger
from app.observability.metrics import llm_stage
from app.rag.prompts import prompts
from app.rag.providers.llm import GENERATION_ERRORS, build_llm, make_messages

logger = get_logger(__name__)

# A conversation with this many messages has had exactly its first turn.
FIRST_TURN_MESSAGES = 2


def clean_title(reply: str, max_chars: int) -> str:
    """Return the model's title on one line, without quotes or a full stop, cut at a word."""
    title = " ".join(reply.split()).strip().strip('"\'*#').rstrip(".").strip()
    if len(title) <= max_chars:
        return title
    cut = title[:max_chars + 1]
    return cut[:cut.rfind(" ")] if " " in cut else cut[:max_chars]


async def _ask_title(settings: Settings, question: str, answer: str) -> str:
    """Ask the small model for a title of this exchange."""
    llm = build_llm(settings, settings.gemini_summary_model, settings.rewrite_thinking_level)
    payload = f"Question: {question}\n\nAnswer: {answer[:settings.conversation_title_input_chars]}"
    with llm_stage("conversation_title"):
        response = await llm.achat(make_messages(prompts.CONVERSATION_TITLE_PROMPT, payload))
    return str(response.message.content or "")


async def name_new_conversation(
    settings: Settings, conversation_id: UUID, question: str, answer: str
) -> None:
    """Title the conversation when this was its first turn. A failure is logged and ignored."""
    try:
        async with connect_async_db(settings.database_url) as db:
            if await conversations.message_count(db, conversation_id) != FIRST_TURN_MESSAGES:
                return
        reply = await _ask_title(settings, question, answer)
        title = clean_title(reply, settings.conversation_title_max_chars)
        if not title:
            return
        async with connect_async_db(settings.database_url) as db:
            await conversations.set_title(db, conversation_id, title)
    except (psycopg.Error, HTTPException, RuntimeError, ValueError, *GENERATION_ERRORS) as caught:
        logger.warning(
            "conversation_title_failed", conversation_id=str(conversation_id),
            error_type=type(caught).__name__,
        )
