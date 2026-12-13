"""Rewrite a follow-up into a question that stands on its own, before routing.

The router, document search, table SQL, and the planner see only the question text. A follow-up
such as "What is their average hourly rate?" means nothing without the earlier turns, so it is
rewritten first ("What is the average hourly rate of staff at store S03?"). A first question goes
as it is, with no model call (2026-12-07, owner's decision): it can already be searched. So is
a follow-up the decision model says stands on its own (2026-12-13, as in QueryMesh): a rewrite
added 1-2 s and could change a clear question. The
model also gets the collection's catalog, so a vague follow-up can name the measure and grouping
from the listed columns. Any failure keeps the question unchanged: the rewrite can improve a turn
but never fail it.
"""

import asyncio
import json

from app.config.settings import Settings
from app.observability.logs import get_logger
from app.observability.metrics import llm_stage
from app.observability.tracing import timed_stage
from app.rag.prompts import prompts
from app.rag.providers.llm import build_llm, make_messages
from app.schema.models import DatasetSummary, DocumentSummary
from app.utils.standalone import stands_alone

logger = get_logger(__name__)

STANDALONE_STAGE = "standalone"

async def rewrite_question(
    settings: Settings, question: str, history: list[dict[str, str]], summary: str = "",
    catalog: str = "",
) -> str:
    """Return a follow-up rewritten to stand on its own, or the question unchanged.

    Unchanged with no model call for a first question (no earlier messages and no summary of
    them), for a follow-up that already stands alone, and when the call fails or its reply is
    not a usable question.
    """
    if not history and not summary.strip():
        return question
    try:
        with timed_stage("rewrite_question"):
            payload = rewrite_input(settings, question, history, summary, catalog)
            reply = await _rewrite_or_keep(settings, question, payload)
    except Exception as caught:
        logger.warning("question_rewrite_failed", error_type=type(caught).__name__)
        return question
    rewritten = clean_rewrite(settings, reply, question)
    logger.info("question_rewrite", changed=rewritten != question, follow_up=bool(history))
    return rewritten


async def _rewrite_or_keep(settings: Settings, question: str, payload: str) -> str:
    """Return the rewrite, or the question when it stands alone.

    Both calls start together, so a question that does need rewriting waits no longer; the
    rewrite of a standalone question is cancelled.
    """
    rewrite = asyncio.create_task(_ask_model(settings, payload))
    try:
        alone, _ = await stands_alone(
            question, settings, prompts.STANDALONE_INSTRUCTIONS, prompts.STANDALONE_CRITERIA,
            STANDALONE_STAGE,
        )
        return question if alone else await rewrite
    finally:
        rewrite.cancel()  # no effect once it has finished
        await asyncio.gather(rewrite, return_exceptions=True)


def catalog_text(
    settings: Settings, datasets: list[DatasetSummary], documents: list[DocumentSummary]
) -> str:
    """Describe the collection's tables (file, sheet, columns) and documents for the rewrite.

    File names and column names only: no table names, document IDs, or upload times.
    """
    lines = [_table_line(dataset, settings.catalog_column_chars) for dataset in datasets]
    lines += [f"document: {document.filename}" for document in documents]
    return "\n".join(lines)


def _table_line(dataset: DatasetSummary, column_chars: int) -> str:
    """One table as "table: file (sheet): columns", with the columns cut to column_chars."""
    columns = ", ".join(dataset.columns)[:column_chars]
    return f"table: {dataset.filename} ({dataset.sheet_name}): {columns}"


def rewrite_input(
    settings: Settings, question: str, history: list[dict[str, str]], summary: str,
    catalog: str = "",
) -> str:
    """Serialize the catalog, summary, recent messages, and question as JSON for the rewrite."""
    cut = settings.rewrite_message_chars
    recent = [
        {"role": item.get("role", ""), "content": item.get("content", "")[:cut]}
        for item in history[-settings.rewrite_history_messages :]
    ]
    return json.dumps(
        {
            "collection_contents": catalog, "conversation_summary": summary,
            "earlier_messages": recent, "question": question,
        }
    )


def clean_rewrite(settings: Settings, reply: str, question: str) -> str:
    """Return the reply as one line, or the question when the reply is empty or too long."""
    text = " ".join(reply.split()).strip().strip('"').strip()
    growth_limit = settings.rewrite_max_growth * max(len(question), 20)
    too_long = len(text) > settings.rewrite_max_chars or len(text) > growth_limit
    if not text or too_long:
        return question
    return text


async def _ask_model(settings: Settings, payload: str) -> str:
    """Send the rewrite prompt and the chat to the rewrite model and return its text."""
    model = settings.rewrite_model or settings.gemini_summary_model
    llm = build_llm(settings, model, settings.rewrite_thinking_level)
    with llm_stage("rewrite"):
        response = await llm.achat(make_messages(prompts.REWRITE_PROMPT, payload))
    return str(response.message.content or "")
