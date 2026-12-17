"""Exact-match answer cache for the document routes, /ask and the first turn of a chat.

The same question over the same documents gets the stored answer, with no search and no model
call. The key holds the normalized question, the collection, a version made of its ready
documents (ID and last change), the answer model, and the collection's answer preferences, so
any upload, re-index, delete, or preference change misses. Only a question with no earlier turns
is looked up or stored: a follow-up means what the chat made of it. Only a `hybrid` answer with
sources, a `sql`, or a `summary` answer is stored; refusals, "not enough evidence" and multistep
answers (a failed step is written into the text) are not. Redis down, slow, or holding something
unreadable is a miss: the question is answered uncached, never failed. Callers check access to
the collection before the lookup.
"""

import json
from uuid import UUID

from opentelemetry import trace
from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config.settings import Settings
from app.db import conversations
from app.db.database import AsyncDb
from app.guardrails.refusals import ANSWER_REFUSAL
from app.observability.logs import get_logger
from app.rag.prompts import prompts
from app.rag.services import summary_pipeline
from app.schema import models
from app.utils.fingerprint import fingerprint_parts
from app.utils.redis_client import shared_redis

logger = get_logger(__name__)

# Bump when answer prompts or retrieval change in a way stored answers should not outlive.
VERSION = "2026-12-13.2"
CACHED_ROUTES = frozenset({"hybrid", "sql", "summary"})
# Replies that are not answers: they start with one of these and may change with the next upload.
_NOT_ANSWERS = (
    prompts.INSUFFICIENT_EVIDENCE, ANSWER_REFUSAL, summary_pipeline.NAME_A_DOCUMENT,
    summary_pipeline.NO_READY_DOCUMENTS, summary_pipeline.SUMMARY_NO_TEXT.split("{")[0],
)

READY_VERSIONS = (
    "SELECT id, updated_at FROM documents WHERE collection_id = %s AND status = 'ready' "
    "ORDER BY id"
)


def cache_client(settings: Settings) -> Redis:
    """Return the Redis client the cache uses (a fake in tests)."""
    return shared_redis(settings.redis_url, settings.answer_cache_timeout_s)


async def cache_key(
    db: AsyncDb, settings: Settings, collection_id: UUID, surface: str, question: str,
    top_k: int = 0,
) -> str | None:
    """Return the key for this question, or None when the cache is off.

    surface is "ask" or "chat": their answers differ (citations, composition).
    """
    if settings.answer_cache_ttl_seconds == 0:
        return None
    documents = await db.query(READY_VERSIONS, (collection_id,))
    preferences = await conversations.collection_prompt_settings(db, collection_id)
    digest = fingerprint_parts([
        VERSION, surface, " ".join(question.split()).lower(), str(collection_id), str(top_k),
        settings.gemini_model, json.dumps(preferences, sort_keys=True, default=str),
        *(f"{row['id']}@{row['updated_at'].isoformat()}" for row in documents),
    ])
    return f"{settings.answer_cache_prefix}{digest}"


async def cached(settings: Settings, key: str | None) -> models.CachedAnswer | None:
    """Return the stored answer, or None on a miss, a Redis failure, or unreadable content."""
    if key is None:
        return None
    try:
        raw = await cache_client(settings).get(key)
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("answer_cache_unavailable", operation="get", error=type(exc).__name__)
        return None
    trace.get_current_span().set_attribute("cache.hit", raw is not None)
    if raw is None:
        logger.info("answer_cache", result="miss")
        return None
    try:
        hit = models.CachedAnswer.model_validate_json(raw)
    except ValidationError:
        logger.warning("answer_cache_unreadable")
        return None
    logger.info("answer_cache", result="hit", route=hit.route)
    return hit


def cacheable(answer: str, sources: int, route: str) -> bool:
    """True for a real answer of a cached route; document search must have cited something."""
    if route not in CACHED_ROUTES or not answer.strip() or answer.startswith(_NOT_ANSWERS):
        return False
    return sources > 0 or route != "hybrid"


async def store(
    settings: Settings, key: str | None, answer: str, sources: list, route: str,
    executed_sql: list[models.ExecutedQuery] | None = None,
) -> None:
    """Store the answer for ANSWER_CACHE_TTL_SECONDS when it may be cached."""
    if key is None or not cacheable(answer, len(sources), route):
        return
    value = models.CachedAnswer(
        answer=answer, sources=sources, route=route, executed_sql=executed_sql or []
    )
    try:
        await cache_client(settings).set(
            key, value.model_dump_json(), ex=settings.answer_cache_ttl_seconds
        )
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("answer_cache_unavailable", operation="set", error=type(exc).__name__)
        return
    logger.info("answer_cache", result="stored", route=route)
