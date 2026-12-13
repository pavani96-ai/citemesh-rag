"""Gemini explicit prompt caching for questions about one whole document (2026-12-13).

A whole-document question sends every chunk to the model (93k tokens for a novel). The
instructions and the document are stored once with Gemini for PROMPT_CACHE_TTL_SECONDS; later
questions about the same document send only the question and pay the cached-input price for the
rest. Gemini also bills the stored tokens by the hour, so the life is short and small documents
are not cached. The cache's name is kept in Redis under the document's text and model. Any
failure returns None and the caller answers without the cache.
"""

from collections.abc import AsyncIterator

from google.genai import types
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from redis.exceptions import RedisError

from app.config.gemini import build_genai_client
from app.config.settings import Settings
from app.observability.logs import get_logger
from app.observability.metrics import llm_stage, record_call
from app.rag.providers.llm import build_llm
from app.utils.fingerprint import fingerprint_parts
from app.utils.redis_client import shared_redis

logger = get_logger(__name__)

# The stored name is forgotten this long before Gemini drops the content.
EXPIRY_MARGIN_S = 60
CREATE_STAGE = "prompt_cache_create"


def usable(settings: Settings, prefix: str) -> bool:
    """True when caching is on and the text is large enough to be worth storing."""
    return (
        settings.prompt_cache_ttl_seconds > 0 and len(prefix) >= settings.prompt_cache_min_chars
    )


async def cached_stream(
    settings: Settings, model: str, prefix: str, question: str
) -> AsyncIterator[str] | None:
    """Stream the answer to `question` over the cached `prefix`; None to answer without it.

    The first piece is read before returning, so a cache Gemini no longer has fails here and
    not halfway through an answer.
    """
    if not usable(settings, prefix):
        return None
    key = settings.prompt_cache_prefix + fingerprint_parts([model, prefix], separator="\0")
    try:
        name = await _cache_name(settings, key, model, prefix)
        llm = build_llm(
            settings, model=model, thinking_level=settings.summary_thinking_level,
            timeout_ms=settings.summary_answer_timeout_ms, fallback=False,
        )
        with llm_stage("summary"):
            replies = await llm.astream_chat(
                [ChatMessage(role=MessageRole.USER, content=question)],
                generation_config={"cached_content": name},
            )
        first = await anext(replies)
    except Exception as error:  # the cache is a saving: without it the question is still answered
        logger.warning("prompt_cache_failed", error_type=type(error).__name__)
        await _forget(settings, key)
        return None
    return _deltas(first, replies)


async def _cache_name(settings: Settings, key: str, model: str, prefix: str) -> str:
    """Return the stored content's name, creating it when none is remembered."""
    store = shared_redis(settings.redis_url, settings.answer_cache_timeout_s)
    try:
        if name := await store.get(key):
            logger.info("prompt_cache", result="hit")
            return name
    except (RedisError, OSError, TimeoutError) as error:
        logger.warning("prompt_cache_unavailable", error_type=type(error).__name__)
    client = build_genai_client(settings, settings.summary_answer_timeout_ms)
    created = await client.aio.caches.create(
        model=model,
        config=types.CreateCachedContentConfig(
            contents=[types.Content(role="user", parts=[types.Part(text=prefix)])],
            ttl=f"{settings.prompt_cache_ttl_seconds}s",
        ),
    )
    usage = created.usage_metadata
    record_call(CREATE_STAGE, model, usage.total_token_count if usage else None, 0)
    logger.info("prompt_cache", result="created")
    life = max(1, settings.prompt_cache_ttl_seconds - EXPIRY_MARGIN_S)
    try:
        await store.set(key, created.name, ex=life)
    except (RedisError, OSError, TimeoutError) as error:
        logger.warning("prompt_cache_unavailable", error_type=type(error).__name__)
    return created.name


async def _forget(settings: Settings, key: str) -> None:
    """Drop a name that did not work, so the next question stores the document again."""
    try:
        await shared_redis(settings.redis_url, settings.answer_cache_timeout_s).delete(key)
    except (RedisError, OSError, TimeoutError) as error:
        logger.warning("prompt_cache_unavailable", error_type=type(error).__name__)


async def _deltas(first: object, rest: AsyncIterator) -> AsyncIterator[str]:
    """Yield the text of the reply already read, then of the rest."""
    if first.delta:
        yield first.delta
    async for reply in rest:
        if reply.delta:
            yield reply.delta
