"""Tests for the document routes' exact-match answer cache, with a fake Redis and database."""

from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import UUID

import pytest
from redis.exceptions import RedisError

from app.api import answer_cache
from app.config.settings import Settings
from app.rag.prompts import prompts
from app.rag.providers import prompt_cache
from app.rag.services import hybrid_pipeline
from app.schema import models

pytestmark = pytest.mark.anyio

COLLECTION = UUID("00000000-0000-4000-8000-000000000001")


class _Redis:
    """A dict standing in for Redis; `broken` makes every call fail."""

    def __init__(self, broken: bool = False) -> None:
        self.data: dict[str, str] = {}
        self.broken = broken

    async def get(self, key: str) -> str | None:
        """Return the stored text."""
        if self.broken:
            raise RedisError("down")
        return self.data.get(key)

    async def set(self, key: str, value: str, ex: int) -> None:
        """Store the text."""
        if self.broken:
            raise RedisError("down")
        self.data[key] = value


class _Db:
    """A database with one ready document and no answer preferences."""

    def __init__(self) -> None:
        self.updated_at = datetime(2026, 1, 1, tzinfo=UTC)

    async def query(self, sql: str, params: tuple) -> list[dict]:
        """Return the ready document's version."""
        return [{"id": "doc", "updated_at": self.updated_at}]

    async def query_one(self, sql: str, params: tuple) -> None:
        """No preferences row."""
        return None


async def test_a_repeat_is_served_until_a_document_changes(monkeypatch) -> None:
    """The same words hit; a changed document, another route, or Redis down misses."""
    settings = Settings(ANSWER_CACHE_TTL_SECONDS=60)
    redis, db = _Redis(), _Db()
    monkeypatch.setattr(answer_cache, "cache_client", lambda _settings: redis)

    key = await answer_cache.cache_key(db, settings, COLLECTION, "chat", "What  is RAG?")
    assert key == await answer_cache.cache_key(db, settings, COLLECTION, "chat", "what is rag?")
    assert key != await answer_cache.cache_key(db, settings, COLLECTION, "ask", "what is rag?")
    await answer_cache.store(settings, key, "A retriever and a generator.", [], "summary")
    assert (await answer_cache.cached(settings, key)).answer == "A retriever and a generator."

    db.updated_at = datetime(2026, 1, 2, tzinfo=UTC)
    changed = await answer_cache.cache_key(db, settings, COLLECTION, "chat", "what is rag?")
    assert changed != key and await answer_cache.cached(settings, changed) is None

    redis.broken = True
    assert await answer_cache.cached(settings, key) is None
    await answer_cache.store(settings, key, "text", [], "sql")


def test_refusals_and_uncited_document_answers_are_not_stored() -> None:
    """Only a real sql or summary answer, or a cited document answer, is kept."""
    assert answer_cache.cacheable("42", 0, "sql")
    assert answer_cache.cacheable("It says so.", 1, "hybrid")
    assert not answer_cache.cacheable("It says so.", 0, "hybrid")
    assert not answer_cache.cacheable(prompts.INSUFFICIENT_EVIDENCE, 0, "sql")
    assert not answer_cache.cacheable("Both parts.", 1, "multistep")
    assert not answer_cache.cacheable("No.", 1, "blocked")
    assert not answer_cache.cacheable("No text was found in a.pdf to summarize.", 0, "summary")


async def test_the_cache_is_off_at_zero() -> None:
    """TTL 0 gives no key, and no key reads and stores nothing."""
    settings = Settings(ANSWER_CACHE_TTL_SECONDS=0)
    assert await answer_cache.cache_key(None, settings, COLLECTION, "ask", "q") is None
    assert await answer_cache.cached(settings, None) is None


async def test_an_every_file_question_reads_each_files_opening(monkeypatch) -> None:
    """Each ready document gives its first passages within its share, never none."""
    settings = Settings(ANSWER_CONTEXT_MAX_CHARS=1000)
    documents = [SimpleNamespace(document_id=str(UUID(int=n))) for n in (1, 2)]

    async def ready(_db: object, _collection: object) -> list:
        """Two ready documents."""
        return documents

    class Store:
        """Chunks of 400 characters, returned out of order."""

        async def neighbors(self, document_id: str, positions: list[int]) -> list[dict]:
            """Return the document's opening chunk maps."""
            return [
                {
                    "id": str(UUID(int=10 * UUID(document_id).int + position)), "text": "x" * 400,
                    "chunk_id": str(UUID(int=10 * UUID(document_id).int + position)),
                    "source_document_id": document_id, "filename": "f", "page": 1,
                    "chunk_index": position,
                }
                for position in reversed(positions)
            ]

    monkeypatch.setattr(hybrid_pipeline, "ready_documents", ready)
    monkeypatch.setattr(hybrid_pipeline, "get_async_chunk_store", lambda _settings: Store())
    sources = await hybrid_pipeline.overview_sources(None, COLLECTION, settings)
    assert [(s.source_id, s.passage.chunk_index) for s in sources] == [(1, 0), (2, 0)]
    assert {s.passage.document_id for s in sources} == {UUID(int=1), UUID(int=2)}


async def test_a_small_document_or_ttl_zero_uses_no_prompt_cache() -> None:
    """Short text and a switched-off cache answer the usual way."""
    on = Settings(PROMPT_CACHE_TTL_SECONDS=600)
    assert prompt_cache.usable(on, "x" * on.prompt_cache_min_chars)
    assert await prompt_cache.cached_stream(on, "model", "short", "q") is None
    off = Settings(PROMPT_CACHE_TTL_SECONDS=0)
    assert await prompt_cache.cached_stream(off, "model", "x" * 100_000, "q") is None


async def test_a_cached_table_answer_keeps_its_sql(monkeypatch) -> None:
    """The Ask page asks for the SQL, so a stored answer gives it back."""
    settings, redis = Settings(ANSWER_CACHE_TTL_SECONDS=60), _Redis()
    monkeypatch.setattr(answer_cache, "cache_client", lambda _settings: redis)
    query = models.ExecutedQuery(sql="SELECT 1", columns=["n"], rows=[[1]])

    await answer_cache.store(settings, "key", "1", [], "sql", [query])

    assert (await answer_cache.cached(settings, "key")).executed_sql == [query]
