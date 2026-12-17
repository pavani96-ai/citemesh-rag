"""Start-up warm-up: the first question after a restart should not pay for cold clients."""

import asyncio
from typing import Any

import httpx
import pytest
from test_agent_research import ScriptedLlm
from test_agent_workers import HostRouter, idle_discovery, search_rag, worker_services

from agents.interfaces import gateway
from agents.workers.directory import WORKER_NAMES, worker_url
from agents.workers.transport.mcp_client import RemoteMesh
from app.api import main
from app.config.settings import Settings
from app.exception_handling.exceptions import EmbeddingError
from app.rag.retrieval import retrieval

pytestmark = pytest.mark.anyio


class Store:
    """A chunk store that records which searches ran and over which scope."""

    def __init__(self) -> None:
        """Start with no calls."""
        self.calls: list[tuple[str, str]] = []

    async def vector_search(self, vector: list[float], collection_id: str, *args: Any) -> list:
        """Record a vector search."""
        self.calls.append(("vector", collection_id))
        return []

    async def keyword_search(self, query: str, collection_id: str, *args: Any) -> list:
        """Record a keyword search."""
        self.calls.append(("keyword", collection_id))
        return []

    async def neighbors(self, document_id: str, positions: list[int]) -> list:
        """Record a neighbouring-passage read."""
        self.calls.append(("neighbors", document_id))
        return []


def fake_search_clients(monkeypatch: pytest.MonkeyPatch, embeds: bool) -> tuple[Store, list]:
    """Replace the embedder, store, and ranker; `embeds` False makes the embedder fail."""
    store, ranked = Store(), []

    class Embedder:
        """A query embedder that answers one small vector."""

        def __init__(self, *args: Any) -> None:
            """Take and ignore the settings."""

        async def aembed(self, texts: list[str]) -> list[list[float]]:
            """Return one vector, or fail."""
            if not embeds:
                raise EmbeddingError("down")
            return [[0.0, 1.0]]

    async def rank(nodes: list, *args: Any) -> list:
        """Record a ranking call."""
        ranked.append(len(nodes))
        return nodes

    monkeypatch.setattr(retrieval, "VertexEmbedder", Embedder)
    monkeypatch.setattr(retrieval, "get_async_chunk_store", lambda settings: store)
    monkeypatch.setattr(retrieval, "_run_rerank", rank)
    return store, ranked


async def test_search_warm_up_runs_each_search_once_and_never_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both searches and one ranking run over no collection; a dead embedder stops neither start
    nor the ranking."""
    store, ranked = fake_search_clients(monkeypatch, embeds=True)
    await retrieval.warm_search(Settings())
    assert sorted(store.calls) == [(name, "warm-up") for name in ("keyword", "neighbors", "vector")]
    assert ranked == [1]
    store, ranked = fake_search_clients(monkeypatch, embeds=False)
    await retrieval.warm_search(Settings())
    assert store.calls == [] and ranked == [1]


async def test_the_gateway_opens_a_session_with_every_worker(agent_settings: Settings) -> None:
    """Each worker is reached without running a skill; a worker that is down raises nothing."""
    reached: set[str] = set()

    class Recording(HostRouter):
        """Notes each host a request goes to."""

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            """Note the host, then route as usual."""
            reached.add(f"{request.url.host}:{request.url.port}")
            return await super().handle_async_request(request)

    seen: list[httpx.Request] = []
    async with worker_services(
        agent_settings, search_rag(seen), ScriptedLlm(), ScriptedLlm(), idle_discovery(),
        skip=("discovery",),
    ) as router:
        recording = Recording()
        recording.apps = router.apps

        async def no_wait(seconds: float) -> None:
            """Skip the backoff between tries."""

        await RemoteMesh(agent_settings, transport=recording, sleep=no_wait).warm()
    assert reached == {worker_url(agent_settings, name).split("//")[1] for name in WORKER_NAMES}
    assert seen == []


async def test_both_services_warm_up_when_they_start(
    monkeypatch: pytest.MonkeyPatch, agent_settings: Settings,
) -> None:
    """The API warms its search and the gateway its workers, in the background."""
    warmed: list[str] = []

    async def search(settings: Settings) -> None:
        """Note the API's warm-up."""
        warmed.append("search")

    async def workers(mesh: RemoteMesh) -> None:
        """Note the gateway's warm-up."""
        warmed.append("workers")

    async def saver(*args: Any) -> None:
        """Keep checkpoints nowhere."""

    monkeypatch.setattr(retrieval, "warm_search", search)
    monkeypatch.setattr(RemoteMesh, "warm", workers)
    monkeypatch.setattr(gateway, "open_saver", saver)
    monkeypatch.setattr(main.metrics, "setup_metrics", lambda name: None)
    monkeypatch.setattr(main.metrics, "register_api_gauges", lambda settings: None)
    monkeypatch.setattr(main.llm, "warm_models", lambda settings: None)
    remote = agent_settings.model_copy(update={"agent_workers": "remote"})
    async with main.lifespan(main.app):
        await asyncio.sleep(0)
    app = gateway.create_app(remote)
    async with app.router.lifespan_context(app):
        await asyncio.sleep(0)
    assert warmed == ["search", "workers"]
