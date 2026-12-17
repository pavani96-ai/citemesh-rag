"""Tests for the streamed lookup: the RAG's answer call, /ask/stream, the client, the graph."""

import json
from uuid import UUID, uuid4

import httpx
import pytest
from agent_fixtures import COLLECTION_ID
from test_agent_research import ScriptedLlm, models
from test_agent_streaming import StreamingModel, sink_into

from agents.exceptions import RagError
from agents.retrieval.factory import build_rag_client
from agents.supervisor.research import build_supervisor_graph, stream_research
from agents.supervisor.schemas import ResearchAnswer, ResearchDelta, ResearchStatus
from agents.workers.wiring import build_local_mesh
from app.config.settings import Settings
from app.guardrails.refusals import ANSWER_REFUSAL
from app.rag.prompts import prompts
from app.rag.services import hybrid_pipeline
from app.utils import answer_stream, chat_stream

pytestmark = pytest.mark.anyio
COLLECTION = UUID(COLLECTION_ID)
DOCUMENT = "00000000-0000-4000-8000-000000000009"


def answer_json(text: str, cited: bool = True) -> dict:
    """An /ask response body with one cited passage, or none."""
    passage = {
        "chunk_id": str(uuid4()), "document_id": DOCUMENT, "filename": "a.pdf", "page": 1,
        "text": "P.", "score": 1.0,
    }
    source = {"source_id": 1, "rerank_score": 1.0, "passage": passage}
    return {"answer": text, "sources": [source] if cited else [], "route": "hybrid"}


def sse(*events: tuple[str, dict]) -> httpx.Response:
    """A server-sent event response."""
    body = "".join(chat_stream.sse_frame(name, data) for name, data in events)
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


async def structured(llm: object, settings: Settings, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run the RAG's answer call with `llm` and return the reply text."""
    monkeypatch.setattr(hybrid_pipeline, "_answer_llm", lambda s: llm)
    reply = await hybrid_pipeline._call_structured_llm(settings, "i", "q", [])
    return reply.message.content


async def test_the_rag_answer_call_streams_only_when_someone_listens(
    agent_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a sink the words go out as they are written; without one it is one plain call."""
    model = StreamingModel(['{"answer": "Hel', 'lo [1].", "source_ids": [1]}'])
    parts: list[str | None] = []
    with answer_stream.streaming_to(sink_into(parts)):
        streamed = await structured(model, agent_settings, monkeypatch)
    await structured(model, agent_settings, monkeypatch)

    assert parts == ["Hel", "lo [1]."] and json.loads(streamed)["source_ids"] == [1]
    assert model.plain_calls == 1


async def test_a_stalled_rag_stream_is_discarded_and_asked_again(
    agent_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 504 part way through clears the draft and falls back to the plain call."""
    model = StreamingModel(['{"answer": "Hal', "f"], fail_after=1)
    parts: list[str | None] = []
    with answer_stream.streaming_to(sink_into(parts)):
        await structured(model, agent_settings, monkeypatch)

    assert parts == ["Hal", None] and model.plain_calls == 1


async def test_the_ask_stream_sends_the_words_then_the_answer_or_the_error() -> None:
    """Deltas while the question runs, then done; a failure is one error event with its status."""
    from fastapi import HTTPException

    from app.schema.models import Answer

    async def writes() -> Answer:
        """Write two words and finish."""
        await answer_stream.delta_sink()("Hi ")
        await answer_stream.delta_sink()("there")
        return Answer(answer="Hi there", sources=[])

    async def fails() -> Answer:
        """Fail as the route does."""
        raise HTTPException(status_code=503, detail="Busy.")

    frames = [frame async for frame in chat_stream.answer_events(writes)]
    assert [f.split("\n")[0] for f in frames] == ["event: delta", "event: delta", "event: done"]
    assert json.loads(frames[-1].split("data: ")[1])["answer"] == "Hi there"
    failed = [frame async for frame in chat_stream.answer_events(fails)]
    assert failed == [chat_stream.sse_frame("error", {"detail": "Busy.", "status": 503})]


async def test_the_client_passes_the_words_on_and_returns_the_answer(
    agent_settings: Settings,
) -> None:
    """When someone listens, ask goes to /ask/stream."""
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        """Stream one delta and the answer."""
        seen.append(request.url.path)
        return sse(("delta", {"text": "Hi"}), ("done", answer_json("Hi [1].")))

    rag = build_rag_client(agent_settings, transport=httpx.MockTransport(handle))
    parts: list[str | None] = []
    with answer_stream.streaming_to(sink_into(parts)):
        answer = await rag.ask(COLLECTION, "q", "r1")

    assert parts == ["Hi"] and answer.answer == "Hi [1]."
    assert seen == [f"/collections/{COLLECTION_ID}/ask/stream"]


async def test_a_stream_that_reports_an_error_raises_it(agent_settings: Settings) -> None:
    """The RAG's own message and status survive the stream."""
    transport = httpx.MockTransport(
        lambda request: sse(("error", {"detail": "Busy.", "status": 503}))
    )
    rag = build_rag_client(agent_settings, transport=transport)
    with answer_stream.streaming_to(sink_into([])), pytest.raises(RagError, match="Busy") as error:
        await rag.ask(COLLECTION, "q", "r1")
    assert error.value.status_code == 503


async def lookup_events(settings: Settings, response: httpx.Response) -> list:
    """Run a lookup over a RAG that streams `response`, and return the run's events."""

    def handle(request: httpx.Request) -> httpx.Response:
        """Answer /ask/stream with the response; searches find nothing."""
        if request.url.path.endswith("/ask/stream"):
            return response
        return httpx.Response(200, json=[])

    rag = build_rag_client(settings, transport=httpx.MockTransport(handle))
    mesh = build_local_mesh(rag, settings, models(ScriptedLlm(), ScriptedLlm()), None)
    graph = build_supervisor_graph(mesh, settings, False)
    return [e async for e in stream_research(graph, "What is CRAG?", COLLECTION, settings)]


async def test_a_lookup_streams_the_rags_words(
    agent_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lookup path shows words too; one that found nothing takes them back."""
    from agents.llm import grading

    async def lookup(question: str, settings: Settings):
        """Classify every question as a lookup."""
        return "lookup", 0.0

    monkeypatch.setattr(grading, "classify_question", lookup)
    monkeypatch.setattr("agents.workers.services.grader.classify_question", lookup)
    update = {"agent_lookup_route": True, "agent_max_rewrites": 0}
    settings = agent_settings.model_copy(update=update)

    found = await lookup_events(
        settings, sse(("delta", {"text": "Hi"}), ("done", answer_json("Hi [1].")))
    )
    empty = await lookup_events(
        settings, sse(("delta", {"text": "Hm"}), ("done", answer_json("No.", cited=False)))
    )

    assert [e.text for e in found if isinstance(e, ResearchDelta)] == ["Hi"]
    assert any(isinstance(e, ResearchAnswer) for e in found)
    assert [e.text for e in empty if isinstance(e, ResearchDelta)][:2] == ["Hm", None]


async def test_the_ask_stream_route_runs_ask_and_streams_it(
    agent_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The route itself: it checks access, runs /ask on its own connection, and streams it."""
    from contextlib import asynccontextmanager

    from app.api import routes
    from app.schema.models import Answer, AskIn

    async def allow(*args: object) -> None:
        """Let the caller read the collection."""

    @asynccontextmanager
    async def connection(url: str):
        """Give the stream its own connection."""
        yield "own"

    async def ask(collection_id, body, db, *args: object) -> Answer:
        """Write one word, as the answer model would."""
        await answer_stream.delta_sink()("Hi")
        return Answer(answer=f"Hi from {db}", sources=[])

    monkeypatch.setattr(routes.auth, "authorize_collection", allow)
    monkeypatch.setattr(routes, "connect_async_db", connection)
    monkeypatch.setattr(routes, "ask_collection", ask)
    response = await routes.ask_stream(
        COLLECTION, AskIn(query="q"), "request-db", None, agent_settings, uuid4()
    )
    frames = [frame async for frame in response.body_iterator]

    assert frames[0] == chat_stream.sse_frame("delta", {"text": "Hi"})
    assert "Hi from own" in frames[-1] and frames[-1].startswith("event: done")


async def test_a_refused_lookup_stands_and_is_not_searched_again(
    agent_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal cites nothing, but it is not "found nothing": Query Mesh writes no answer."""

    async def lookup(question: str, settings: Settings):
        """Classify every question as a lookup."""
        return "lookup", 0.0

    monkeypatch.setattr("agents.workers.services.grader.classify_question", lookup)
    settings = agent_settings.model_copy(update={"agent_lookup_route": True})
    refused = answer_json(ANSWER_REFUSAL, cited=False)

    events = await lookup_events(settings, sse(("done", refused)))

    done = events[-1]
    assert done.answer.text == ANSWER_REFUSAL and done.answer.limited_by == "blocked"
    assert not [e for e in events if isinstance(e, ResearchStatus) and e.step == "retrieve"]


async def test_the_ask_stream_route_answers_an_early_failure_with_its_status(
    agent_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure before any word is a plain HTTP status, so the caller's 503 retry sees it."""
    from contextlib import asynccontextmanager

    from fastapi import HTTPException

    from app.api import routes
    from app.schema.models import AskIn

    async def allow(*args: object) -> None:
        """Let the caller read the collection."""

    @asynccontextmanager
    async def connection(url: str):
        """Give the stream its own connection."""
        yield "own"

    async def busy(*args: object) -> None:
        """Fail as /ask does when the router stays busy."""
        raise HTTPException(status_code=503, detail="Busy.")

    monkeypatch.setattr(routes.auth, "authorize_collection", allow)
    monkeypatch.setattr(routes, "connect_async_db", connection)
    monkeypatch.setattr(routes, "ask_collection", busy)
    with pytest.raises(HTTPException) as raised:
        await routes.ask_stream(
            COLLECTION, AskIn(query="q"), "request-db", None, agent_settings, uuid4()
        )
    assert (raised.value.status_code, raised.value.detail) == (503, "Busy.")


async def test_a_cut_off_rag_answer_is_a_clear_error_not_a_crash(
    agent_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """/ask, /ask/stream, and both chat streams name the cut-off; other errors are not hidden."""
    from app.api import answer_pipeline, main

    cut = RuntimeError("Response was terminated early: MAX_TOKENS")

    async def fails() -> None:
        """Fail as the answer call does."""
        raise cut

    for handled in (RuntimeError, ValueError):
        assert main.app.exception_handlers[handled] is main.report_cut_off
    response = await main.report_cut_off(None, cut)
    assert response.status_code == 502
    assert prompts.ANSWER_CUT_OFF in response.body.decode()
    with pytest.raises(RuntimeError, match="boom"):
        await main.report_cut_off(None, RuntimeError("boom"))
    [frame] = [frame async for frame in chat_stream.answer_events(fails)]
    assert '"status": 502' in frame

    async def deltas(*args: object):
        """A chat answer stream that stops early."""
        raise cut
        yield ""

    monkeypatch.setattr(answer_pipeline, "_stream_deltas", deltas)
    document = [f async for f in answer_pipeline.turn_events(
        llm=None, settings=agent_settings, conversation_id=uuid4(), question="q", contents="",
        sources=[], instruction="",
    )]
    routed = [f async for f in answer_pipeline._routed_turn_events(
        agent_settings, uuid4(), "q", chat_stream.raise_in_stream(cut), "sql",
        answer_pipeline.StageClock(),
    )]
    for frames in (document, routed):
        assert frames[-1].startswith("event: error") and prompts.ANSWER_CUT_OFF in frames[-1]
