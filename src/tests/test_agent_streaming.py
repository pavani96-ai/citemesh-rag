"""Tests for the streamed answer: partial JSON, the model, the worker hop, and the events."""

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from uuid import UUID

import pytest
from agent_fixtures import COLLECTION_ID, passage_json
from google.genai import errors
from test_agent_research import ScriptedLlm, grade, models, rag_with, run
from test_agent_workers import idle_discovery, search_rag, worker_services

from agents.exceptions import ModelOutputError
from agents.llm import factory, schemas
from agents.llm.client import FallbackLlm, GeminiJson
from agents.retrieval.factory import build_rag_client
from agents.retrieval.models import Passage
from agents.supervisor.research import build_research_graph, build_supervisor_graph, stream_research
from agents.supervisor.schemas import ResearchAnswer, ResearchDelta, ResearchDone
from agents.workers import contracts
from agents.workers.services.synthesizer import SynthesizerWorker
from agents.workers.transport.mcp_client import RemoteMesh
from app.config.settings import Settings
from app.guardrails.refusals import ANSWER_REFUSAL
from app.utils.answer_stream import JsonStringField

pytestmark = pytest.mark.anyio
COLLECTION = UUID(COLLECTION_ID)
ANSWER = 'Line one [1].\nA "quoted" word, a \\ slash, é and 😀.'


def sink_into(parts: list[str | None]):
    """Return a delta sink that records what it is given."""

    async def sink(text: str | None) -> None:
        """Record one delta (None: discard what was shown)."""
        parts.append(text)

    return sink


def test_a_string_field_is_read_from_json_that_arrives_in_pieces() -> None:
    """Whatever way the reply is cut, the pieces decode to exactly the field's value."""
    reply = json.dumps({"answerable": True, "text": ANSWER, "after": "no"})
    for size in (1, 2, 3, 7, len(reply)):
        field = JsonStringField("text")
        pieces = [field.feed(reply[i:i + size]) for i in range(0, len(reply), size)]
        assert "".join(pieces) == ANSWER, size


class StreamingModel:
    """A LlamaIndex-like model: streams `chunks`, failing after `fail_after` of them."""

    def __init__(self, chunks: list[str], fail_after: int | None = None) -> None:
        """Keep the chunks and when to fail."""
        self.chunks = chunks
        self.fail_after = fail_after
        self.plain_calls = 0

    async def astream_chat(self, messages, **kwargs) -> AsyncIterator[SimpleNamespace]:
        """Return the stream of chunks."""

        async def stream() -> AsyncIterator[SimpleNamespace]:
            """Yield the chunks, or a Vertex deadline part way through."""
            for number, chunk in enumerate(self.chunks):
                if number == self.fail_after:
                    raise errors.ServerError(504, {"error": {"message": "deadline"}})
                yield SimpleNamespace(delta=chunk, raw=None)

        return stream()

    async def achat(self, messages, **kwargs) -> SimpleNamespace:
        """Return the whole reply at once."""
        self.plain_calls += 1
        content = '{"answerable": true, "text": "Whole [1]."}'
        return SimpleNamespace(message=SimpleNamespace(content=content), raw=None)


async def test_the_model_streams_the_answer_and_returns_the_validated_reply(
    agent_settings: Settings,
) -> None:
    """The answer text goes to the sink as it arrives; the reply is validated as before."""
    model = StreamingModel(['{"answerable": true, ', '"text": "Hel', 'lo [1]."}'])
    parts: list[str | None] = []
    llm = GeminiJson(model, "gemini-3.5-flash", agent_settings)

    reply = await llm.stream_reply("p", schemas.DraftAnswer, "agent_answer", sink_into(parts))

    assert parts == ["Hel", "lo [1]."] and reply.value.text == "Hello [1]."
    assert model.plain_calls == 0


async def test_a_stream_that_stalls_is_discarded_and_asked_again_whole(
    agent_settings: Settings,
) -> None:
    """A 504 part way through clears what was shown; the reply then comes from one plain call."""
    model = StreamingModel(['{"answerable": true, "text": "Hal', "f"], fail_after=1)
    parts: list[str | None] = []
    llm = GeminiJson(model, "gemini-3.5-flash", agent_settings)

    reply = await llm.stream_reply("p", schemas.DraftAnswer, "agent_answer", sink_into(parts))

    assert parts == ["Hal", None] and reply.value.text == "Whole [1]."
    assert model.plain_calls == 1


async def test_the_fallback_model_streams_too(agent_settings: Settings) -> None:
    """With MODEL_FALLBACK the writer still streams through the wrapper."""
    model = StreamingModel(['{"answerable": true, "text": "Hi [1]."}'])
    llm = FallbackLlm(GeminiJson(model, "m", agent_settings), ScriptedLlm())
    parts: list[str | None] = []

    await llm.stream_reply("p", schemas.DraftAnswer, "agent_answer", sink_into(parts))

    assert parts == ["Hi [1]."]


async def test_words_cross_the_worker_and_the_answer_comes_before_the_run_ends(
    agent_settings: Settings,
) -> None:
    """Through the real MCP framing: deltas, then the answer, then done."""
    settings = agent_settings.model_copy(update={"agent_workers": "remote"})
    grader = ScriptedLlm(grade(1, total=1))
    writer = ScriptedLlm(schemas.DraftAnswer(answerable=True, text="One two [1]."))
    services = worker_services(settings, search_rag([]), grader, writer, idle_discovery())
    async with services as router:
        graph = build_supervisor_graph(RemoteMesh(settings, transport=router), settings, False)
        events = [e async for e in stream_research(graph, "What is CRAG?", COLLECTION, settings)]

    deltas = [e.text for e in events if isinstance(e, ResearchDelta)]
    assert "".join(deltas) == "One two [1]." and len(deltas) > 1
    kinds = [type(e) for e in events]
    assert kinds.index(ResearchDelta) < kinds.index(ResearchAnswer) < kinds.index(ResearchDone)
    assert events[-1].answer == next(e for e in events if isinstance(e, ResearchAnswer)).answer


async def test_the_answer_is_sent_before_the_remember_step(agent_settings: Settings) -> None:
    """The local graph streams too, and the answer is not held back for the memory step."""
    rag = build_rag_client(agent_settings, transport=rag_with([[1]], []))
    writer = ScriptedLlm(schemas.DraftAnswer(answerable=True, text="One [1]."))
    scripted = models(ScriptedLlm(grade(1, total=1)), writer)
    graph = build_research_graph(rag, agent_settings, scripted)

    events = [e async for e in stream_research(graph, "q", COLLECTION, agent_settings)]

    answers = [e for e in events if isinstance(e, ResearchAnswer)]
    assert len(answers) == 1 and answers[0].answer.text == "One [1]."
    assert isinstance(events[-1], ResearchDone)


def test_the_passage_check_has_a_shorter_time_limit_than_a_written_answer(
    agent_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A check that normally takes 3 s is not left waiting 30 s on a stalled call."""
    limits: list[int | None] = []
    monkeypatch.setattr(
        factory, "build_gemini",
        lambda settings, model, config, timeout_ms=None: limits.append(timeout_ms),
    )

    factory.build_models(agent_settings)

    judge = agent_settings.agent_grade_timeout_ms
    assert 10_000 <= judge < agent_settings.generation_timeout_ms
    assert limits == [None, None, judge]


class CutOffStream(StreamingModel):
    """A stream that LlamaIndex ends because Gemini stopped early."""

    async def astream_chat(self, messages, **kwargs) -> AsyncIterator[SimpleNamespace]:
        """Send one piece, then fail as the library does."""

        async def stream() -> AsyncIterator[SimpleNamespace]:
            """Yield a piece and raise."""
            yield SimpleNamespace(delta='{"answerable": true, "text": "Hal', raw=None)
            raise RuntimeError("Response was terminated early: MAX_TOKENS")

        return stream()


async def test_a_streamed_reply_that_is_cut_off_is_unusable_not_a_crash(
    agent_settings: Settings,
) -> None:
    """The writer's stream fails like the plain call, so the passages can be quoted."""
    llm = GeminiJson(CutOffStream([]), "m", agent_settings)
    with pytest.raises(ModelOutputError):
        await llm.stream_reply("p", schemas.DraftAnswer, "agent_answer", sink_into([]))


async def test_the_writers_guard_refuses_a_leaking_answer(agent_settings: Settings) -> None:
    """Query Mesh's own answers pass the same leak check and answer rail as the RAG's."""
    draft = schemas.DraftAnswer(answerable=True, text="Run as rag_c_0123456789abcdef [1].")
    _, answer = await run(
        agent_settings, rag_with([[1]], []), ScriptedLlm(grade(1, total=1)), ScriptedLlm(draft)
    )
    assert answer.text == ANSWER_REFUSAL and not answer.citations
    assert answer.limited_by == "blocked"


async def test_a_rejected_answer_still_counts_its_cost(agent_settings: Settings) -> None:
    """The model was paid for a draft that cites nothing, so the cost cap sees it."""
    writer = ScriptedLlm(schemas.DraftAnswer(answerable=True, text="No marker."), cost=0.02)
    worker = SynthesizerWorker(writer, agent_settings)
    task = contracts.WriteTask(
        budget=contracts.Budget(tool_calls_left=5, cost_left_usd=1.0), question="q?",
        passages=[Passage.model_validate(passage_json(1))],
    )
    report = await worker.write(task)
    assert report.outcome == "citation_rejected" and report.cost_usd == pytest.approx(0.02)
