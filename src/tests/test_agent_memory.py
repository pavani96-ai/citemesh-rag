"""Tests for conversation memory: condense a follow-up, keep the last turns, fold older ones."""

import asyncio
import json
from uuid import UUID, uuid4

import httpx
import pytest
from agent_fixtures import COLLECTION_ID
from async_fakes import fake_decision_client
from langgraph.checkpoint.memory import InMemorySaver
from test_agent_gateway import ask, parse_events
from test_agent_research import ScriptedLlm, grade, models, rag_with
from typesafe_sdk import TypeSafeError

from agents.cache import answer_cache
from agents.exceptions import ModelOutputError, RagError
from agents.interfaces.gateway import create_app
from agents.llm import history, schemas
from agents.retrieval.factory import build_rag_client
from agents.supervisor import research
from agents.supervisor.schemas import ResearchAnswer, ResearchDone
from agents.supervisor.state import Turn
from app.config import typesafe
from app.config.settings import Settings

COLLECTION = UUID(COLLECTION_ID)
pytestmark = pytest.mark.anyio


def written(text: str) -> schemas.DraftAnswer:
    """Return a writer reply that answers with the text."""
    return schemas.DraftAnswer(answerable=True, text=text)


async def converse(
    settings: Settings, grader: ScriptedLlm, writer: ScriptedLlm, questions: list[str],
    conversation: UUID, collection: UUID = COLLECTION,
) -> tuple[research.MeshGraph, list[httpx.Request], list[ResearchDone]]:
    """Ask the questions in order on one conversation over a graph with an in-memory saver."""
    seen: list[httpx.Request] = []
    rag = build_rag_client(settings, transport=rag_with([[1, 2, 3]], seen))
    graph = research.build_research_graph(
        rag, settings, models(grader, writer), checkpointer=InMemorySaver()
    )
    done = []
    for question in questions:
        async for event in research.stream_research(
            graph, question, collection, settings, conversation
        ):
            if isinstance(event, ResearchDone):
                done.append(event)
    return graph, seen, done


async def test_memory_calls_are_skipped_or_bounded(agent_settings: Settings) -> None:
    """No history means no model call; a long summary is cut and a long question is refused."""
    quiet = ScriptedLlm()
    question, cost = await history.condense_question(quiet, "What is CRAG?", "", [], agent_settings)
    assert (question, cost, quiet.prompts) == ("What is CRAG?", 0.0, [])

    turns = [Turn(question="a?", answer="b")]
    long_summary = ScriptedLlm(schemas.HistorySummary(summary="word " * 500))
    folded, _ = await history.summarize_turns(long_summary, "", turns, agent_settings)
    assert len(folded.split()) == agent_settings.agent_summary_max_words
    long_question = ScriptedLlm(schemas.StandaloneQuestion(question="x" * 5000))
    with pytest.raises(ModelOutputError):
        await history.condense_question(long_question, "and it?", "", turns, agent_settings)


async def test_a_follow_up_is_searched_as_a_standalone_question(agent_settings: Settings) -> None:
    """Turn 2 is condensed with turn 1 in the prompt, and its search uses the condensed text."""
    settings = agent_settings.model_copy(update={"agent_history_turns": 3})
    grader = ScriptedLlm(
        grade(1, 2, 3), schemas.StandaloneQuestion(question="What data does CRAG use?"),
        grade(1, 2, 3),
    )
    writer = ScriptedLlm(written("CRAG corrects retrieval [1]."), written("It uses PopQA [1]."))
    _, seen, done = await converse(
        settings, grader, writer, ["What is CRAG?", "What data does it use?"], uuid4()
    )

    assert "What is CRAG?" in grader.prompts[1] and "CRAG corrects retrieval" in grader.prompts[1]
    searched = [json.loads(request.content)["query"] for request in seen]
    assert searched == ["What is CRAG?", "What data does CRAG use?"]
    assert done[1].steps == done[0].steps + 1  # the condense step; no step count carried over


async def test_old_turns_fold_into_a_summary_and_the_last_ones_stay(
    agent_settings: Settings,
) -> None:
    """With two turns kept, the third question folds the first into the summary."""
    settings = agent_settings.model_copy(update={"agent_history_turns": 2})
    grader = ScriptedLlm(
        grade(1, 2, 3),
        schemas.StandaloneQuestion(question="Q2 standalone?"), grade(1, 2, 3),
        schemas.HistorySummary(summary="The user asked about CRAG."),
        schemas.StandaloneQuestion(question="Q3 standalone?"), grade(1, 2, 3),
    )
    writer = ScriptedLlm(written("A1 [1]."), written("A2 [1]."), written("A3 [1]."))
    conversation = uuid4()
    graph, _, _ = await converse(
        settings, grader, writer, ["Q1?", "Q2?", "Q3?"], conversation
    )

    saved = (await graph.aget_state({"configurable": {"thread_id": str(conversation)}})).values
    assert [turn.question for turn in saved["history"]] == ["Q2?", "Q3?"]
    assert saved["summary"] == "The user asked about CRAG."
    assert "Q1?" in grader.prompts[-3] and "Q2?" not in grader.prompts[-3]


async def test_a_failed_summary_keeps_every_turn_for_the_next_try(
    agent_settings: Settings,
) -> None:
    """If the summary call fails the answer stands and no turn is dropped."""
    settings = agent_settings.model_copy(update={"agent_history_turns": 1})
    grader = ScriptedLlm(
        grade(1, 2, 3), schemas.HistorySummary(summary=" "),
        schemas.StandaloneQuestion(question="Q2 standalone?"), grade(1, 2, 3),
    )
    writer = ScriptedLlm(written("A1 [1]."), written("A2 [1]."))
    conversation = uuid4()
    graph, _, done = await converse(settings, grader, writer, ["Q1?", "Q2?"], conversation)

    saved = (await graph.aget_state({"configurable": {"thread_id": str(conversation)}})).values
    assert done[1].answer.text == "A2 [1]."
    assert [turn.question for turn in saved["history"]] == ["Q1?", "Q2?"]
    assert not saved.get("summary")


async def test_another_collections_conversation_is_not_continued(
    agent_settings: Settings,
) -> None:
    """A conversation ID used with a different collection starts over: no condense call."""
    other = UUID("00000000-0000-4000-8000-0000000000aa")
    grader = ScriptedLlm(grade(1, 2, 3), grade(1, 2, 3))
    writer = ScriptedLlm(written("A1 [1]."), written("A2 [1]."))
    seen: list[httpx.Request] = []
    rag = build_rag_client(agent_settings, transport=rag_with([[1, 2, 3]], seen))
    graph = research.build_research_graph(
        rag, agent_settings, models(grader, writer), checkpointer=InMemorySaver()
    )
    conversation = uuid4()
    for collection in (COLLECTION, other):
        async for _ in research.stream_research(
            graph, "Q?", collection, agent_settings, conversation
        ):
            pass
    assert len(grader.prompts) == 2 and "Summary of the earlier" not in grader.prompts[1]


class UntouchedCache(answer_cache.AnswerCache):
    """A cache that fails the test if a conversation with history reaches it."""

    def __init__(self) -> None:
        """Skip the Redis store: nothing may call it."""

    async def key(self, question: str, collection_id: UUID) -> str:
        """Fail: a follow-up must not be looked up."""
        raise AssertionError("the cache was used for a follow-up")


async def test_a_follow_up_never_touches_the_answer_cache(agent_settings: Settings) -> None:
    """With history in the conversation the cache is skipped, so a follow-up is not mistaken."""
    grader = ScriptedLlm(
        grade(1, 2, 3), schemas.StandaloneQuestion(question="Standalone?"), grade(1, 2, 3)
    )
    writer = ScriptedLlm(written("A1 [1]."), written("A2 [1]."))
    conversation = uuid4()
    graph, _, _ = await converse(agent_settings, grader, writer, ["Q1?"], conversation)
    events = [
        event async for event in answer_cache.stream_cached(
            UntouchedCache(), graph, "And it?", COLLECTION, agent_settings, conversation
        )
    ]
    assert isinstance(events[-1], ResearchDone) and events[-1].answer.text == "A2 [1]."


async def test_the_done_event_carries_the_conversation_id(agent_settings: Settings) -> None:
    """The gateway starts a conversation when none is given and returns the ID to send back."""
    writer = ScriptedLlm(written("Found [1]."), written("Found [1]."))
    grader = ScriptedLlm(grade(1, 2, 3), grade(1, 2, 3))
    _, events = await ask(agent_settings, rag_with([[1, 2, 3]], []), grader, writer)
    started = events[-1][1]["conversation_id"]
    assert UUID(started)

    writer = ScriptedLlm(written("Found [1]."))
    grader = ScriptedLlm(grade(1, 2, 3))
    _, events = await ask(
        agent_settings, rag_with([[1, 2, 3]], []), grader, writer, conversation_id=started
    )
    assert events[-1][1]["conversation_id"] == started


async def test_a_failed_question_is_remembered_so_try_again_can_repeat_it(
    agent_settings: Settings,
) -> None:
    """A question that errors is raised as before, and is in the conversation as a failed turn;
    "try again" is condensed with it in the prompt and searches the original question."""
    settings = agent_settings.model_copy(update={"agent_history_turns": 3})
    calls = {"count": 0}

    def search(request: httpx.Request) -> httpx.Response:
        """Fail every attempt of the first question, then answer."""
        calls["count"] += 1
        if calls["count"] <= settings.rag_max_attempts:
            return httpx.Response(503, json={"detail": "busy"})
        return rag_with([[1, 2, 3]], []).handle_request(request)

    rag = build_rag_client(settings, transport=httpx.MockTransport(search))
    grader = ScriptedLlm(schemas.StandaloneQuestion(question="What is CRAG?"), grade(1, 2, 3))
    writer = ScriptedLlm(written("CRAG corrects retrieval [1]."))
    graph = research.build_research_graph(
        rag, settings, models(grader, writer), checkpointer=InMemorySaver()
    )
    conversation = uuid4()
    with pytest.raises(RagError):
        async for _ in research.stream_research(
            graph, "What is CRAG?", COLLECTION, settings, conversation
        ):
            pass
    saved = (await graph.aget_state({"configurable": {"thread_id": str(conversation)}})).values
    assert [turn.question for turn in saved["history"]] == ["What is CRAG?"]
    assert "failed" in saved["history"][0].answer

    async for _ in research.stream_research(
        graph, "try again", COLLECTION, settings, conversation
    ):
        pass
    assert "What is CRAG?" in grader.prompts[0] and "failed" in grader.prompts[0]


async def test_a_conversation_belongs_to_its_user_and_a_stranger_gets_a_new_one(
    agent_settings: Settings,
) -> None:
    """The second user sending the first user's conversation ID is given a new conversation and
    sees none of the first user's history; the first user keeps theirs."""
    settings = agent_settings.model_copy(update={"agent_history_turns": 3})
    rag = build_rag_client(settings, transport=rag_with([[1, 2, 3]], []))
    grader = ScriptedLlm(
        grade(1, 2, 3), schemas.StandaloneQuestion(question="Q2 alone?"), grade(1, 2, 3),
        grade(1, 2, 3),
    )
    writer = ScriptedLlm(written("A1 [1]."), written("A2 [1]."), written("A3 [1]."))
    graph = research.build_research_graph(
        rag, settings, models(grader, writer), checkpointer=InMemorySaver()
    )
    caller = {"user": uuid4()}

    async def who_am_i() -> UUID:
        """Return the user the test is acting as."""
        return caller["user"]

    first, second = caller["user"], uuid4()
    app = create_app(settings, graph, resolver=who_am_i)
    ids = []
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
    ) as client:
        for user, query, conversation in [
            (first, "Q1?", None), (first, "Q2?", "same"), (second, "Q3?", "same"),
        ]:
            caller["user"] = user
            body = {"query": query, "collection_id": COLLECTION_ID}
            if conversation:
                body["conversation_id"] = ids[0]
            response = await client.post("/query/stream", json=body)
            ids.append(parse_events(response.text)[-1][1]["conversation_id"])

    assert ids[0] == ids[1] and ids[2] != ids[0]
    mine = (await graph.aget_state({"configurable": {"thread_id": ids[0]}})).values
    theirs = (await graph.aget_state({"configurable": {"thread_id": ids[2]}})).values
    assert mine["owner"] == str(first) and [t.question for t in mine["history"]] == ["Q1?", "Q2?"]
    assert theirs["owner"] == str(second) and [t.question for t in theirs["history"]] == ["Q3?"]


async def test_a_question_refused_for_an_expired_token_is_not_recorded_as_failed(
    agent_settings: Settings,
) -> None:
    """A 401 from the RAG mid-run is raised for the web to sign in again; the conversation gets no
    failed turn, because the question itself did not fail."""
    settings = agent_settings.model_copy(update={"agent_history_turns": 3})
    rag = build_rag_client(
        settings, transport=httpx.MockTransport(lambda r: httpx.Response(401, json={}))
    )
    graph = research.build_research_graph(
        rag, settings, models(ScriptedLlm(), ScriptedLlm()), checkpointer=InMemorySaver()
    )
    conversation = uuid4()
    with pytest.raises(RagError) as raised:
        async for _ in research.stream_research(
            graph, "What is CRAG?", COLLECTION, settings, conversation
        ):
            pass
    assert raised.value.status_code == 401
    saved = (await graph.aget_state({"configurable": {"thread_id": str(conversation)}})).values
    assert not saved.get("history")


class SlowSummary(ScriptedLlm):
    """A grader and writer in one that replies by schema and holds the summary until released."""

    def __init__(self) -> None:
        """Start with no call made and the summary held."""
        super().__init__()
        self.calls: list[str] = []
        self.release = asyncio.Event()
        self.cancelled = False

    async def reply(self, prompt, schema, stage):
        """Record the stage, then answer for the asked schema."""
        self.calls.append(stage)
        if schema is schemas.HistorySummary:
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            return schemas.Reply(schemas.HistorySummary(summary="Earlier: CRAG."), 0.01)
        await asyncio.sleep(0.01)  # a real call yields, which lets the summary start
        if schema is schemas.StandaloneQuestion:
            return schemas.Reply(schemas.StandaloneQuestion(question="Alone?"), 0.01)
        if schema is schemas.DraftAnswer:
            return schemas.Reply(written("An answer [1]."), 0.01)
        return schemas.Reply(grade(1, 2, 3), 0.01)


async def test_the_summary_is_made_beside_the_answer_and_never_holds_it(
    agent_settings: Settings,
) -> None:
    """The summary starts before the answer is written, and the answer arrives while the summary
    is still running; a question that fails cancels the summary."""
    settings = agent_settings.model_copy(update={"agent_history_turns": 1})
    model, conversation, failing = SlowSummary(), uuid4(), {"on": False}

    def search(request: httpx.Request) -> httpx.Response:
        """Answer a search, or refuse it while the test wants the question to fail."""
        if failing["on"]:
            return httpx.Response(503, json={"detail": "busy"})
        return rag_with([[1, 2, 3]], []).handle_request(request)

    rag = build_rag_client(settings, transport=httpx.MockTransport(search))
    graph = research.build_research_graph(
        rag, settings, models(model, model), checkpointer=InMemorySaver()
    )

    async def run(question: str) -> None:
        """Ask one question, releasing the summary only once the answer has arrived."""
        async for event in research.stream_research(
            graph, question, COLLECTION, settings, conversation
        ):
            if isinstance(event, ResearchAnswer):
                model.release.set()

    await asyncio.wait_for(run("Q1?"), 5)
    model.calls.clear()
    model.release.clear()
    await asyncio.wait_for(run("Q2?"), 5)
    assert model.calls.index(history.SUMMARIZE_STAGE) < model.calls.index("agent_answer")
    saved = (await graph.aget_state({"configurable": {"thread_id": str(conversation)}})).values
    assert saved["summary"] == "Earlier: CRAG."

    model.release.clear()
    failing["on"] = True
    with pytest.raises(RagError):
        await asyncio.wait_for(run("Q3?"), 5)
    await asyncio.sleep(0)
    assert model.cancelled


class Checker:
    """A TypeSafe client that gives every follow-up check the same verdict, or fails."""

    def __init__(self, choice: str, confidence: float = 0.99, broken: bool = False) -> None:
        """Keep the verdict."""
        self.choice, self.confidence, self.broken = choice, confidence, broken

    async def system_one(self, **call: object) -> object:
        """Return the verdict in the typed shape asked for, or raise as a busy service does."""
        if self.broken:
            raise TypeSafeError("busy")
        await asyncio.sleep(0)
        return call["response_model"](
            model="jev-latest", usage={"input_tokens": 100, "output_tokens": 0},
            alone={"choice": self.choice, "confidence": self.confidence,
                   "probabilities": {self.choice: self.confidence}},
        )


async def test_a_clear_follow_up_is_not_rewritten_and_any_doubt_rewrites_it(
    agent_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a confident "standalone" keeps the question as typed, without waiting for the rewrite
    call; "follow_up", a low confidence, a failed check, or no key all rewrite it."""
    turns = [Turn(question="What is CRAG?", answer="A corrector.")]

    async def ask_with(checker: Checker | None) -> str:
        """Condense one question with the given check, over a slow rewrite model."""
        monkeypatch.setattr(typesafe, "open_rail_client", fake_decision_client(checker))
        model = SlowSummary()
        question, _ = await asyncio.wait_for(history.condense_question(
            model, "What is Self-RAG?", "", turns, agent_settings), 5)
        return question

    assert await ask_with(Checker("standalone")) == "What is Self-RAG?"
    for doubt in (Checker("follow_up"), Checker("standalone", confidence=0.3),
                  Checker("standalone", broken=True), None):
        assert await ask_with(doubt) == "Alone?"


async def test_an_answer_stopped_by_a_cap_is_remembered(agent_settings: Settings) -> None:
    """A follow-up after a capped answer still knows what was asked and what was said."""
    update = {"agent_history_turns": 3, "agent_max_steps": 1}
    settings = agent_settings.model_copy(update=update)
    conversation = uuid4()

    graph, _, done = await converse(
        settings, ScriptedLlm(), ScriptedLlm(), ["What is CRAG?"], conversation
    )

    assert done[-1].answer.limited_by == "steps"
    saved = (await graph.aget_state({"configurable": {"thread_id": str(conversation)}})).values
    assert [turn.question for turn in saved["history"]] == ["What is CRAG?"]
    assert saved["history"][0].answer == done[-1].answer.text[:settings.agent_history_answer_chars]


def test_a_long_summary_is_cut_at_a_sentence() -> None:
    """A summary over the word limit keeps its whole sentences, not nothing."""
    assert history.cut_words("One two. Three four five.", 4) == "One two."
    assert history.cut_words("one  two\nthree", 5) == "one two three"
    assert history.cut_words("one two three", 2) == "one two"
    assert history.cut_words("A b. C d. E f", 4) == "A b. C d."
