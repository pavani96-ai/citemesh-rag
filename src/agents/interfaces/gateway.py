"""The QueryMesh gateway: the web app's Research mode calls `POST /query/stream`.

Design: docs/design-research-ui.md. The answer is streamed as server-sent events in the framing
of RAG chat: `status` (a finished step and the next one), `delta` (the next words of the answer
being written; a null text discards them), `answer` (the checked answer, as soon as it exists),
then `done` (the same answer, once the turn is saved; `saved` is false when it could not
be), or `error`.
Passage and answer text goes out as data; the browser renders it as text.

`POST /papers/add` queues the arXiv papers the user picked from an answer's suggestions: a
question itself adds nothing. The caller must be allowed to edit a research collection.

Sign-in: in cloud mode, or with GATEWAY_REQUIRE_SIGN_IN, a request without a bearer token is
refused with 401 before any model call. A token is passed through to the RAG for that request
(`UserTokenFirst`), so the RAG verifies it and authorizes the collection for that user; a RAG
401 or 403 ends the run with an `error` event that carries the status.
"""

import asyncio
import json
import time
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any
from uuid import UUID, uuid4

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from opentelemetry import trace

from agents.cache.answer_cache import AnswerCache, DocumentLister, build_answer_cache, stream_cached
from agents.exceptions import ArxivError, ModelOutputError, RagError, WorkerError
from agents.interfaces.saved_turns import FinishedTurn, SavedTurns
from agents.interfaces.schemas import AddPapersRequest, QueryRequest
from agents.llm import prompts
from agents.retrieval.auth import bearer_token, user_token_scope
from agents.retrieval.models import DocumentOut
from agents.supervisor import checkpoints
from agents.supervisor.graph import MeshGraph
from agents.supervisor.research import (
    build_supervisor_graph,
    has_history,
    resolve_conversation,
    restore_history,
)
from agents.supervisor.schemas import (
    ResearchAnswer,
    ResearchDelta,
    ResearchDone,
    ResearchStatus,
)
from agents.workers import contracts
from agents.workers.runtime import Caller
from agents.workers.transport.mcp_client import RemoteMesh
from agents.workers.wiring import build_mesh
from app.config.settings import Settings, get_settings
from app.observability import tracing
from app.observability.logs import get_logger, start_log_context
from app.observability.metrics import install_usage_logging, record_agent_failure, setup_metrics
from app.utils.pii import mask_pii

logger = get_logger(__name__)
tracer = trace.get_tracer(__name__)

UserResolver = Callable[[], Awaitable[UUID]]
CollectionCheck = Callable[[UUID], Awaitable[bool]]


def sse_frame(event: str, data: dict[str, Any]) -> str:
    """Format one server-sent event with a JSON payload."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def status_payload(status: ResearchStatus) -> dict[str, Any]:
    """Return the `status` event's data: the step, its text, the next step, and the counts."""
    return {
        "step": status.step, "text": status.text, "next": status.next,
        "found": status.found, "kept": status.kept,
    }


def done_payload(done: ResearchDone | ResearchAnswer) -> dict[str, Any]:
    """Return the `done` event's data: the answer text and each citation with its passage text."""
    text_of = {passage.chunk_id: passage.text for passage in done.relevant}
    citations = [
        {
            "marker": item.marker, "chunk_id": str(item.chunk_id),
            "document_id": str(item.document_id), "filename": item.filename, "page": item.page,
            "text": text_of.get(item.chunk_id, ""),
        }
        for item in done.answer.citations
    ]
    return {
        "answer": done.answer.text, "citations": citations,
        "limited_by": done.answer.limited_by, "trace_id": done.trace_id,
        "suggested_papers": [paper.model_dump() for paper in done.answer.suggested_papers],
    }


def sign_in_required(settings: Settings) -> bool:
    """True in cloud mode or when GATEWAY_REQUIRE_SIGN_IN is on: a request needs a token."""
    return settings.is_cloud or settings.gateway_require_sign_in


def request_token(authorization: str | None, settings: Settings) -> str | None:
    """Return the caller's bearer token, or raise 401 when sign-in is required and it is absent.

    The gateway does not verify the token: the RAG does, on the first call (the first graph step
    is a search, so no model call runs before that), and authorizes the collection for the user.
    """
    token = bearer_token(authorization)
    if token is None and sign_in_required(settings):
        raise HTTPException(status_code=401, detail=prompts.SIGN_IN_REQUIRED)
    return token


def error_payload(exc: RagError | ModelOutputError) -> dict[str, Any]:
    """Return the `error` event's data; a RAG 401 or 403 gets a fixed text and its status."""
    status = exc.status_code if isinstance(exc, RagError) else None
    if status in prompts.REFUSED_STATUSES:
        return {"detail": prompts.REFUSED_STATUSES[status], "status": status}
    return {"detail": str(exc)}


async def continue_conversation(
    graph: MeshGraph, body: QueryRequest, settings: Settings, owner: str | None,
    saved: SavedTurns | None,
) -> UUID:
    """Return the conversation this question runs in, its memory restored from the saved turns
    when the run-state checkpoints have expired. An ID that is not the caller's starts anew."""
    conversation_id = await resolve_conversation(graph, body.conversation_id, owner)
    if saved is None or body.conversation_id != conversation_id or graph.checkpointer is None:
        return conversation_id
    if await has_history(graph, conversation_id):
        return conversation_id
    turns = await saved.load(body.collection_id, conversation_id)
    if turns is None:
        return uuid4()
    await restore_history(graph, conversation_id, body.collection_id, turns, settings, owner)
    return conversation_id


async def research_frames(
    graph: MeshGraph, body: QueryRequest, settings: Settings, cache: AnswerCache | None = None,
    resolver: UserResolver | None = None, saved: SavedTurns | None = None,
) -> AsyncIterator[str]:
    """Run the question (or take its cached answer) and yield its `status` frames, then `done`.

    Personal data in the question is masked first (`MASK_PII`). The caller is whoever the
    RAG says the token belongs to (`resolver`; none in the CLI and tests). Their user ID owns the
    conversation and is bound to every log line of the run; a conversation ID that belongs to
    someone else is not used: the question starts a new one.
    The run is one Langfuse trace: the question in, the answer out, an error marking it ERROR.
    The identity check is a step of that trace, and the user joins it once known.
    The `done` frame carries the `conversation_id` to send with the next question.
    A run that ends with an answer logs `question_finished` (a cached answer too).
    """
    started = time.perf_counter()
    query, found = mask_pii(body.query) if settings.mask_pii else (body.query, {})
    if found:
        logger.info("pii_masked", kinds=sorted(found), count=sum(found.values()))
    metadata = {"collection_id": str(body.collection_id)}
    with tracing.job_trace("research", {"question": query}, metadata=metadata) as step:
        owner = str(await resolver()) if resolver is not None else None
        conversation_id = await continue_conversation(graph, body, settings, owner, saved)
        details = {"conversation_id": str(conversation_id)}
        if owner is not None:
            start_log_context(user_id=owner, conversation_id=str(conversation_id))
            details["user_id"] = owner
        with tracing.trace_details(details, user_id=owner):
            events = stream_cached(
                cache, graph, query, body.collection_id, settings, conversation_id, owner
            )
            statuses: list[dict[str, Any]] = []
            async for event in events:
                if isinstance(event, ResearchStatus):
                    statuses.append(status_payload(event))
                    yield sse_frame("status", statuses[-1])
                elif isinstance(event, ResearchDelta):
                    yield sse_frame("delta", {"text": event.text})
                elif isinstance(event, ResearchAnswer):
                    payload = {**done_payload(event), "conversation_id": str(conversation_id)}
                    yield sse_frame("answer", payload)
                else:
                    answer = event.answer
                    step.finish({"answer": answer.text, "limited_by": answer.limited_by})
                    logger.info(
                        "question_finished", outcome=answer.limited_by or "answered",
                        steps=event.steps, cost_usd=event.cost_usd,
                        citations=len(answer.citations),
                        duration_ms=round((time.perf_counter() - started) * 1000, 1),
                    )
                    payload = {**done_payload(event), "conversation_id": str(conversation_id)}
                    if saved is not None:
                        elapsed = round((time.perf_counter() - started) * 1000)
                        turn = FinishedTurn(query, payload, statuses, elapsed)
                        payload["saved"] = await saved.save(
                            body.collection_id, conversation_id, turn
                        )
                    yield sse_frame("done", payload)


async def query_events(
    graph: MeshGraph, body: QueryRequest, settings: Settings, token: str | None = None,
    cache: AnswerCache | None = None, resolver: UserResolver | None = None,
    research_check: CollectionCheck | None = None, saved: SavedTurns | None = None,
) -> AsyncIterator[str]:
    """Run the question as the token's user and yield its events; a failure is one `error` event.

    A collection that is not a research collection gets one `error` event and nothing runs: Query
    Mesh adds arXiv papers to the collection it answers over (`research_check`; none in tests).
    """
    try:
        with user_token_scope(token):
            if research_check is not None and not await research_check(body.collection_id):
                logger.info("collection_not_research")
                yield sse_frame("error", {"detail": prompts.NOT_A_RESEARCH_COLLECTION})
                return
            async for frame in research_frames(graph, body, settings, cache, resolver, saved):
                yield frame
    except (RagError, ModelOutputError) as exc:
        logger.error("research_failed", error=type(exc).__name__)
        record_agent_failure()
        yield sse_frame("error", error_payload(exc))
    except Exception as exc:  # the boundary: never send internals to the browser
        logger.error("research_failed", error=type(exc).__name__)
        record_agent_failure()
        yield sse_frame("error", {"detail": prompts.RUN_FAILED})


async def require_editable(mesh: Caller, collection_id: UUID, settings: Settings) -> None:
    """Raise 403 unless the caller may add papers to this research collection."""
    if settings.agent_max_discoveries == 0:
        raise HTTPException(status_code=403, detail=prompts.ADDING_OFF)
    budget = contracts.Budget(tool_calls_left=1, cost_left_usd=settings.agent_max_cost_usd)
    task = contracts.CollectionTask(budget=budget, collection_id=collection_id)
    report = await mesh.call(contracts.GET_COLLECTION, task)
    if not report.research:
        raise HTTPException(status_code=403, detail=prompts.NOT_A_RESEARCH_COLLECTION)
    if not report.can_edit:
        raise HTTPException(status_code=403, detail=prompts.ADD_NOT_ALLOWED)


async def add_paper(mesh: Caller, collection_id: UUID, arxiv_id: str, settings: Settings) -> str:
    """Queue one picked paper and return its outcome; an arXiv failure is `lookup_failed`."""
    budget = contracts.Budget(tool_calls_left=5, cost_left_usd=settings.agent_max_cost_usd)
    task = contracts.IngestPaperTask(
        budget=budget, collection_id=collection_id, arxiv_id=arxiv_id
    )
    try:
        report = await mesh.call(contracts.INGEST_PAPER, task)
    except (ArxivError, WorkerError) as exc:
        logger.warning("paper_add_failed", error=type(exc).__name__)
        return "lookup_failed"
    return report.outcome


async def add_papers(
    mesh: Caller, body: AddPapersRequest, settings: Settings
) -> list[dict[str, str]]:
    """Queue the picked papers one after another and return each one's outcome, in order.

    One at a time: arXiv allows one request every 3 seconds, and each paper counts against the
    caps before the next is checked.
    """
    await require_editable(mesh, body.collection_id, settings)
    results = []
    for arxiv_id in body.arxiv_ids:
        outcome = await add_paper(mesh, body.collection_id, arxiv_id, settings)
        results.append({"arxiv_id": arxiv_id, "outcome": outcome})
    logger.info("papers_add_finished", **Counter(result["outcome"] for result in results))
    return results


def add_error(exc: RagError) -> HTTPException:
    """Return the RAG's refusal as the route's error: 401, 403, and 404 keep their status."""
    if exc.status_code in prompts.REFUSED_STATUSES:
        detail = prompts.REFUSED_STATUSES[exc.status_code]
        return HTTPException(status_code=exc.status_code, detail=detail)
    if exc.status_code == 404:
        return HTTPException(status_code=404, detail=prompts.UNKNOWN_COLLECTION)
    return HTTPException(status_code=502, detail=prompts.ADD_FAILED)


def user_resolver(mesh: Caller, settings: Settings) -> UserResolver:
    """Return the function that asks the retrieval worker who the signed-in caller is.

    The RAG verifies the token to answer, so a bad token is refused here, before any model call.
    """

    async def who_am_i() -> UUID:
        """Return the user ID the RAG verified for this request's token."""
        budget = contracts.Budget(tool_calls_left=1, cost_left_usd=settings.agent_max_cost_usd)
        report = await mesh.call(contracts.WHO_AM_I, contracts.WhoTask(budget=budget))
        if report.user_id is None:
            raise RagError("RAG me returned no user")
        return report.user_id

    return who_am_i


def collection_checker(mesh: Caller, settings: Settings) -> CollectionCheck:
    """Return the function that asks the RAG whether a collection is a research collection."""

    async def is_research(collection_id: UUID) -> bool:
        """Return the collection's research flag, read as the signed-in caller."""
        budget = contracts.Budget(tool_calls_left=1, cost_left_usd=settings.agent_max_cost_usd)
        task = contracts.CollectionTask(budget=budget, collection_id=collection_id)
        report = await mesh.call(contracts.GET_COLLECTION, task)
        return report.research

    return is_research


def document_lister(mesh: Caller, settings: Settings) -> DocumentLister:
    """Return the function that lists a collection's documents through the retrieval worker."""

    async def list_documents(collection_id: UUID) -> list[DocumentOut]:
        """List the documents as the signed-in caller (the RAG checks access)."""
        budget = contracts.Budget(tool_calls_left=1, cost_left_usd=settings.agent_max_cost_usd)
        task = contracts.ListTask(budget=budget, collection_id=collection_id)
        report = await mesh.call(contracts.LIST_PAPERS, task)
        return report.documents

    return list_documents


async def open_saver(stack: AsyncExitStack, settings: Settings) -> AsyncPostgresSaver | None:
    """Open the run-state checkpointer on `stack`; None when it is off or PostgreSQL is down.

    A checkpoint is a record of a run, so a database that is down at start-up is logged and the
    gateway runs without one (as it runs uncached when Redis is down).
    """
    if not settings.agent_checkpoints:
        return None
    try:
        return await stack.enter_async_context(checkpoints.open_checkpointer(settings))
    except psycopg.Error as exc:
        logger.error("checkpointer_unavailable", error_type=type(exc).__name__)
        return None


def create_app(
    settings: Settings, graph: MeshGraph | None = None, cache: AnswerCache | None = None,
    resolver: UserResolver | None = None, research_check: CollectionCheck | None = None,
    mesh: Caller | None = None, saved: SavedTurns | None = None,
) -> FastAPI:
    """Build the gateway. Without a graph it builds one over the configured RAG and Gemini.

    The answer cache is the one given, or (when the gateway builds its own graph) the Redis
    cache unless AGENT_CACHE_TTL_SECONDS is 0. The user resolver is the one given, or (with its
    own graph) the retrieval worker's `who_am_i`. The research check is the one given, or the
    retrieval worker's `get_collection`. `/papers/add` runs on the given mesh, or its own
    graph's. Turns are saved through the given store, or (with its own graph) the retrieval
    worker.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Build the supervisor at start-up (unless a graph was given); close its clients."""
        if graph is not None:
            yield
            return
        setup = build_mesh(settings)
        app.state.mesh = setup.mesh
        warming: list[asyncio.Task[None]] = []
        app.state.cache = build_answer_cache(settings, document_lister(setup.mesh, settings))
        app.state.resolver = user_resolver(setup.mesh, settings)
        app.state.research_check = collection_checker(setup.mesh, settings)
        app.state.saved = SavedTurns(setup.mesh, settings)
        try:
            async with AsyncExitStack() as stack:
                saver = await open_saver(stack, settings)
                app.state.graph = build_supervisor_graph(
                    setup.mesh, settings, setup.can_discover, checkpointer=saver
                )
                if isinstance(setup.mesh, RemoteMesh):  # in the background: start-up does not wait
                    warming.append(asyncio.create_task(setup.mesh.warm()))
                yield
        finally:
            for task in warming:
                task.cancel()
            await asyncio.gather(*warming, return_exceptions=True)
            if app.state.cache is not None:
                await app.state.cache.aclose()
            await setup.aclose()
            tracing.shutdown_langfuse()

    app = FastAPI(
        title="QueryMesh gateway", lifespan=lifespan, telemetry=tracing.FASTAPI_TELEMETRY_OFF
    )
    app.state.graph = graph
    app.state.cache = cache
    app.state.resolver = resolver
    app.state.research_check = research_check
    app.state.mesh = mesh
    app.state.saved = saved
    origins = [item.strip() for item in settings.web_origins.split(",") if item.strip()]
    app.add_middleware(
        CORSMiddleware, allow_origins=origins, allow_methods=prompts.CORS_METHODS,
        allow_headers=prompts.CORS_HEADERS,
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Report that the gateway is up."""
        return {"status": "ok"}

    async def caller_token(authorization: str | None = Header(default=None)) -> str | None:
        """Return the caller's bearer token; 401 before anything runs when it is required."""
        return request_token(authorization, settings)

    @app.post("/query/stream")
    async def query_stream(
        body: QueryRequest, token: str | None = Depends(caller_token)
    ) -> StreamingResponse:
        """Stream one research run as server-sent events, calling the RAG as the caller."""
        events = query_events(
            app.state.graph, body, settings, token, app.state.cache, app.state.resolver,
            app.state.research_check, app.state.saved,
        )
        return StreamingResponse(
            events, media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.post("/papers/add")
    async def papers_add(
        body: AddPapersRequest, token: str | None = Depends(caller_token)
    ) -> dict[str, list[dict[str, str]]]:
        """Queue the arXiv papers the user picked, as the caller."""
        try:
            with user_token_scope(token), tracer.start_as_current_span("papers.add"):
                if app.state.resolver is not None:
                    start_log_context(user_id=str(await app.state.resolver()))
                return {"results": await add_papers(app.state.mesh, body, settings)}
        except RagError as exc:
            logger.error("papers_add_refused", status=exc.status_code)
            raise add_error(exc) from exc
        except WorkerError as exc:
            logger.error("papers_add_failed", error=type(exc).__name__)
            raise HTTPException(status_code=502, detail=prompts.ADD_FAILED) from exc

    return app


def create_default_app() -> FastAPI:
    """Build the gateway from the environment (uvicorn's app factory)."""
    settings = get_settings()
    tracing.configure_tracing("agents-gateway")
    tracing.configure_langfuse(settings)
    setup_metrics("agents-gateway")
    install_usage_logging()
    return create_app(settings)
