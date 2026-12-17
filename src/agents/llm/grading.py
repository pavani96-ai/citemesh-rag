"""The grader, rewriter, and classifier: the calls that decide what the loop does next."""

import time
from dataclasses import dataclass
from typing import cast

from typesafe_sdk import Choice

from agents.exceptions import ModelOutputError
from agents.llm import prompts, schemas
from agents.llm.client import AgentLlm
from agents.llm.schemas import ArxivQuery, GradeResult, QueryRewrite
from agents.retrieval.models import Passage
from agents.supervisor.state import Route
from app.config import typesafe
from app.config.gemini import ModelNotConfiguredError
from app.config.settings import Settings
from app.observability.logs import get_logger
from app.observability.metrics import record_call
from app.observability.tracing import generation

logger = get_logger(__name__)

GRADE_STAGE = "agent_grade"
REWRITE_STAGE = "agent_rewrite"
DISCOVER_STAGE = "agent_discover"
CLASSIFY_STAGE = "agent_classify"


@dataclass(frozen=True)
class Grading:
    """The kept passages (best first), whether they are enough, and what is still missing.

    needs_papers: what is missing is probably in papers the collection does not hold.
    """

    relevant: list[Passage]
    sufficient: bool
    missing: str
    cost_usd: float
    needs_papers: bool = False


def numbered_passages(passages: list[Passage], max_chars: int) -> str:
    """Return the passages as numbered <passage> blocks, each cut at max_chars."""
    blocks = [
        f'<passage n="{n}" source="{p.filename}, page {p.page}">\n{p.text[:max_chars]}\n</passage>'
        for n, p in enumerate(passages, start=1)
    ]
    return "\n\n".join(blocks)


def share_places(passages: list[Passage], limit: int) -> list[Passage]:
    """Keep `limit` passages, the papers taking turns for the places, in the order given.

    Taking the first `limit` let one paper fill every place: a comparison of Self-RAG with CRAG
    lost every passage that explains CRAG, because Self-RAG's ranked first (2026-12-12).
    """
    taken: dict[object, int] = {}
    turns: list[tuple[int, int]] = []
    for index, passage in enumerate(passages):
        turn = taken.get(passage.document_id, 0)
        taken[passage.document_id] = turn + 1
        turns.append((turn, index))
    chosen = sorted(index for _, index in sorted(turns)[:limit])
    return [passages[index] for index in chosen]


async def grade_passages(
    llm: AgentLlm, question: str, passages: list[Passage], settings: Settings
) -> Grading:
    """Ask the grading model which passages help and whether they are enough.

    With no passages there is nothing to grade and no model call. A verdict for a number that
    was not shown is ignored, and a passage with no verdict is not kept. At most
    AGENT_MAX_KEPT_PASSAGES are kept, the papers taking turns, in the order they were given.
    """
    if not passages:
        return Grading([], False, "", 0.0)
    prompt = prompts.GRADE_PROMPT.format(
        data_note=prompts.DATA_NOTE, question=question,
        passages=numbered_passages(passages, settings.agent_grade_passage_chars),
    )
    reply = await llm.reply(prompt, GradeResult, GRADE_STAGE)
    kept = _kept_numbers(reply.value, len(passages))
    marked = [p for n, p in enumerate(passages, start=1) if n in kept]
    relevant = share_places(marked, settings.agent_max_kept_passages)
    logger.info(
        "passages_graded", found=len(passages), marked_relevant=len(marked), kept=len(relevant),
    )
    sufficient = reply.value.sufficient and bool(relevant)
    missing = "" if sufficient else reply.value.missing.strip()
    needs_papers = reply.value.new_papers and not sufficient
    return Grading(relevant, sufficient, missing, reply.cost_usd, needs_papers)


def _kept_numbers(result: GradeResult, count: int) -> set[int]:
    """Return the shown passage numbers the grader marked relevant."""
    return {g.passage for g in result.grades if g.relevant and 1 <= g.passage <= count}


async def rewrite_query(
    llm: AgentLlm, question: str, tried: list[str], missing: str, settings: Settings
) -> tuple[str, float]:
    """Ask the small model for a new search query; return it and the call's cost.

    A reply over AGENT_REWRITE_MAX_CHARS is refused rather than cut, because a cut query can
    change its meaning.
    """
    prompt = prompts.REWRITE_PROMPT.format(
        data_note=prompts.DATA_NOTE, question=question, tried="\n".join(f"- {q}" for q in tried),
        missing=missing or "(not stated)", max_chars=settings.agent_rewrite_max_chars,
    )
    reply = await llm.reply(prompt, QueryRewrite, REWRITE_STAGE)
    query = " ".join(reply.value.query.split())
    if not query or len(query) > settings.agent_rewrite_max_chars:
        raise ModelOutputError(REWRITE_STAGE)
    return query, reply.cost_usd


async def write_arxiv_query(
    llm: AgentLlm, question: str, missing: str, settings: Settings
) -> tuple[str, float]:
    """Ask the small model for arXiv search keywords; return them and the call's cost.

    A reply over AGENT_REWRITE_MAX_CHARS is refused rather than cut, as for a rewrite.
    """
    prompt = prompts.ARXIV_QUERY_PROMPT.format(
        data_note=prompts.DATA_NOTE, question=question, missing=missing or "(not stated)",
        max_chars=settings.agent_rewrite_max_chars,
    )
    reply = await llm.reply(prompt, ArxivQuery, DISCOVER_STAGE)
    keywords = " ".join(reply.value.query.split())
    if not keywords or len(keywords) > settings.agent_rewrite_max_chars:
        raise ModelOutputError(DISCOVER_STAGE)
    return keywords, reply.cost_usd


async def classify_question(question: str, settings: Settings) -> tuple[Route, float]:
    """Ask the TypeSafe decision model which path a question takes; return it and the cost.

    An off_topic choice below ROUTER_OFF_TOPIC_MIN_CONFIDENCE is searched ("research") instead
    of refused, as in the RAG's router.
    """
    model = settings.typesafe_router_model
    route_choice = Choice(
        instructions=prompts.CLASSIFY_INSTRUCTIONS, criteria=dict(prompts.CLASSIFY_CRITERIA)
    )
    async with typesafe.open_decision_client(settings) as client:
        if client is None:
            raise ModelNotConfiguredError("TYPESAFE_API_KEY is not set.")
        with generation(CLASSIFY_STAGE, model, question) as call:
            started = time.perf_counter()
            response = await client.system_one(
                state=question, questions={"route": route_choice}, model=model,
                response_model=schemas.ClassifyAnswers,
            )
            usage = response.usage
            cost = record_call(
                CLASSIFY_STAGE, response.model or model, usage.input_tokens, usage.output_tokens,
                (time.perf_counter() - started) * 1000,
            )
            route = response.route.choice
            call.finish({"route": route}, usage.input_tokens, usage.output_tokens)
    if route not in prompts.CLASSIFY_CRITERIA:
        raise ModelOutputError(CLASSIFY_STAGE)
    doubtful = response.route.confidence < settings.router_off_topic_min_confidence
    if route == "off_topic" and doubtful:
        return "research", cost
    return cast(Route, route), cost
