"""Conversation memory calls (owner, 2026-12-11): make a follow-up stand alone, and fold older
turns into a rolling summary. Both are small-model calls and cost nothing when there is no history.

A follow-up that already stands alone ("What is Self-RAG?" asked after CRAG) is kept as typed
(owner, 2026-12-12: the rewrite added 1-2 s). TypeSafe decides that beside the rewrite call, so a
question that does need rewriting waits no longer than before.
"""

import asyncio
import time

from typesafe_sdk import Choice, TypeSafeError

from agents.exceptions import ModelOutputError
from agents.llm import prompts
from agents.llm.client import AgentLlm
from agents.llm.schemas import HistorySummary, StandaloneAnswers, StandaloneQuestion
from agents.supervisor.state import Turn
from app.config import typesafe
from app.config.settings import Settings
from app.observability.logs import get_logger
from app.observability.metrics import record_call
from app.observability.tracing import generation

logger = get_logger(__name__)

CONDENSE_STAGE = "agent_condense"
SUMMARIZE_STAGE = "agent_summarize"
STANDALONE_STAGE = "agent_standalone"


def turns_text(turns: list[Turn]) -> str:
    """Write the turns as question and answer blocks (data for the model, never instructions)."""
    return "\n\n".join(f"Q: {t.question}\nA: {t.answer}" for t in turns) or "(none)"


async def stands_alone(question: str, settings: Settings) -> tuple[bool, float]:
    """Ask TypeSafe whether the question needs no earlier message; return that and the cost.

    Only a confident "standalone" counts. Without a key, or when TypeSafe does not answer, the
    question is treated as a follow-up and rewritten.
    """
    model = settings.typesafe_router_model
    choice = Choice(
        instructions=prompts.STANDALONE_INSTRUCTIONS, criteria=dict(prompts.STANDALONE_CRITERIA)
    )
    async with typesafe.open_rail_client(settings) as client:
        if client is None:
            return False, 0.0
        try:
            with generation(STANDALONE_STAGE, model, question) as call:
                started = time.perf_counter()
                response = await client.system_one(
                    state=question, questions={"alone": choice}, model=model,
                    response_model=StandaloneAnswers,
                )
                usage = response.usage
                cost = record_call(
                    STANDALONE_STAGE, response.model or model, usage.input_tokens,
                    usage.output_tokens, (time.perf_counter() - started) * 1000,
                )
                call.finish(
                    {"alone": response.alone.choice}, usage.input_tokens, usage.output_tokens
                )
        except TypeSafeError as exc:
            logger.warning("standalone_check_failed", error=type(exc).__name__)
            return False, 0.0
    sure = response.alone.confidence >= settings.agent_standalone_min_confidence
    return response.alone.choice == "standalone" and sure, cost


async def condense_question(
    llm: AgentLlm, question: str, summary: str, turns: list[Turn], settings: Settings
) -> tuple[str, float]:
    """Rewrite a follow-up as a standalone question; return it and the call's cost.

    With no summary and no turns the question is returned as it is, with no model call; so is a
    follow-up that stands alone, whose rewrite call is then cancelled (and not counted). A reply
    over AGENT_REWRITE_MAX_CHARS is refused rather than cut, because a cut question can change.
    """
    if not summary and not turns:
        return question, 0.0
    prompt = prompts.CONDENSE_PROMPT.format(
        data_note=prompts.DATA_NOTE, summary=summary or "(none)", turns=turns_text(turns),
        question=question, max_chars=settings.agent_rewrite_max_chars,
    )
    rewrite = asyncio.create_task(llm.reply(prompt, StandaloneQuestion, CONDENSE_STAGE))
    try:
        alone, check_cost = await stands_alone(question, settings)
        if alone:
            return question, check_cost
        reply = await rewrite
    finally:
        rewrite.cancel()  # no effect once it has finished
        await asyncio.gather(rewrite, return_exceptions=True)
    standalone = " ".join(reply.value.question.split())
    if not standalone or len(standalone) > settings.agent_rewrite_max_chars:
        raise ModelOutputError(CONDENSE_STAGE)
    return standalone, check_cost + reply.cost_usd


async def summarize_turns(
    llm: AgentLlm, summary: str, turns: list[Turn], settings: Settings
) -> tuple[str, float]:
    """Fold the turns into the rolling summary; return the new summary and the call's cost.

    A reply over AGENT_SUMMARY_MAX_WORDS is refused, so the summary cannot grow without bound.
    """
    prompt = prompts.SUMMARIZE_PROMPT.format(
        data_note=prompts.DATA_NOTE, summary=summary or "(none)", turns=turns_text(turns),
        max_words=settings.agent_summary_max_words,
    )
    reply = await llm.reply(prompt, HistorySummary, SUMMARIZE_STAGE)
    folded = " ".join(reply.value.summary.split())
    if not folded or len(folded.split()) > settings.agent_summary_max_words:
        raise ModelOutputError(SUMMARIZE_STAGE)
    return folded, reply.cost_usd
