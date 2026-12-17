"""Ask the decision model whether a follow-up question needs the earlier conversation.

Shared by the RAG's rewriter and the QueryMesh condense step: a question that already stands
alone is kept as typed, so it is neither slowed nor changed by a rewrite. Each caller passes its
own instructions and criteria.
"""

import time

from typesafe_sdk import Choice, TypeSafeError

from app.config import typesafe
from app.config.settings import Settings
from app.observability.logs import get_logger
from app.observability.metrics import record_call
from app.observability.tracing import generation
from app.schema.models import StandaloneAnswers

logger = get_logger(__name__)


async def stands_alone(
    question: str, settings: Settings, instructions: str, criteria: dict[str, str], stage: str,
) -> tuple[bool, float]:
    """Return whether the question needs no earlier message, and the call's cost.

    Only a confident "standalone" counts. Without a key, or when TypeSafe does not answer, the
    question is treated as a follow-up and rewritten. `criteria` has the keys "standalone" and
    "follow_up".
    """
    model = settings.typesafe_router_model
    choice = Choice(instructions=instructions, criteria=dict(criteria))
    async with typesafe.open_rail_client(settings) as client:
        if client is None:
            return False, 0.0
        try:
            with generation(stage, model, question) as call:
                started = time.perf_counter()
                response = await client.system_one(
                    state=question, questions={"alone": choice}, model=model,
                    response_model=StandaloneAnswers,
                )
                usage = response.usage
                cost = record_call(
                    stage, response.model or model, usage.input_tokens, usage.output_tokens,
                    (time.perf_counter() - started) * 1000,
                )
                call.finish(
                    {"alone": response.alone.choice}, usage.input_tokens, usage.output_tokens
                )
        except TypeSafeError as exc:
            logger.warning("standalone_check_failed", error=type(exc).__name__)
            return False, 0.0
    sure = response.alone.confidence >= settings.agent_standalone_min_confidence
    return response.alone.choice == "standalone" and sure, cost
