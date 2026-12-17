"""The gateway's saved conversations: keep each finished turn, and rebuild follow-up memory.

The run-state checkpoints that carry a conversation's memory are deleted after
AGENT_CHECKPOINT_TTL_DAYS; the saved turns are kept with the collection. Neither call may fail
a question: a turn that cannot be saved is reported as not saved.
"""

from dataclasses import dataclass
from uuid import UUID, uuid4

from pydantic import ValidationError

from agents.exceptions import RagError, WorkerError
from agents.retrieval import models
from agents.supervisor.state import Turn
from agents.workers import contracts
from agents.workers.runtime import Caller
from app.config.settings import Settings
from app.observability.logs import get_logger

logger = get_logger(__name__)

UNKNOWN_STATUS = 404


@dataclass(frozen=True)
class FinishedTurn:
    """What one run showed: the question and the `done` event's data, steps, and time."""

    question: str  # user text: never logged
    done: dict  # the `done` event's data (answer, citations, suggested papers, limit)
    statuses: list[dict]
    elapsed_ms: int


def record_of(turn: FinishedTurn) -> models.ResearchRecord:
    """Return the run as the RAG stores it, long texts cut to its limits."""
    done = turn.done
    citations = [
        {**item, "filename": item["filename"][:500], "text": item["text"][:20000]}
        for item in done["citations"][:100]
    ]
    papers = [{**paper, "title": paper["title"][:500]} for paper in done["suggested_papers"][:50]]
    return models.ResearchRecord.model_validate(
        {
            "citations": citations, "statuses": turn.statuses[:100], "suggested_papers": papers,
            "limited_by": done["limited_by"], "trace_id": done["trace_id"],
            "elapsed_ms": turn.elapsed_ms,
        }
    )


def turns_of(conversation: models.ConversationDetail, answer_chars: int) -> list[Turn]:
    """Pair each saved question with its answer, the answer cut as the memory keeps it."""
    turns, question = [], ""
    for message in conversation.messages:
        if message.role == "user":
            question = message.content
        elif question:
            turns.append(Turn(question=question, answer=message.content[:answer_chars]))
            question = ""
    return turns


class SavedTurns:
    """Saves and reads research conversations through the retrieval worker, as the caller."""

    def __init__(self, mesh: Caller, settings: Settings) -> None:
        """Keep the mesh and the settings."""
        self._mesh = mesh
        self._settings = settings

    def _budget(self) -> contracts.Budget:
        """Return the budget of one RAG call."""
        return contracts.Budget(
            tool_calls_left=1, cost_left_usd=self._settings.agent_max_cost_usd
        )

    async def save(self, collection_id: UUID, conversation_id: UUID, turn: FinishedTurn) -> bool:
        """Save the turn; False (logged) when it could not be saved."""
        try:
            body = models.ResearchTurnIn(
                turn_id=uuid4(), question=turn.question[:2000],  # masking can lengthen it
                answer=turn.done["answer"][:40000], run=record_of(turn),
            )
            task = contracts.SaveTurnTask(
                budget=self._budget(), collection_id=collection_id,
                conversation_id=conversation_id, turn=body,
            )
            await self._mesh.call(contracts.SAVE_TURN, task)
        except (RagError, WorkerError, ValidationError) as exc:
            logger.warning("turn_not_saved", error_type=type(exc).__name__)
            return False
        return True

    async def load(self, collection_id: UUID, conversation_id: UUID) -> list[Turn] | None:
        """Return the saved turns; None when the caller has no such conversation.

        A conversation that cannot be read for another reason gives no turns, so the question
        runs under the same ID without the earlier context.
        """
        task = contracts.ConversationTask(
            budget=self._budget(), collection_id=collection_id, conversation_id=conversation_id
        )
        try:
            report = await self._mesh.call(contracts.GET_CONVERSATION, task)
        except RagError as exc:
            if exc.status_code == UNKNOWN_STATUS:
                return None
            logger.warning("conversation_not_loaded", error_type=type(exc).__name__)
            return []
        except WorkerError as exc:
            logger.warning("conversation_not_loaded", error_type=type(exc).__name__)
            return []
        assert report.conversation is not None  # a report without an error has its conversation
        return turns_of(report.conversation, self._settings.agent_history_answer_chars)
