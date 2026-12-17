"""Saved-conversation skills: keep a finished turn, and read a conversation back.

Both run as the signed-in caller; the RAG owns the tables and checks who the conversation is.
"""

from uuid import UUID

from agents.retrieval.models import ConversationDetail, ResearchTurnIn
from agents.workers.contracts.base import Report, SkillSpec, Task


class SaveTurnTask(Task):
    """Save one finished research turn."""

    collection_id: UUID
    conversation_id: UUID
    turn: ResearchTurnIn


class SaveTurnReport(Report):
    """The saved conversation's title."""

    title: str = ""


class ConversationTask(Task):
    """Read one saved research conversation."""

    collection_id: UUID
    conversation_id: UUID


class ConversationReport(Report):
    """The conversation, with its messages."""

    conversation: ConversationDetail | None = None


SAVE_TURN = SkillSpec(
    "retrieval", "save_turn", "Save a finished research turn in the caller's conversation.",
    SaveTurnTask, SaveTurnReport,
)

GET_CONVERSATION = SkillSpec(
    "retrieval", "get_conversation", "Return one of the caller's saved research conversations.",
    ConversationTask, ConversationReport,
)
