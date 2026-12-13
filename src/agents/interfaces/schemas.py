"""Request bodies of the gateway's HTTP routes."""

from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from agents.llm.prompts import ARXIV_REF_PATTERN


class QueryRequest(BaseModel):
    """Body of POST /query/stream: one research question over one collection."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    collection_id: UUID
    # The conversation this question continues (the `conversation_id` of an earlier `done`
    # event). Without one the gateway starts a conversation and returns its ID.
    conversation_id: UUID | None = None


class AddPapersRequest(BaseModel):
    """Body of POST /papers/add: the suggested papers the user picked."""

    model_config = ConfigDict(extra="forbid")

    collection_id: UUID
    arxiv_ids: list[Annotated[str, Field(pattern=ARXIV_REF_PATTERN)]] = Field(
        min_length=1, max_length=20  # AGENT_MAX_NEW_PAPERS goes up to 20
    )
