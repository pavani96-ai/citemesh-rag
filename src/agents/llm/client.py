"""One model call that returns a Pydantic value and what the call cost.

The graph nodes take an `AgentLlm`, so tests pass a fake and make no network call.
"""

from typing import Protocol

from llama_index.core.llms import LLM, ChatMessage, MessageRole
from pydantic import BaseModel, ValidationError

from agents.exceptions import ModelOutputError
from agents.llm.schemas import Reply
from app.config.gemini import unusable_reply
from app.config.settings import Settings
from app.observability.logs import get_logger
from app.observability.metrics import call_cost_usd, llm_stage
from app.utils.answer_stream import DeltaSink, read_streamed
from app.utils.retry import retryable

logger = get_logger(__name__)


class AgentLlm(Protocol):
    """What a node needs from a model: ask for JSON that matches a schema."""

    async def reply[T: BaseModel](self, prompt: str, schema: type[T], stage: str) -> Reply[T]:
        """Return the reply validated as `schema`; raise ModelOutputError when it does not fit."""
        ...

    async def stream_reply[T: BaseModel](
        self, prompt: str, schema: type[T], stage: str, on_text: DeltaSink
    ) -> Reply[T]:
        """Return `reply`, sending the schema's `text` field to on_text as it is written."""
        ...


class GeminiJson:
    """A Gemini model that answers in JSON, logged as `llm_usage` under the given stage."""

    def __init__(self, llm: LLM, model: str, settings: Settings) -> None:
        """Keep the LlamaIndex model, its name (for prices), and the settings."""
        self._llm = llm
        self._model = model
        self._settings = settings

    async def reply[T: BaseModel](self, prompt: str, schema: type[T], stage: str) -> Reply[T]:
        """Call the model with the schema as Gemini's response schema and validate the text."""
        messages, config = _request(prompt, schema)
        with llm_stage(stage):
            try:
                response = await self._llm.achat(messages, generation_config=config)
            except (RuntimeError, ValueError) as exc:
                _raise_if_unusable(exc, stage)
                raise
        cost = call_cost_usd(self._settings, self._model, response.raw)
        return Reply(_parsed(str(response.message.content or ""), schema, stage, cost), cost)

    async def stream_reply[T: BaseModel](
        self, prompt: str, schema: type[T], stage: str, on_text: DeltaSink
    ) -> Reply[T]:
        """Return `reply`, sending the schema's `text` field to on_text as it is written.

        A stream that fails for a passing reason (a stall, a 5xx) is discarded and the reply is
        asked for once more, whole.
        """
        messages, config = _request(prompt, schema)
        try:
            with llm_stage(stage):
                text, raw = await read_streamed(self._llm, messages, config, "text", on_text)
        except Exception as exc:
            _raise_if_unusable(exc, stage)
            if not retryable(exc):
                raise
            logger.warning("model_stream_failed", stage=stage, error=type(exc).__name__)
            await on_text(None)
            return await self.reply(prompt, schema, stage)
        cost = call_cost_usd(self._settings, self._model, raw)
        return Reply(_parsed(text, schema, stage, cost), cost)


def _request(prompt: str, schema: type[BaseModel]) -> tuple[list[ChatMessage], dict]:
    """Return the messages and the JSON response config for one call."""
    messages = [ChatMessage(role=MessageRole.USER, content=prompt)]
    return messages, {"response_mime_type": "application/json", "response_schema": schema}


def _raise_if_unusable(error: Exception, stage: str) -> None:
    """Raise ModelOutputError when the model stopped early or returned no reply."""
    if reason := unusable_reply(error):
        logger.warning("model_reply_unusable", stage=stage, reason=reason)
        raise ModelOutputError(stage) from error


def _parsed[T: BaseModel](text: str, schema: type[T], stage: str, cost_usd: float) -> T:
    """Validate the model's text as `schema`."""
    try:
        return schema.model_validate_json(text)
    except ValidationError as exc:
        logger.warning("model_reply_unusable", stage=stage, reason="invalid_json")
        raise ModelOutputError(stage, cost_usd) from exc


class FallbackLlm:
    """Asks the primary model; when the provider is out, asks the fallback model once."""

    def __init__(self, primary: AgentLlm, fallback: AgentLlm) -> None:
        """Keep both models."""
        self._primary = primary
        self._fallback = fallback

    async def reply[T: BaseModel](self, prompt: str, schema: type[T], stage: str) -> Reply[T]:
        """Return the primary's reply, or the fallback's after a provider outage."""
        try:
            return await self._primary.reply(prompt, schema, stage)
        except Exception as exc:
            if not retryable(exc):
                raise
            logger.warning("model_fallback", stage=stage, error=type(exc).__name__)
            return await self._fallback.reply(prompt, schema, stage)

    async def stream_reply[T: BaseModel](
        self, prompt: str, schema: type[T], stage: str, on_text: DeltaSink
    ) -> Reply[T]:
        """Stream the primary's reply, or the fallback's after a provider outage."""
        try:
            return await self._primary.stream_reply(prompt, schema, stage, on_text)
        except Exception as exc:
            if not retryable(exc):
                raise
            logger.warning("model_fallback", stage=stage, error=type(exc).__name__)
            await on_text(None)
            return await self._fallback.stream_reply(prompt, schema, stage, on_text)
