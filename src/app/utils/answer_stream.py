"""Stream an answer's words while the model is still writing its JSON reply.

Shared by the RAG's answer call and the agents' writer. A caller that wants the words sets a
sink with `streaming_to`; the code that calls the model finds it with `delta_sink`.
"""

import json
import re
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

# Takes the next piece of answer text; None means "discard what was shown".
DeltaSink = Callable[[str | None], Awaitable[None]]

# Complete characters of a JSON string: plain ones and whole escapes (a surrogate pair as one).
COMPLETE_TEXT = re.compile(
    r'''(?:[^"\\]|\\["\\/bfnrt]|\\u[dD][89abAB][0-9a-fA-F]{2}\\u[0-9a-fA-F]{4}'''
    r'''|\\u(?![dD][89abAB])[0-9a-fA-F]{4})*'''
)

_SINK: ContextVar[DeltaSink | None] = ContextVar("answer_delta_sink", default=None)


def delta_sink() -> DeltaSink | None:
    """Return the sink that wants the words of this call, or None when nobody does."""
    return _SINK.get()


@contextmanager
def streaming_to(sink: DeltaSink | None) -> Iterator[None]:
    """Send the words written inside this block to `sink` (None: to nobody)."""
    token = _SINK.set(sink)
    try:
        yield
    finally:
        _SINK.reset(token)


class JsonStringField:
    """Decode one string field of a JSON object fed in pieces of any size."""

    def __init__(self, name: str) -> None:
        """Watch for the field `name`."""
        self._opening = re.compile(rf'"{re.escape(name)}"\s*:\s*"')
        self._buffer = ""
        self._position: int | None = None

    def feed(self, chunk: str) -> str:
        """Add the next piece of the reply; return the new text of the field it completed."""
        self._buffer += chunk
        if self._position is None:
            opening = self._opening.search(self._buffer)
            if opening is None:
                return ""
            self._position = opening.end()
        complete = COMPLETE_TEXT.match(self._buffer, self._position)
        self._position = complete.end()
        return json.loads(f'"{complete.group()}"', strict=False)


async def read_streamed(
    llm: Any, messages: list, config: dict, field: str, sink: DeltaSink
) -> tuple[str, Any]:
    """Call a LlamaIndex model, sending `field` to the sink; return the text and last raw chunk."""
    words, parts, raw = JsonStringField(field), [], None
    stream = await llm.astream_chat(messages, generation_config=config)
    async for chunk in stream:
        parts.append(chunk.delta or "")
        raw = chunk.raw
        if new := words.feed(parts[-1]):
            await sink(new)
    return "".join(parts), raw
