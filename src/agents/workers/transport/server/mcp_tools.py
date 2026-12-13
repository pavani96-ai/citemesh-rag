"""Serve a skill as an MCP tool whose input and output schemas are its task and report."""

from itertools import count
from typing import Any

from mcp.server.fastmcp import Context, FastMCP
from mcp.types import ToolAnnotations

from agents.workers.runtime import BoundSkill, serve_skill
from app.utils.answer_stream import DeltaSink, streaming_to

# Tools may call out and cost money; none changes anything the user owns, except ingest_paper.
TOOL_HINTS = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True)


def register_tool(mcp: FastMCP, bound: BoundSkill) -> None:
    """Add one skill as an MCP tool whose input and output schemas are its task and report."""
    spec = bound.spec

    async def tool(task: Any, ctx: Any) -> Any:
        """Run the skill; a failure comes back inside the report."""
        with streaming_to(progress_sink(ctx)):
            return await serve_skill(bound, task, "mcp")

    tool.__annotations__ = {"task": spec.task, "ctx": Context, "return": spec.report}
    mcp.add_tool(tool, name=spec.name, description=spec.description, annotations=TOOL_HINTS)


def progress_sink(ctx: Context) -> DeltaSink | None:
    """Send words to the caller as progress messages, or None when it did not ask for any.

    `Context.report_progress` leaves out the request ID, and a stateless server then drops the
    message, so the session is called with it.
    """
    meta = ctx.request_context.meta
    token = meta.progressToken if meta else None
    if token is None:
        return None
    sent = count(1)

    async def sink(text: str | None) -> None:
        """Send one piece of text (no message: discard what was shown)."""
        await ctx.session.send_progress_notification(
            token, next(sent), message=text, related_request_id=ctx.request_id
        )

    return sink
