"""Refuse an upload over the batch limit while it arrives, before the server has stored it.

FastAPI reads a whole multipart body before the route runs, so the route's own size check comes
too late to protect the disk.
"""

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api import upload_pipeline
from app.config.settings import Settings
from app.rag.prompts import patterns


class UploadLimit:
    """ASGI middleware that measures the body of a multipart upload."""

    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        """Wrap the app; the limits are read from settings on each request."""
        self.app, self.settings = app, settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Answer 413 for a declared size over the limit, else count the body as it is read."""
        if not _is_upload(scope):
            await self.app(scope, receive, send)
            return
        limit = self.settings.max_batch_bytes + self.settings.max_upload_overhead_bytes
        detail = upload_pipeline.batch_too_big(self.settings)
        if _declared_size(scope) > limit:
            await JSONResponse({"detail": detail}, status_code=413)(scope, receive, send)
            return
        await self.app(scope, _counted(receive, limit, detail), send)


def _is_upload(scope: Scope) -> bool:
    """Return True for a request to the multipart upload route."""
    if scope["type"] != "http" or scope["method"] != "POST":
        return False
    return patterns.UPLOAD_PATH.fullmatch(scope["path"]) is not None


def _declared_size(scope: Scope) -> int:
    """Return the Content-Length, or 0 when it is missing or not a number."""
    value = dict(scope["headers"]).get(b"content-length", b"")
    return int(value) if value.isdigit() else 0


def _counted(receive: Receive, limit: int, detail: str) -> Receive:
    """Wrap receive so that a body growing past the limit stops the request with 413."""
    total = 0

    async def counted() -> Message:
        """Pass one message on, adding its body to the total."""
        nonlocal total
        message = await receive()
        total += len(message.get("body", b""))
        if total > limit:
            raise HTTPException(status_code=413, detail=detail)
        return message

    return counted
