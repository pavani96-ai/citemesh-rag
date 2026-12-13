"""Google Drive import: the client over a fake Drive, then the batch and the route."""

import asyncio
from collections.abc import Callable

import httpx
import pytest

from app.config.settings import Settings
from app.rag.prompts import prompts
from app.rag.providers import drive

pytestmark = pytest.mark.anyio

FILE_ID = "1AbCdEfGhIjKlMnOp"
PDF = b"%PDF-1.7 x"
SETTINGS = Settings(DRIVE_RETRY_BASE_S=0, MAX_UPLOAD_BYTES=1024)
GOOGLE = "application/vnd.google-apps."


def fake_drive(
    name: str = "report.pdf", mime: str = "application/pdf", content: bytes = PDF,
    replies: list[httpx.Response] | None = None,
) -> tuple[httpx.MockTransport, list[httpx.Request]]:
    """Return a Drive with one file, and the requests it saw. replies answer first, in order."""
    seen: list[httpx.Request] = []
    queued = list(replies or [])

    def handle(request: httpx.Request) -> httpx.Response:
        """Answer a metadata, download, or export request."""
        seen.append(request)
        if queued:
            return queued.pop(0)
        if request.url.params.get("alt") == "media" or request.url.path.endswith("/export"):
            return httpx.Response(200, content=content)
        return httpx.Response(200, json={"name": name, "mimeType": mime})

    return httpx.MockTransport(handle), seen


async def fetch(transport: httpx.MockTransport) -> tuple[str, bytes]:
    """Fetch the fake file."""
    return await drive.fetch_drive_file(FILE_ID, "tok", SETTINGS, transport)


def refusal(status: int, reason: str = "", headers: dict | None = None) -> httpx.Response:
    """Build a Drive error reply."""
    return httpx.Response(status, json={"error": {"errors": [{"reason": reason}]}}, headers=headers)


async def test_a_stored_file_is_downloaded_with_the_token() -> None:
    """The file comes from www.googleapis.com with the user's token."""
    transport, seen = fake_drive()

    assert await fetch(transport) == ("report.pdf", PDF)
    assert {request.url.host for request in seen} == {"www.googleapis.com"}
    assert all(request.headers["authorization"] == "Bearer tok" for request in seen)


async def test_google_files_are_exported() -> None:
    """Docs, Sheets and Slides are exported to their Office formats."""
    office = "application/vnd.openxmlformats-officedocument."
    for kind, suffix, export_type in (
        ("document", ".docx", "wordprocessingml.document"),
        ("spreadsheet", ".xlsx", "spreadsheetml.sheet"),
        ("presentation", ".pptx", "presentationml.presentation"),
    ):
        transport, seen = fake_drive(name="Plan v1.2", mime=GOOGLE + kind)

        name, _ = await fetch(transport)

        assert name == f"Plan v1.2{suffix}"
        assert seen[-1].url.path.endswith("/export")
        assert seen[-1].url.params["mimeType"] == office + export_type


async def test_a_path_in_the_name_is_dropped() -> None:
    """Only the last part of a Drive name is kept."""
    transport, _ = fake_drive(name="a/b\\report.pdf")

    assert (await fetch(transport))[0] == "report.pdf"


async def test_refusals_say_why() -> None:
    """Each refusal carries a message the user can act on."""
    cases: list[tuple[Callable[[], httpx.MockTransport], str]] = [
        (lambda: fake_drive(mime=GOOGLE + "folder")[0], prompts.DRIVE_UNSUPPORTED),
        (lambda: fake_drive(replies=[refusal(404)])[0], prompts.DRIVE_NOT_FOUND),
        (lambda: fake_drive(replies=[refusal(403, "exportSizeLimitExceeded")])[0],
         prompts.DRIVE_TOO_BIG_TO_EXPORT),
        (lambda: fake_drive(content=b"x" * 2000)[0],
         prompts.DRIVE_TOO_LARGE.format(limit_mb=0)),
    ]
    for build, message in cases:
        with pytest.raises(drive.DriveError, match=message):
            await fetch(build())
    with pytest.raises(drive.DriveAuthError):
        await fetch(fake_drive(replies=[refusal(401)])[0])


async def test_a_redirect_is_not_followed() -> None:
    """The token never follows Drive to another address."""
    moved = httpx.Response(302, headers={"location": "https://example.com/x"})
    transport, seen = fake_drive(replies=[moved])

    with pytest.raises(drive.DriveError):
        await fetch(transport)
    assert len(seen) == 1


async def test_a_busy_drive_is_retried_then_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """429, 5xx and rate-limit 403s are retried; a named wait is honoured."""
    waits: list[float] = []

    async def record(seconds: float) -> None:
        """Note a Retry-After wait without waiting."""
        waits.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", record)
    busy = [refusal(429, headers={"retry-after": "7"}), refusal(403, "userRateLimitExceeded")]
    transport, seen = fake_drive(replies=busy)

    assert (await fetch(transport))[0] == "report.pdf"
    assert 7.0 in waits and len(seen) == 4

    transport, seen = fake_drive(replies=[refusal(500)] * 5)
    with pytest.raises(drive.DriveError, match=prompts.DRIVE_UNAVAILABLE):
        await fetch(transport)
    assert len(seen) == SETTINGS.drive_max_attempts
