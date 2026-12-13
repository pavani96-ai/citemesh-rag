"""Google Drive import: the client over a fake Drive, then the batch and the route."""

import asyncio
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import auth, upload_pipeline
from app.api.main import app
from app.api.routes import get_storage
from app.config.settings import Settings
from app.db.connection import get_db
from app.rag.prompts import prompts
from app.rag.providers import drive
from app.rag.storage.document_storage import LocalStorage
from app.schema import models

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


def picked(*names: str) -> models.DriveUpload:
    """A request for one file ID per name."""
    ids = [f"{name:0<12}" for name in names]
    return models.DriveUpload(access_token="token-123456", file_ids=ids)


def files_named(monkeypatch: pytest.MonkeyPatch, files: dict[str, object]) -> None:
    """Make the Drive client return (name, bytes) or raise, by the start of the file ID."""

    async def fetch_one(file_id: str, token: str, settings: Settings) -> tuple[str, bytes]:
        """Answer from the table."""
        assert token == "token-123456"
        outcome = files[file_id.rstrip("0")]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(upload_pipeline, "fetch_drive_file", fetch_one)


async def run(tmp_path: Path, body: models.DriveUpload, **changes: object) -> list:
    """Import into a temporary store."""
    settings = Settings(**changes)
    return await upload_pipeline.process_drive(LocalStorage(tmp_path), uuid4(), body, settings)


async def test_one_bad_file_fails_alone(monkeypatch, tmp_path: Path) -> None:
    """A Drive refusal and a refused type fail by themselves; the rest are stored."""
    files_named(monkeypatch, {
        "a": ("a.pdf", PDF), "b": drive.DriveError(prompts.DRIVE_NOT_FOUND),
        "c": ("c.exe", b"MZ"), "d": ("d.pdf", PDF),
    })

    results = await run(tmp_path, picked("a", "b", "c", "d"))

    assert [r.status for r in results] == ["stored", "failed", "failed", "stored"]
    assert results[1].error == prompts.DRIVE_NOT_FOUND and results[2].filename == "c.exe"


async def test_batch_limits_hold(monkeypatch, tmp_path: Path) -> None:
    """Too many files are refused whole; a file past the batch size fails alone."""
    files_named(monkeypatch, {"a": ("a.pdf", PDF), "b": ("b.pdf", PDF)})
    with pytest.raises(HTTPException) as error:
        await run(tmp_path, picked("a", "b"), MAX_BATCH_FILES=1)
    assert error.value.status_code == 413

    results = await run(tmp_path, picked("a", "b"), MAX_BATCH_BYTES=len(PDF))

    assert [r.status for r in results] == ["stored", "failed"]
    assert "in total" in results[1].error


async def test_a_refused_token_is_400_not_401(monkeypatch, tmp_path: Path) -> None:
    """A 401 would sign the user out of the app, so Drive's refusal is a 400."""
    files_named(monkeypatch, {"a": drive.DriveAuthError(prompts.DRIVE_SIGN_IN_AGAIN)})

    with pytest.raises(HTTPException) as error:
        await run(tmp_path, picked("a"))

    assert error.value.status_code == 400
    assert error.value.detail == prompts.DRIVE_SIGN_IN_AGAIN


def test_the_route_needs_edit_access_and_a_plain_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader is refused before Drive is called, and an ID cannot be a path."""
    files_named(monkeypatch, {"a": ("a.pdf", PDF)})
    role = {"value": "owner"}

    async def membership(conn: object, collection_id: object, user_id: object) -> tuple:
        """The caller's role in the collection."""
        return str(uuid4()), role["value"]

    monkeypatch.setattr(auth, "collection_membership", membership)
    app.dependency_overrides[get_db] = lambda: None
    app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
    try:
        client, url = TestClient(app), f"/collections/{uuid4()}/uploads/drive"
        body = {"access_token": "token-123456", "file_ids": ["a00000000000", "a00000000000"]}
        stored = client.post(url, json=body)
        path = client.post(url, json={**body, "file_ids": ["../secret-file"]})
        role["value"] = "reader"
        reader = client.post(url, json=body)
    finally:
        app.dependency_overrides.clear()
    assert [r["status"] for r in stored.json()] == ["stored"]
    assert path.status_code == 422 and reader.status_code == 403


def test_a_bad_request_never_echoes_the_token() -> None:
    """A validation reply says what is wrong without repeating what was sent."""
    client, url = TestClient(app), f"/collections/{uuid4()}/uploads/drive"
    secret = "secret-token-" + "x" * 8
    app.dependency_overrides[get_db] = lambda: None
    try:
        replies = [
            client.post(url, json={"access_token": secret}),
            client.post(url, json={"access_token": "short-9x", "file_ids": ["a00000000000"]}),
            client.post(url, json={"access_token": secret, "file_ids": ["../x"]}),
        ]
    finally:
        app.dependency_overrides.clear()
    assert [reply.status_code for reply in replies] == [422, 422, 422]
    assert not any(secret in reply.text or "short-9x" in reply.text for reply in replies)
    assert replies[0].json()["detail"][0]["loc"] == ["body", "file_ids"]
