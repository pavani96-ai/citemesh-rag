"""Download one file the user picked in Google Drive, with the user's own access token.

The token is used only for these calls: never stored, logged, or traced. Every call goes to
www.googleapis.com and redirects are not followed, so the token cannot be sent anywhere else.
The file ID is checked by the caller (patterns.DRIVE_FILE_ID_PATTERN). Google Docs, Sheets and
Slides have no file of their own and are exported to their Office formats; Drive limits an
export to 10 MB. Rate limits and server errors are retried (app/utils/retry.py).
"""

import asyncio
from pathlib import PurePosixPath

import httpx
from pydantic import ValidationError

from app.config.settings import Settings
from app.observability.logs import get_logger
from app.rag.prompts import prompts
from app.rag.prompts.patterns import DRIVE_EXPORTS, DRIVE_GOOGLE_PREFIX
from app.schema import models
from app.utils.retry import awith_backoff

logger = get_logger(__name__)

FILES_URL = "https://www.googleapis.com/drive/v3/files"
RATE_LIMIT_REASONS = frozenset({"userRateLimitExceeded", "rateLimitExceeded"})


class DriveError(Exception):
    """A Drive file that cannot be imported. The message is safe to show to the user."""


class DriveAuthError(DriveError):
    """Drive refused the token: the user has to choose the files again."""


class _DriveBusy(DriveError):
    """A rate limit or server error; status_code is what retry.retryable reads."""

    def __init__(self, status_code: int) -> None:
        """Keep the status that made the call worth retrying."""
        super().__init__(prompts.DRIVE_UNAVAILABLE)
        self.status_code = status_code


async def fetch_drive_file(
    file_id: str, token: str, settings: Settings,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[str, bytes]:
    """Return (filename, bytes) of one Drive file. Raises DriveError with a reason."""
    async with httpx.AsyncClient(
        timeout=settings.drive_timeout_s, transport=transport, trust_env=False,
        headers={"Authorization": f"Bearer {token}"},
    ) as client:
        meta = await _describe(client, file_id, settings)
        name, path, params = _download_request(meta, file_id)
        data = await _get(client, path, params, settings)
    logger.info("drive_file_fetched", bytes=len(data))
    return name, data


async def _describe(
    client: httpx.AsyncClient, file_id: str, settings: Settings
) -> models.DriveFile:
    """Read the file's name and type."""
    params = {"fields": "name,mimeType", "supportsAllDrives": "true"}
    body = await _get(client, f"{FILES_URL}/{file_id}", params, settings)
    try:
        return models.DriveFile.model_validate_json(body)
    except ValidationError as error:
        raise DriveError(prompts.DRIVE_UNAVAILABLE) from error


def _download_request(meta: models.DriveFile, file_id: str) -> tuple[str, str, dict[str, str]]:
    """Return the filename to store and the URL and parameters that give the file's bytes."""
    name = PurePosixPath(meta.name.replace("\\", "/")).name
    url = f"{FILES_URL}/{file_id}"
    if not meta.mime_type.startswith(DRIVE_GOOGLE_PREFIX):
        return name, url, {"alt": "media", "supportsAllDrives": "true"}
    if meta.mime_type not in DRIVE_EXPORTS:
        raise DriveError(prompts.DRIVE_UNSUPPORTED)
    export_type, suffix = DRIVE_EXPORTS[meta.mime_type]
    if not name.lower().endswith(suffix):
        name = f"{name}{suffix}"
    return name, f"{url}/export", {"mimeType": export_type}


async def _get(
    client: httpx.AsyncClient, url: str, params: dict[str, str], settings: Settings
) -> bytes:
    """GET with retries; a call that still fails is reported as Drive not answering."""

    async def attempt() -> bytes:
        """One bounded call."""
        async with asyncio.timeout(settings.drive_timeout_s):
            return await _get_once(client, url, params, settings)

    try:
        return await awith_backoff(
            attempt, settings.drive_max_attempts, settings.drive_retry_base_s
        )
    except (_DriveBusy, httpx.HTTPError, TimeoutError) as error:
        logger.warning("drive_unavailable", error=type(error).__name__)
        raise DriveError(prompts.DRIVE_UNAVAILABLE) from error


async def _get_once(
    client: httpx.AsyncClient, url: str, params: dict[str, str], settings: Settings
) -> bytes:
    """Send one GET and read the body up to the upload size limit."""
    async with client.stream("GET", url, params=params) as response:
        if response.status_code != 200:
            await response.aread()
            await _refuse(response, settings)
        data = bytearray()
        async for chunk in response.aiter_bytes():
            data.extend(chunk)
            if len(data) > settings.max_upload_bytes:
                limit_mb = settings.max_upload_bytes // (1024 * 1024)
                raise DriveError(prompts.DRIVE_TOO_LARGE.format(limit_mb=limit_mb))
    return bytes(data)


async def _refuse(response: httpx.Response, settings: Settings) -> None:
    """Raise the error for a reply that is not the file, waiting out a named Retry-After."""
    status, reason = response.status_code, _reason(response)
    if status == 401:
        raise DriveAuthError(prompts.DRIVE_SIGN_IN_AGAIN)
    if reason == "exportSizeLimitExceeded":
        raise DriveError(prompts.DRIVE_TOO_BIG_TO_EXPORT)
    if status == 429 or reason in RATE_LIMIT_REASONS:
        await _wait_as_told(response, settings)
        raise _DriveBusy(429)
    if status >= 500:
        raise _DriveBusy(status)
    if status in (403, 404):
        raise DriveError(prompts.DRIVE_NOT_FOUND)
    raise DriveError(prompts.DRIVE_UNAVAILABLE)


async def _wait_as_told(response: httpx.Response, settings: Settings) -> None:
    """Wait the reply's Retry-After seconds when it is short enough."""
    value = response.headers.get("retry-after", "")
    if value.isdigit() and int(value) <= settings.drive_retry_after_max_s:
        await asyncio.sleep(float(value))


def _reason(response: httpx.Response) -> str:
    """Return Drive's error reason, or "" when the reply does not give one."""
    try:
        return response.json()["error"]["errors"][0]["reason"]
    except (ValueError, KeyError, IndexError, TypeError):
        return ""
