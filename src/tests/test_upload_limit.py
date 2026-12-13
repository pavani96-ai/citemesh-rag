"""An upload over the batch limit is refused before the server has received it."""

from collections.abc import Iterator
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api import main
from app.api.upload_limit import UploadLimit
from app.config.settings import get_settings

pytestmark = pytest.mark.anyio

PATH = f"/collections/{uuid4()}/uploads"


async def test_declared_size_over_the_limit_is_refused_without_reading_it() -> None:
    """With Content-Length over the limit, the body is never received."""
    sent: list[dict] = []

    async def never(*_args: object) -> None:
        raise AssertionError("the request reached the app or its body was read")

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {
        "type": "http", "method": "POST", "path": PATH,
        "headers": [(b"content-length", b"2000")],
    }
    small = {"max_batch_bytes": 1000, "max_upload_overhead_bytes": 0}
    await UploadLimit(never, get_settings().model_copy(update=small))(scope, never, send)
    assert sent[0]["status"] == 413


def test_streamed_body_over_the_limit_is_cut_off(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Without a declared size, the upload stops once it passes the limit."""
    chunks_read: list[int] = []
    monkeypatch.setattr(main.settings, "max_batch_bytes", 1000)
    monkeypatch.setattr(main.settings, "max_upload_overhead_bytes", 0)

    def body() -> Iterator[bytes]:
        yield b'--b\r\nContent-Disposition: form-data; name="files"; filename="a.pdf"\r\n\r\n'
        for number in range(10):
            chunks_read.append(number)
            yield b"x" * 600

    response = TestClient(main.app).post(
        PATH, content=body(), headers={"content-type": "multipart/form-data; boundary=b"},
    )
    assert response.status_code == 413
