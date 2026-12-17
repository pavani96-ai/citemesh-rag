"""Redis down when a job is queued: the job is kept and sent again, nothing is left stuck."""

import socket
import sys
import time
from contextlib import nullcontext
from uuid import uuid4

import pytest
from fastapi import HTTPException
from kombu.exceptions import OperationalError

from app.api import embedding_change
from app.config.settings import get_settings
from app.db import embedding_profile, jobs
from app.workers import ingest, tasks
from app.workers.celery_app import celery_app, create_celery
from tests.async_fakes import aresult

pytestmark = pytest.mark.anyio


class FakeTask:
    """Stands in for a Celery task: records sends, or fails as an unreachable broker does."""

    def __init__(self, down: bool = False) -> None:
        """Start with no sends."""
        self.down, self.sent = down, []

    def delay(self, *args: str) -> None:
        """Record the send, or raise what kombu raises when Redis is unreachable."""
        if self.down:
            raise OperationalError("broker down")
        self.sent.append(args)


async def test_upload_is_kept_when_the_queue_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """The document stays queued and unmarked, so the worker's resend picks it up."""
    marked: list[str] = []
    monkeypatch.setattr(ingest, "index_document_task", FakeTask(down=True))
    monkeypatch.setattr(jobs, "mark_published", aresult(lambda db, job_id: marked.append(job_id)))
    monkeypatch.setattr(jobs, "reset_for_retry", aresult(lambda db, cid, candidate: "j2"))
    candidate = jobs.RetryCandidate("d1", "w1", "a.pdf", "hash", "key", "failed")
    result = await ingest.requeue_document(None, uuid4(), candidate)
    assert result is not None and result.status == "queued"
    assert marked == []


def _pending(count: int) -> list[jobs.PendingJob]:
    """Return queued jobs whose message never reached the queue."""
    return [jobs.PendingJob(f"j{n}", f"d{n}", "c", "w", "a.pdf", "key") for n in range(count)]


@pytest.mark.parametrize("down", [False, True])
def test_resend_marks_only_what_was_sent(monkeypatch: pytest.MonkeyPatch, down: bool) -> None:
    """Every unsent job is sent and marked; while the queue is down nothing is marked."""
    marked: list[str] = []
    task = FakeTask(down=down)
    monkeypatch.setattr(tasks, "connect_db", lambda url: nullcontext(None))
    monkeypatch.setattr(jobs, "unpublished_index_jobs", lambda db, grace, limit: _pending(2))
    monkeypatch.setattr(jobs, "mark_published_sync", lambda db, job_id: marked.append(job_id))
    monkeypatch.setattr(tasks, "index_document_task", task)
    assert tasks.publish_outbox_task() == (0 if down else 2)
    assert marked == ([] if down else ["j0", "j1"])
    assert [args[0] for args in task.sent] == marked


def test_queue_settings_fail_fast_and_schedule_the_resend() -> None:
    """A send never waits on a result backend, and beat runs the resend."""
    conf = celery_app.conf
    assert conf.task_ignore_result and not conf.result_backend
    timeout = get_settings().queue_connect_timeout_s
    assert conf.broker_transport_options["socket_connect_timeout"] == timeout
    assert conf.beat_schedule["publish-outbox"]["task"] == tasks.publish_outbox_task.name


async def test_rebuild_that_cannot_be_queued_is_not_left_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed send answers 503 and frees the collection at once, not after the stale limit."""
    failed: list[object] = []
    collection_id = uuid4()
    monkeypatch.setattr(embedding_change, "migrate_embeddings_task", FakeTask(down=True))
    monkeypatch.setattr(embedding_change, "list_documents", aresult(lambda db, cid: []))
    monkeypatch.setattr(embedding_profile, "collection_profile_id", aresult(lambda db, c: "old"))
    monkeypatch.setattr(embedding_profile, "start_migration", aresult(lambda db, c, t: True))
    monkeypatch.setattr(
        embedding_profile, "mark_failed_async", aresult(lambda db, c: failed.append(c)),
    )
    settings = get_settings()
    with pytest.raises(HTTPException) as caught:
        await embedding_change.change_embedding_profile(None, settings, collection_id, "default")
    assert caught.value.status_code == 503
    assert failed == [collection_id]


def test_a_queue_that_never_replies_does_not_hang_the_send(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hung Redis accepts the connection and says nothing: the send must give up."""
    server = socket.create_server(("127.0.0.1", 0))  # never accepted: connects, never answers
    url = f"redis://127.0.0.1:{server.getsockname()[1]}/0"
    settings = get_settings().model_copy(
        update={"redis_url": url, "queue_connect_timeout_s": 0.2, "queue_socket_timeout_s": 0.2}
    )
    monkeypatch.setattr(sys.modules[create_celery.__module__], "get_settings", lambda: settings)
    app = create_celery()
    started = time.monotonic()
    with pytest.raises(OperationalError):
        app.send_task("ingestion.index_document")
    assert time.monotonic() - started < 5
    server.close()


async def test_one_failed_send_stops_the_rest_of_the_request_from_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hung Redis costs one timeout per request, not one per file; the resend takes the rest."""
    task = FakeTask(down=True)
    tried: list[str] = []
    monkeypatch.setattr(task, "delay", lambda *args: (tried.append(args[0]), _down()))
    monkeypatch.setattr(ingest, "index_document_task", task)
    marked: list[str] = []
    monkeypatch.setattr(jobs, "mark_published", aresult(lambda db, job_id: marked.append(job_id)))
    for number in range(3):
        monkeypatch.setattr(jobs, "reset_for_retry", aresult(lambda db, c, x, n=number: f"j{n}"))
        candidate = jobs.RetryCandidate("d1", "w1", "a.pdf", "hash", "key", "failed")
        await ingest.requeue_document(None, uuid4(), candidate)
    assert tried == ["j0"] and marked == []


def _down() -> None:
    """Raise what kombu raises when Redis is unreachable."""
    raise OperationalError("broker down")
