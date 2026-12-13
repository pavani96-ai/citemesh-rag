"""Live question run: row selection, the event stream, follow-ups, and stopping at a problem."""

import asyncio
import json
from pathlib import Path
from uuid import uuid4

import httpx

from agents.evaluation import live_cli

ITEMS = [
    {"id": "F1-1", "kind": "followup", "question": "a", "conversation": "F1",
     "expected_files": ["a.pdf"]},
    {"id": "F1-2", "kind": "followup", "question": "b", "conversation": "F1",
     "expected_files": ["a.pdf"]},
    {"id": "L01", "kind": "lookup", "question": "c", "expected_files": ["a.pdf"]},
]


def reply(filename: str) -> str:
    """One status frame and a `done` frame citing the file."""
    done = {
        "answer": "x [1]", "citations": [{"marker": 1, "filename": filename}],
        "limited_by": None, "trace_id": "t", "conversation_id": "conv",
    }
    return (
        'event: status\ndata: {"step": "search", "next": "write"}\n\n'
        f"event: done\ndata: {json.dumps(done)}\n\n"
    )


def run(tmp_path: Path, answers: list[str]) -> tuple[int, list[dict], list[dict]]:
    """Run the three rows against a fake gateway; return the code, sent bodies, and rows."""
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the body and send the next canned stream."""
        bodies.append(json.loads(request.content))
        return httpx.Response(200, text=answers[len(bodies) - 1])

    async def go() -> int:
        """Run with the fake transport."""
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            return await live_cli.run_rows(client, ITEMS, uuid4(), tmp_path / "r.json", False)

    code = asyncio.run(go())
    return code, bodies, json.loads((tmp_path / "r.json").read_text())["rows"]


def test_follow_up_keeps_its_conversation_and_rows_are_reported(tmp_path: Path) -> None:
    """The second turn sends the first turn's conversation ID; a new question sends none."""
    code, bodies, rows = run(tmp_path, [reply("a.pdf")] * 3)
    assert code == 0 and [r["id"] for r in rows] == ["F1-1", "F1-2", "L01"]
    assert bodies[1]["conversation_id"] == "conv"
    assert "conversation_id" not in bodies[0] and "conversation_id" not in bodies[2]
    assert rows[0]["statuses"] == ["search"] and rows[0]["citations_valid"]


def test_run_stops_at_the_first_problem(tmp_path: Path) -> None:
    """An error event, or an answer citing the wrong paper, ends the run there."""
    code, bodies, rows = run(tmp_path, ['event: error\ndata: {"detail": "down"}\n\n'])
    assert code == 1 and len(bodies) == 1 and rows[0]["error"] == "down"
    code, bodies, _ = run(tmp_path, [reply("b.pdf")])
    assert code == 1 and len(bodies) == 1


def test_half_answers_are_problems() -> None:
    """A limited answer, or a comparison missing one side, stops the run; a refusal row may."""
    item = {"kind": "comparison", "expected_files": ["a.pdf", "b.pdf"]}
    assert live_cli.problem(item, {"limited_by": "answer", "paper_recall": 1.0})
    assert live_cli.problem(item, {"limited_by": None, "paper_recall": 0.5})
    assert live_cli.problem(item, {"limited_by": None, "paper_recall": 1.0}) is None
    assert live_cli.problem({"kind": "vague"}, {"limited_by": "answer"}) is None
    summary = {"kind": "summary", "expected_files": ["a.pdf"]}
    uncited = {"limited_by": None, "paper_recall": 0.0, "cited_files": []}
    assert live_cli.problem(summary, {**uncited, "answer": "## a.pdf\n\nIt says."}) is None
    assert live_cli.problem(summary, {**uncited, "answer": "## b.pdf\n\nIt says."})


def test_selecting_a_follow_up_brings_its_earlier_turns() -> None:
    """A rerun of one turn replays the turns before it; other filters stay exact."""
    assert [r["id"] for r in live_cli.select_rows(ITEMS, "F1-2", None)] == ["F1-1", "F1-2"]
    assert [r["id"] for r in live_cli.select_rows(ITEMS, None, "lookup")] == ["L01"]
