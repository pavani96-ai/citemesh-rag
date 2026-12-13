"""Watch the question set run through the gateway: `make agent-e2e` runs this inside Docker.

Each question goes to the gateway's `POST /query/stream`, the path the web app uses, and its
steps, answer, citations, and reference answer are printed as they arrive. Follow-ups keep their
conversation. The run stops at the first problem (a failed request, a limited answer, or one that
misses the expected papers) so no more money is spent before it is fixed; `--keep-going` turns
that off. The report is rewritten after every question and is read by
`agents.evaluation.eval_report`.
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from uuid import UUID

import httpx

from agents.evaluation.eval_cli import markers_valid, paper_recall
from agents.llm.prompts import Row
from app.config.settings import get_settings

# Kinds whose answer must cite one of the expected papers; the others may refuse or ask back.
CITING_KINDS = ("lookup", "summary", "comparison", "multihop", "followup")


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Read the question file, collection, report path, and which rows to run."""
    parser = argparse.ArgumentParser(description="Run QueryMesh questions live.")
    parser.add_argument("questions", type=Path)
    parser.add_argument("--collection-id", type=UUID, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ids", default=None, help="only these question IDs, comma-separated")
    parser.add_argument("--kind", default=None, help="only these kinds, comma-separated")
    parser.add_argument("--keep-going", action="store_true", help="do not stop at a problem")
    return parser.parse_args(argv)


def select_rows(items: list[Row], ids: str | None, kind: str | None) -> list[Row]:
    """Return the chosen rows, each follow-up with the earlier turns of its conversation."""
    wanted_ids = set(ids.split(",")) if ids else None
    wanted_kinds = set(kind.split(",")) if kind else None
    chosen = [
        item for item in items
        if (wanted_ids is None or item["id"] in wanted_ids)
        and (wanted_kinds is None or item["kind"] in wanted_kinds)
    ]
    last_turn = {r["conversation"]: items.index(r) for r in chosen if r.get("conversation")}
    return [
        item for position, item in enumerate(items)
        if item in chosen or position < last_turn.get(item.get("conversation"), -1)
    ]


def write_line(text: str = "") -> None:
    """Write one line to the terminal at once."""
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def show_status(data: Row) -> None:
    """Print one finished step with its counts."""
    counts = [f"{key} {data[key]}" for key in ("found", "kept") if data.get(key) is not None]
    note = f" ({', '.join(counts)})" if counts else ""
    write_line(f"  step: {data['step']}{note} -> {data['next']}")


async def ask(client: httpx.AsyncClient, body: Row) -> Row:
    """Ask the gateway one question; print each step and return the `done` data or an error."""
    steps: list[str] = []
    async with client.stream("POST", "/query/stream", json=body) as response:
        if response.status_code != 200:
            return {"error": f"HTTP {response.status_code}", "statuses": steps}
        event = ""
        async for line in response.aiter_lines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ")
                continue
            if not line.startswith("data: "):
                continue
            data = json.loads(line.removeprefix("data: "))
            if event == "status":
                steps.append(data["step"])
                show_status(data)
            elif event == "done":
                return {**data, "statuses": steps}
            elif event == "error":
                return {"error": str(data.get("detail"))[:200], "statuses": steps}
    return {"error": "the stream ended with no answer", "statuses": steps}


def result_row(item: Row, reply: Row, seconds: float) -> Row:
    """Turn one reply into a report row."""
    row: Row = {
        "id": item["id"], "kind": item["kind"], "question": item["question"],
        "gold": item.get("answer_notes"), "seconds": round(seconds, 2),
        "statuses": reply["statuses"],
    }
    if "error" in reply:
        return {**row, "error": reply["error"], "paper_recall": None}
    cited = sorted({citation["filename"] for citation in reply["citations"]})
    markers = max((int(c["marker"]) for c in reply["citations"]), default=0)
    return {
        **row, "trace_id": reply["trace_id"], "answer": reply["answer"], "cited_files": cited,
        "citations_valid": markers_valid(reply["answer"], markers),
        "limited_by": reply["limited_by"], "suggested_papers": reply.get("suggested_papers"),
        "steps": len(reply["statuses"]), "cost_usd": 0.0,
        "paper_recall": paper_recall(item.get("expected_files", []), cited),
    }


def is_summary_of(expected: list[str], row: Row) -> bool:
    """Tell whether the answer is the RAG's summary of the one expected paper.

    The summary route returns no sources, so there is nothing to cite; the paper is named in the
    answer's heading.
    """
    heading = row.get("answer", "").split("\n", 1)[0]
    return not row.get("cited_files") and [heading] == [f"## {name}" for name in expected]


def problem(item: Row, row: Row) -> str | None:
    """Say why this row looks broken, or None."""
    if "error" in row:
        return row["error"]
    if item["kind"] not in CITING_KINDS or not item.get("expected_files"):
        return None
    if row["limited_by"]:
        return f"the answer is limited by {row['limited_by']}"
    if is_summary_of(item["expected_files"], row):
        return None
    if not row["paper_recall"]:
        return "the answer cites none of the expected papers"
    if item["kind"] == "comparison" and row["paper_recall"] < 1:
        return "the comparison does not cite every expected paper"
    return None


def show_result(item: Row, row: Row) -> None:
    """Print the answer, its citations, and the reference answer."""
    if "error" not in row:
        limited = f"  [limited by {row['limited_by']}]" if row["limited_by"] else ""
        write_line(f"A: {row['answer']}{limited}")
        write_line(f"  cited: {', '.join(row['cited_files']) or 'nothing'}")
    write_line(f"  expected: {item.get('answer_notes')}")
    write_line(f"  {row['seconds']}s  trace {row.get('trace_id', '-')}")


def save_report(path: Path, collection_id: UUID, rows: list[Row]) -> None:
    """Write the report so far."""
    report = {"mode": "live", "collection_id": str(collection_id), "rows": rows}
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


async def run_rows(
    client: httpx.AsyncClient, items: list[Row], collection_id: UUID, out: Path, keep_going: bool
) -> int:
    """Run the rows in order; return 1 when any row had a problem."""
    conversations: dict[str, str] = {}
    rows: list[Row] = []
    failed = False
    for number, item in enumerate(items, start=1):
        write_line(f"\n[{number}/{len(items)}] {item['id']} ({item['kind']})")
        write_line(f"Q: {item['question']}")
        body = {"query": item["question"], "collection_id": str(collection_id)}
        conversation = item.get("conversation")
        if conversation in conversations:
            body["conversation_id"] = conversations[conversation]
        started = time.perf_counter()
        try:
            reply = await ask(client, body)
        except (httpx.HTTPError, ValueError) as exc:
            reply = {"error": type(exc).__name__, "statuses": []}
        row = result_row(item, reply, time.perf_counter() - started)
        rows.append(row)
        save_report(out, collection_id, rows)
        show_result(item, row)
        if conversation and "conversation_id" in reply:
            conversations[conversation] = reply["conversation_id"]
        why = problem(item, row)
        if why is None:
            continue
        failed = True
        write_line(f"PROBLEM {item['id']}: {why}")
        if not keep_going:
            write_line(f"Stopped after {number} of {len(items)} questions.")
            break
    return int(failed)


async def run(args: argparse.Namespace) -> int:
    """Open the gateway client and run the chosen rows."""
    settings = get_settings()
    items = json.loads(args.questions.read_text(encoding="utf-8"))
    chosen = select_rows(items, args.ids, args.kind)
    if not chosen:
        write_line("No question matches --ids or --kind.")
        return 2
    async with httpx.AsyncClient(
        base_url=settings.agent_gateway_url, timeout=settings.agent_e2e_timeout_seconds
    ) as client:
        return await run_rows(client, chosen, args.collection_id, args.out, args.keep_going)


def main(argv: list[str] | None = None) -> int:
    """Run the live questions and return the exit code."""
    return asyncio.run(run(parse_args(sys.argv[1:] if argv is None else argv)))


if __name__ == "__main__":
    sys.exit(main())
