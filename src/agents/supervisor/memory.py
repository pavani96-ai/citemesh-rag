"""The summary of older conversation turns, made while the question is answered (owner,
2026-12-12).

The turns to fold are all from earlier questions, so the summary does not need the answer being
written. It runs as a task beside the graph: as a graph step it would make the search wait for it
(LangGraph runs parallel steps in rounds), and as the last step it kept the user waiting.
"""

import asyncio
from collections.abc import Coroutine

from langgraph.config import get_config

from agents.supervisor.state import MeshState, Turn
from agents.workers import contracts

# The run's configurable key that carries its EarlySummary to the nodes.
CONFIG_KEY = "early_summary"


class EarlySummary:
    """One run's summary task: started by an early node, collected by `remember`."""

    def __init__(self) -> None:
        """Start with no task."""
        self._task: asyncio.Task[contracts.SummarizeReport] | None = None

    def start(self, summary: Coroutine[None, None, contracts.SummarizeReport]) -> None:
        """Run the summary call beside the graph."""
        self._task = asyncio.create_task(summary)

    def started(self) -> asyncio.Task[contracts.SummarizeReport] | None:
        """Return the running or finished task, or None when the run started none."""
        return self._task

    def close(self) -> None:
        """Cancel a summary nothing will collect; read the error of one that already failed."""
        if self._task is None:
            return
        if not self._task.done():
            self._task.cancel()
        elif not self._task.cancelled():
            self._task.exception()


def early_summary() -> EarlySummary | None:
    """Return the current run's EarlySummary (None for a graph run started without one)."""
    return get_config().get("configurable", {}).get(CONFIG_KEY)


def older_turns(state: MeshState, keep: int) -> list[Turn]:
    """Return the earlier turns that will no longer fit once this question's turn is added."""
    history = state.get("history", [])
    if keep == 0:
        return []
    return history[:max(len(history) + 1 - keep, 0)]
