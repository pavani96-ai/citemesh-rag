"""The synthesizer worker: write the cited answer, reject a citation that is not a passage, and
refuse an answer the RAG would refuse (app.guardrails: leak check and answer rail)."""

from agents.exceptions import CitationError, ModelOutputError
from agents.llm.client import AgentLlm
from agents.llm.synthesis import citation_problems, write_answer
from agents.workers import contracts
from agents.workers.runtime import BoundSkill
from app.config.settings import Settings
from app.guardrails.rails import answer_refused
from app.utils.answer_stream import delta_sink


class SynthesizerWorker:
    """The answer model, and the check that an answer cites only passages it was given."""

    def __init__(self, llm: AgentLlm, settings: Settings) -> None:
        """Keep the answer model and the settings."""
        self._llm = llm
        self._settings = settings

    def skills(self) -> list[BoundSkill]:
        """Return the skills this worker serves."""
        return [
            BoundSkill(contracts.WRITE, self.write),
            BoundSkill(contracts.CHECK_CITATIONS, self.check),
        ]

    async def write(self, task: contracts.WriteTask) -> contracts.WriteReport:
        """Write the answer; a bad citation, an unusable reply, or a refused answer is an
        outcome, not an error."""
        try:
            answer, cost = await write_answer(
                self._llm, task.question, task.passages, task.missing, self._settings,
                delta_sink(),
            )
        except CitationError as exc:
            return contracts.WriteReport(outcome="citation_rejected", cost_usd=exc.cost_usd)
        except ModelOutputError as exc:
            return contracts.WriteReport(outcome="unusable", cost_usd=exc.cost_usd)
        if await answer_refused(self._settings, task.question, answer.text, "hybrid"):
            return contracts.WriteReport(outcome="refused", cost_usd=cost)
        return contracts.WriteReport(outcome="answered", answer=answer, cost_usd=cost)

    async def check(self, task: contracts.CheckTask) -> contracts.CheckReport:
        """Check the answer's citations against the passages; no model call, no cost."""
        problems = citation_problems(task.answer, task.passages)
        return contracts.CheckReport(valid=not problems, problems=problems)
