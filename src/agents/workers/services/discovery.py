"""The discovery worker: find papers the collection lacks on arXiv and suggest them.

A small-model call writes the search keywords, arXiv is searched (one request, scoped to
ARXIV_CATEGORIES), papers the registry already holds are dropped, and the rest go back to the
user to pick from; nothing is queued here (owner, 2026-12-12). A failed arXiv search is
logged, not raised: the loop goes on with the passages it has. arXiv text never reaches a model
prompt, so a hostile abstract cannot steer the loop.
"""

from opentelemetry import trace

from agents.exceptions import ArxivError
from agents.llm.client import AgentLlm
from agents.llm.grading import write_arxiv_query
from agents.llm.prompts import CATEGORY_OUT_OF_SCOPE, PAPER_URL
from agents.papers.arxiv.models import ArxivPaper, split_ref
from agents.papers.discovery import Discovery
from agents.papers.registry import not_ingested
from agents.supervisor.state import SuggestedPaper
from agents.workers import contracts
from agents.workers.runtime import BoundSkill, Caller
from agents.workers.services.reconcile import reconcile_collection
from app.config.settings import Settings
from app.observability.logs import get_logger

logger = get_logger(__name__)
tracer = trace.get_tracer(__name__)


def suggestion(paper: ArxivPaper) -> SuggestedPaper:
    """Return what the user sees for a found paper: its ID with version, title, and page."""
    url = PAPER_URL.format(versioned_id=paper.versioned_id)
    return SuggestedPaper(arxiv_id=paper.versioned_id, title=paper.title, url=url)


class DiscoveryWorker:
    """arXiv search plus the registry's list of papers already held."""

    def __init__(
        self, discovery: Discovery, llm: AgentLlm, settings: Settings, peers: Caller
    ) -> None:
        """Keep the arXiv client and registry opener, the keyword model, and the peer caller."""
        self._discovery = discovery
        self._llm = llm
        self._settings = settings
        self._peers = peers

    def skills(self) -> list[BoundSkill]:
        """Return the skills this worker serves."""
        return [
            BoundSkill(contracts.FIND_PAPERS, self.find),
            BoundSkill(contracts.SEARCH_ARXIV, self.search),
            BoundSkill(contracts.GET_PAPER, self.get_paper),
        ]

    async def search(self, task: contracts.SearchArxivTask) -> contracts.SearchArxivReport:
        """Search arXiv for the query inside the configured categories; queue nothing.

        A category outside ARXIV_CATEGORIES is refused with a note (the collection's scope), not
        widened. An arXiv failure is raised: the caller asked for the search itself.
        """
        allowed = list(self._settings.arxiv_categories)
        if task.category is not None and task.category not in allowed:
            return contracts.SearchArxivReport(note=CATEGORY_OUT_OF_SCOPE)
        categories = allowed if task.category is None else [task.category]
        papers = await self._discovery.arxiv.search_papers(
            task.query, categories, task.limit, task.since
        )
        trace.get_current_span().set_attribute("discovery.found", len(papers))
        return contracts.SearchArxivReport(papers=papers)

    async def get_paper(self, task: contracts.GetPaperTask) -> contracts.GetPaperReport:
        """Return one paper's metadata by ID, or no paper when arXiv does not know it."""
        arxiv_id, version = split_ref(task.arxiv_id)
        paper = await self._discovery.arxiv.get_paper(arxiv_id, version)
        return contracts.GetPaperReport(paper=paper)

    async def find(self, task: contracts.FindTask) -> contracts.FindReport:
        """Search arXiv for what is missing and return the new papers; nothing is queued."""
        keywords, cost = await write_arxiv_query(
            self._llm, task.question, task.missing, self._settings
        )
        try:
            found = await self._discovery.arxiv.search_papers(
                keywords, list(self._settings.arxiv_categories),
                self._settings.agent_discovery_candidates,
            )
        except ArxivError as exc:
            logger.warning("discovery_search_failed", error=str(exc))
            return contracts.FindReport(cost_usd=cost)
        checks = await reconcile_collection(self._peers, task.budget, task.collection_id)
        async with await self._discovery.open_registry() as registry:
            new = not_ingested(found, await registry.held(task.collection_id))
        new = [paper for paper in new if not checks.holds(paper)]
        new = new[: self._settings.agent_max_new_papers]
        trace.get_current_span().set_attribute("discovery.found", len(found))
        logger.info("discovery_searched", found=len(found), suggested=len(new))
        return contracts.FindReport(
            found=len(found), suggested=[suggestion(paper) for paper in new], cost_usd=cost,
            tool_calls_used=checks.tool_calls,
        )
