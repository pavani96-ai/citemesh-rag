"""Check the papers registry against the collection's real documents (owner, 2026-12-11).

Discovery and the ingest_paper tool both call this before they decide what a collection holds, so
a paper whose RAG document was deleted stops counting as held. The same document list shows the
papers that were uploaded without the registry: a file named by its arXiv ID is held too.
"""

from dataclasses import dataclass
from uuid import UUID

from agents.exceptions import RagError, WorkerError
from agents.llm import prompts
from agents.papers.arxiv.models import ArxivPaper
from agents.retrieval.models import DocumentOut
from agents.workers import contracts
from agents.workers.runtime import Caller
from app.observability.logs import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class Reconciled:
    """What one check found: the tool calls spent, and the arXiv papers among the documents."""

    tool_calls: int = 0
    # (arxiv_id, version); the version is None when the file name has none.
    documents: frozenset[tuple[str, int | None]] = frozenset()

    def holds(self, paper: ArxivPaper) -> bool:
        """True when a document of the collection is named after this paper."""
        names = {(paper.arxiv_id, paper.version), (paper.arxiv_id, None)}
        return bool(names & self.documents)


def named_papers(documents: list[DocumentOut]) -> frozenset[tuple[str, int | None]]:
    """Return the arXiv papers the file names show; a failed document is not held."""
    matches = [
        prompts.ARXIV_FILENAME.match(document.filename)
        for document in documents if document.status != "failed"
    ]
    return frozenset(
        (match[1], int(match[2]) if match[2] else None) for match in matches if match
    )


async def reconcile_collection(
    peers: Caller, budget: contracts.Budget, collection_id: UUID
) -> Reconciled:
    """Mark registry papers whose RAG document was deleted, and read what the documents hold.

    If the document list cannot be read the registry is left as it is: a paper deleted in the RAG
    then still counts as held until the next check.
    """
    budget = budget.after(1, 0.0)
    try:
        listed = await peers.call(
            contracts.LIST_PAPERS, contracts.ListTask(budget=budget, collection_id=collection_id)
        )
        ids = [document.document_id for document in listed.documents]
        await peers.call(
            contracts.RECONCILE_PAPERS,
            contracts.ReconcileTask(
                budget=budget.after(1, 0.0), collection_id=collection_id, document_ids=ids
            ),
        )
    except (RagError, WorkerError) as exc:
        logger.warning("reconcile_failed", error=type(exc).__name__)
        return Reconciled()
    return Reconciled(tool_calls=2, documents=named_papers(listed.documents))
