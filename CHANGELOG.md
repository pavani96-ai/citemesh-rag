# Changelog

Read at the start of every session. One line per decision. Full details, measurements, and older history are in [ARCHIVE.md](ARCHIVE.md).

## Current decisions

### Product and design
- **Framework:** stock LlamaIndex for the RAG, LangGraph for QueryMesh and for ordering RAG steps; NeMo Guardrails is the one exception (ingest chunk rail). All models are Gemini on Vertex, thinking `low`.
- **Routing:** one typed TypeSafe call picks `hybrid`, `sql`, `summary`, `multistep`, `off_topic`, or `blocked`; only follow-ups are rewritten. A failed table query, plan, or summary is an error, never a document-search answer.
- **Search store:** Neo4j holds chunks, vectors, keyword index, and graph; PostgreSQL holds the rest and the typed tables. Questions are embedded in `asia-south1` (2026-12-12).
- **Retrieval:** weighted RRF (vector 0.5 + BM25 0.5, graph when weighted), rerank 40, keep 20, neighbors 1, 24k-character cap (16k in Compose).
- **Tables and summaries:** model-written SQL behind a guard and per-collection roles; `SummaryIndex` over every chunk at question time.
- **Ingestion:** layout ingestor reads text layers; Document AI only when `OCR_ENABLED=true`; scanned PDFs are refused.
- **Async:** the request path is async only, with no threads of ours; the worker stays sync.
- **Guard rails:** router injection choice, `/ask` answer rail, leak check on every answer, ingest injection scan.
- **Observability:** `get_logger`, `llm_usage` per model call; Langfuse is opt-in and carries raw text.
- **QueryMesh:** built in this repo, reaches the RAG over HTTP only, on GCP; daily arXiv fetch on Celery beat. It suggests papers and the user adds them (up to 10).

### Added 2026-12-12
- **Document list:** the sorter's `catalog` choice answers any wording, when the question mentions files, papers, pages, titles, or the collection.
- **Failures:** a failed collection list is retried, then shown with a Retry button. With Redis down or hung, uploads stay `queued` and are resent; after one failed send the request skips the rest. Oversized uploads are refused while they arrive.
- **Upgrades:** Next.js 15.5.29, FastAPI 0.168.0, Starlette 1.10, pypdf 6.21.4, python-multipart 0.0.34, mcp 1.30.0, pytest 9.2.0, pip 26.3.1. FastAPI's own telemetry is off. `diskcache` (eval image) has no fixed release.
- **Review fixes:** SQL guard holes closed; agent answers pass the leak check and answer rail; a cut-off Gemini reply never crashes.
- **Speed:** services warm up at start; one Gemini retry layer; clear follow-ups are not rewritten; older turns are summarized beside the answer; written answers stream; agents wait 120 s for the RAG.
- **QueryMesh behavior:** `jev` picks the path; asks which paper is meant when nothing is named; passages are graded by the answer model and kept across rounds; answers may use tables; `regression-checker` runs after each fix.

### Added 2026-12-13
- **Saved QueryMesh conversations:** listed like Chat's, with the step trail, sources, and suggested papers (chat tables, `kind`, migration 0024, saved through the API). Small-model titles for Chat and QueryMesh.
- **Checked in the running app:** a QueryMesh conversation saved, reopened, and took a follow-up. Delete and the new Chat titles were not tried in the browser.
- **Review fixes:** the documents panel keeps action errors and follows a model change; a research stream that stops early is an error; a dead worker's document becomes `failed`; multistep searches are not narrowed to one document; list prices are built in, so costs and the cost cap work.
- **Billing:** the closed Google Cloud billing account was reopened by adding a card; Vertex works again.
- **Agent eval finished (manual):** F3-1 to the end: 38 passed, 2 failed (G02, P03), 1 not scored (P01), 21 skipped (X08-X12, I06-I08, J01-J12, R03). A repeat question came from the cache in 0.2 s at no cost. I01-I05 were refused whole, counted as passes (stricter than the sheet).
- **Table results (owner):** a SQL answer with several rows and columns is now a Markdown table; one row or one column is written as before. Diagrams and figures are still not extracted.
- **Bugs fixed (owner):** a follow-up that stands alone is no longer rewritten (the check is shared with QueryMesh, `app/utils/standalone.py`); a question about every file reads each file's opening instead of searching (router choice `overview`); lookup answers and answers without `[n]` markers list their sources as buttons; small talk "thank you, that helped"; a paper search that finds nothing retries with two words; a long history summary is cut, not refused; table SQL divides by `NULLIF`.
- **Caches (owner):** exact-match answers for `/ask` and a chat's first question (`ANSWER_CACHE_TTL_SECONDS`, 3600), and Gemini explicit prompt caching for whole-document questions (`PROMPT_CACHE_TTL_SECONDS`, 600; 40k characters or more). No semantic cache.
- **Scope (owner):** sign-in is done; no OCR or eval work for now; next is Google Drive import, not SharePoint.
- **Ask page (owner):** earlier questions are one line each, newest first, in a short scrolling list.
- **One rewrite (owner):** `AGENT_MAX_REWRITES` 2 to 1; in 3 of 3 questions the second rewrite kept no new passage. Changed mid-eval: rows up to X03 ran with 2.

- **Google Drive import (owner):** pick files in Google's picker (`drive.file` scope), the API downloads them and they are ingested like uploads; re-import to pick up a change, no sync (`POST /collections/{id}/uploads/drive`, `rag/providers/drive.py`). Built and tested with a fake Drive; **not yet run against real Google** (APIs, API key and consent scope still to set up, see `readme.md`).

## Next

1. Google Drive import: enable the APIs and check it in the browser.
2. Images and figures in answers.

## Open items

- Caches: a deleted document's text can stay in Gemini's prompt cache for up to 10 minutes and in Redis answers for up to 1 h (no longer served). An every-file question reads at most 20 files.
- Chat check, "how does The Red House Mystery end": one call took 90 s (first words at 2.4 s; cause not known).
- Not reproduced or not checked in the running app: the history summary cut, the shorter paper search, the lookup answer's sources, and the Sources buttons in the browser.
- Left as it is: a follow-up such as "what is each one about" is still rewritten (harmless now: the router reads every file either way); `annual_statements.csv` has a likely scale error (MDLN net income) and no currency column.
- Latency: a multihop second search adds about 4 s.
- From the 2026-12-13 code review, both only with non-default settings: flagged chunks reach the model through neighbours and summaries (`GUARDRAILS_DOC_ACTION=exclude`); deleting a document during its graph build may leave text in Neo4j (`GRAPH_ENABLED=true`). Smaller: an unused embedding call after a model change, two error messages outside `prompts.py`, a `to_thread` token refresh.
- Not built: cloud deployment (Terraform, GKE, CI), leases and reconciler, Redis turn cache. `CLAUDE.md` lists `infra/terraform/`, which does not exist.
- Not measured: the multihop passage check, the routing eval, graph on vs off, the Gemini client reuse; clean-eval fixes of 2026-12-07 not rerun on their rows.
- Graph multihop p50 16-22 s against a 9.3 s budget.
- Mixed PDFs keep only their text pages; old `:Community` nodes stay in Neo4j until the owner agrees to delete them.
- Sign-in: a user created by sign-in gets no workspace membership; a reader who triggers discovery downloads papers before the RAG refuses.
- `block-destructive.py` allows single-file `rm` (`ALLOW_SINGLE_FILE_DELETE`, owner).
- Image builds can use a PyPI mirror: `make check PIP_INDEX_URL=<url>`.
- Deferred: planner split fix, OCR bake-off, hosted MCP with OAuth, small-collection full-text mode (docs/plan.md).

## Evals

- v4 (`evals/v4/`): `make eval-v4-run` with `V4_PASSES=1`, `--no-judge`, hand-graded. Last full run 2026-12-11: about 150/155.
- Golden SQL: `make eval-sql` (23/29 last run). RAGAS context scores: `make eval-v4-ragas V4_RUN=<name>`.
- QueryMesh: milestone 3 accepted 2026-12-10 (loop 0.775 pass rate over 40 questions).
