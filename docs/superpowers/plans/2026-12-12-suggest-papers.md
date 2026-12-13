# Suggest Papers, Add Only What the User Picks: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A question never changes a collection by itself: QueryMesh lists the arXiv papers it found, and only the ones the user picks are queued.

**Architecture:** Discovery stops queueing and returns the papers it found. The answer carries them as `suggested_papers`. A new gateway route, `POST /papers/add`, queues the picked IDs through the existing `ingest_paper` skill, after checking that the caller may edit a research collection. The web pages show a checklist under the answer.

**Tech Stack:** FastAPI, LangGraph, Pydantic, PostgreSQL (`agents.papers`), Next.js, `node --test`.

**Spec:** this document. It replaces the owner's 2026-12-10 rule (queue automatically); the owner asked for the change on 2026-12-12 after eval row M07 queued 5 unwanted papers.

## Global Constraints

- Branch `feature/querymesh-merge`. Commit only when the owner asks, so no task has a commit step.
- Every function has a docstring; lines at most 100 characters; do not run `ruff format`.
- No user text or paper titles in logs; log counts and outcomes only.
- `ARXIV_CATEGORIES`, `AGENT_MAX_NEW_PAPERS` (5), `AGENT_MAX_QUEUED_PER_DAY` (20) and `AGENT_MAX_PAPERS_PER_COLLECTION` (200) apply unchanged. `AGENT_MAX_DISCOVERIES=0` still turns discovery off.
- arXiv text never reaches a model prompt.
- Replaced code is deleted, with its tests and docs.
- Run tests with `make check`. Tests call no real service.
- The loop's answers change, so the agent eval runs before merge (skill `agent-eval`).

## Review Focus

- The user adds a paper twice, or adds one already held: the outcome is `already_held` and nothing is queued twice (Task 2).
- A reader (no edit role) calls `/papers/add`: 403, no arXiv call, nothing queued (Task 2).
- The daily cap runs out part way through the list: the rest are `cap_reached` (Task 2).
- arXiv fails for one ID: that one is `lookup_failed`, the others still run (Task 2).
- A run saved in the browser before this change has no `suggested_papers`: the page shows no checklist and does not crash (Task 3).

---

### Task 1: Discovery suggests instead of queueing

**Files:**
- Modify: `src/agents/workers/contracts/discovery.py`, `contracts/grader.py`, `contracts/ingestion.py`, `contracts/__init__.py`
- Modify: `src/agents/workers/services/discovery.py`, `services/grader.py`, `services/ingestion.py`
- Modify: `src/agents/supervisor/state.py`, `supervisor/research.py`, `src/agents/llm/prompts.py`
- Modify: `src/agents/interfaces/gateway.py` (`done_payload`), `interfaces/cli.py`, `evaluation/eval_cli.py`, `evaluation/live_cli.py`
- Test: `src/tests/test_agent_discovery.py`, `test_agent_workers.py`, `test_agent_gateway.py`, `test_agent_live.py`

**Interfaces:**
- Produces, in `supervisor/state.py`:

```python
class SuggestedPaper(BaseModel):
    """One arXiv paper a run found and did not add."""

    model_config = ConfigDict(frozen=True)

    arxiv_id: str  # with its version, e.g. 2411.00002v1
    title: str
    url: str       # https://arxiv.org/abs/<arxiv_id>
```

- `CitedAnswer.suggested_papers: list[SuggestedPaper] = []` replaces `pending_papers`.
- `FindReport.suggested: list[SuggestedPaper]`, `GradeReport.suggested`, and `MeshState["suggested_papers"]` replace the `queued_papers` / `pending_papers` fields.
- `limited_by` stays `"papers"`.

- [ ] **Step 1: Write the failing tests** (change the existing discovery tests; same fakes)

```python
assert registry.queued == []
assert [p.arxiv_id for p in done.answer.suggested_papers] == ["2411.00002v1"]
assert done.answer.suggested_papers[0].url == "https://arxiv.org/abs/2411.00002v1"
assert done.answer.limited_by == "papers"
assert "Nothing was added" in done.answer.text
```

Move `test_discover_queues_nothing_past_the_collections_paper_cap` to the `ingest_paper` path, where the cap
now applies. In `test_agent_workers.py`, the A2A hops are now `discovery.find_papers` and `retrieval.list_papers`; `ingestion.queue_papers` is gone.

- [ ] **Step 2: Run `make check`.** Expected: these tests fail (`suggested_papers` does not exist).

- [ ] **Step 3: Implement.** In `DiscoveryWorker.find`, keep the search, the registry filter and the `AGENT_MAX_NEW_PAPERS` slice; return the slice as `suggested` and delete the `QUEUE_PAPERS` call. Delete `QueueTask`, `QueueReport`, `QUEUE_PAPERS` and `IngestionWorker.queue` (nothing else calls them). Replace the `paper_label` helper with one that builds a `SuggestedPaper`. New text in `prompts.py`:

```python
PAPERS_SUGGESTED_PARTIAL = (
    "{answer}\n\nThis answer is incomplete. These arXiv papers may cover what is missing:\n"
    "{papers}\nNothing was added. Pick the ones you want added."
)
PAPERS_SUGGESTED = (
    "The answer to this question is not in the passages of this collection. These arXiv papers "
    "may cover it:\n{papers}\nNothing was added. Pick the ones you want added."
)
DISCOVERED = "Found {added} new {noun} on arXiv"
```

An answer with suggestions is not cached, as a pending answer is not today.

- [ ] **Step 4: Run `make check`.** Expected: all pass.

---

### Task 2: `POST /papers/add` queues the picked papers

**Files:**
- Modify: `src/app/schema/models.py` (`CollectionOut`), `src/app/api/routes.py` (`get_one_collection`, `set_research`)
- Modify: `src/agents/retrieval/models.py`, `workers/contracts/retrieval.py`, `workers/services/retrieval.py`
- Modify: `src/agents/interfaces/gateway.py`, `interfaces/schemas.py`
- Test: `src/tests/test_authorization.py`, `test_agent_gateway.py`, `test_agent_rag_contract.py`

**Interfaces:**
- `CollectionOut.can_edit: bool = False`: true when the caller's role is in `WRITE_ROLES`. `authorize_collection` returns the workspace ID, not the role, so read the role with `collection_membership`.
- `CollectionReport.can_edit: bool`, mirrored in `agents/retrieval/models.py`.
- In `interfaces/schemas.py`:

```python
class AddPapersRequest(BaseModel):
    """Body of POST /papers/add: the suggested papers the user picked."""

    model_config = ConfigDict(extra="forbid")

    collection_id: UUID
    arxiv_ids: list[Annotated[str, Field(pattern=ARXIV_REF_PATTERN)]] = Field(
        min_length=1, max_length=5
    )
```

- Response: `{"results": [{"arxiv_id": str, "outcome": str}]}`, outcome one of `queued`, `already_held`, `not_found`, `out_of_scope`, `cap_reached`, `lookup_failed`.

- [ ] **Step 1: Write the failing tests**

```python
async def test_collection_says_whether_the_caller_may_edit(monkeypatch): ...  # test_authorization
    assert reader["can_edit"] is False and editor["can_edit"] is True

async def test_adding_picked_papers_queues_only_those(agent_settings): ...
    assert response.json() == {"results": [{"arxiv_id": "2411.00002v1", "outcome": "queued"}]}
    assert [p.arxiv_id for p in registry.queued] == ["2411.00002"]

async def test_a_reader_cannot_add_papers(agent_settings): ...
    assert response.status_code == 403 and registry.queued == [] and arxiv.lookups == []

async def test_adding_to_a_non_research_collection_is_refused(agent_settings): ...
    assert response.status_code == 403 and registry.queued == []

async def test_one_bad_paper_does_not_stop_the_rest(agent_settings): ...
    assert [r["outcome"] for r in results] == ["lookup_failed", "queued"]

async def test_the_daily_cap_stops_the_rest(agent_settings):  # AGENT_MAX_QUEUED_PER_DAY=1
    assert [r["outcome"] for r in results] == ["queued", "cap_reached"]

async def test_adding_twice_queues_once(agent_settings): ...
    assert second["results"][0]["outcome"] == "already_held" and len(registry.queued) == 1

async def test_add_papers_needs_a_token_when_sign_in_is_required(agent_settings): ...
    assert response.status_code == 401
```

- [ ] **Step 2: Run `make check`.** Expected: 404 for the new route.

- [ ] **Step 3: Implement** `add_papers(mesh: Caller, body: AddPapersRequest, settings: Settings) -> list[dict[str, str]]` and the route. Use `caller_token` and `user_token_scope` as `/query/stream` does. Check `research` and `can_edit` first (403). Call `contracts.INGEST_PAPER` once per ID, in order, with `Budget(tool_calls_left=5, cost_left_usd=settings.agent_max_cost_usd)`; a `WorkerError` for one ID is `lookup_failed`. A RAG 401 or 403 keeps its status and fixed text. Log `papers_add_finished` with a count per outcome.

arXiv allows one request every 3 seconds, so 5 papers take about 15 seconds.

- [ ] **Step 4: Run `make check`.** Expected: all pass.

---

### Task 3: The checklist in the web app

**Files:**
- Modify: `apps/web/lib/research-stream.ts`, `apps/web/app/research/page.tsx`, `apps/web/app/ask/page.tsx`, `apps/web/app/globals.css`
- Create: `apps/web/app/components/suggested-papers.tsx`
- Test: `apps/web/tests/research-stream.test.ts`

**Interfaces:**
- Consumes: `done.suggested_papers` and `POST /papers/add` from Tasks 1 and 2.
- Produces: `ResearchDone.suggested_papers?: SuggestedPaper[]`; `addPapers(base: string, body: {collection_id: string; arxiv_ids: string[]}): Promise<AddResult[]>`; `suggestions(done: ResearchDone): SuggestedPaper[]`; `addOutcomeNote(outcome: string): string`; `<SuggestedPapers base collectionId papers />`.

- [ ] **Step 1: Write the failing tests**

```ts
assert.deepEqual(suggestions({ ...done, suggested_papers: undefined }), []);
assert.equal(addOutcomeNote("queued"), "Queued. It is searchable in a few minutes.");
assert.equal(addOutcomeNote("already_held"), "Already in this collection.");
assert.equal(addOutcomeNote("cap_reached"), "Today's limit is reached. Try again tomorrow.");
assert.equal(addOutcomeNote("lookup_failed"), "arXiv did not answer. Try again.");
assert.equal(addOutcomeNote("not_found"), "arXiv has no such paper.");
assert.equal(addOutcomeNote("out_of_scope"), "Outside this service's subject areas.");
assert.equal(limitNote("papers"), "Some of the answer may be in papers you have not added.");
```

- [ ] **Step 2: Run `make check`.** Expected: the new tests fail.

- [ ] **Step 3: Implement.** The component lists each paper with an unticked checkbox and a link to its arXiv page, and one button, "Add selected papers", disabled while nothing is ticked or a request runs. It shows the outcome beside each paper and any request error with `role="alert"`. Both pages render it under the Query Mesh answer. Change the documents panel note on the research page to "Query Mesh suggests arXiv papers; only the ones you pick are added to this collection, which Custom RAG shares."

- [ ] **Step 4: Run `make check`.** Expected: all pass, including the type check and build.

---

### Task 4: Docs, question set, and a real check

**Files:**
- Modify: `docs/architecture.md` ("Discovery in the loop", "Who calls whom", gateway routes), `docs/design-research-ui.md`, `CLAUDE.md` (gateway route list), `CHANGELOG.md`, `evals/agent/questions.json` (only if a `missing_paper` row expects queueing; in its own commit when committing)

- [ ] **Step 1: Update the docs** to say questions queue nothing, and describe `POST /papers/add` and its outcomes.
- [ ] **Step 2: Rebuild** the gateway, workers and API with the temporary overrides in use for this eval. Keep `arxiv-daily` off.
- [ ] **Step 3: Ask one `missing_paper` question** through the gateway. Expected: suggestions listed, 0 new rows in `agents.papers`. Cost about ₹2.
- [ ] **Step 4: Add one suggested paper** in the web page, then start `arxiv-daily`. Expected: one row goes `queued` → `ingested`. Ask again; the answer cites it.
