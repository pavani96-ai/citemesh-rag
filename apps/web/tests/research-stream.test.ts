/**
 * Unit tests for the research run's timeline, citations, and event dispatch. Run with `npm test`.
 * No network calls are made.
 */

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  type ResearchStatus,
  addOutcomeNote,
  addPapers,
  answerText,
  citedPassages,
  dispatchResearchEvent,
  draftText,
  nextDraft,
  lastGrade,
  limitNote,
  MAX_STORED_RUNS,
  clearConversation,
  forgetResearchSession,
  loadConversation,
  loadRuns,
  meshChip,
  saveConversation,
  saveRuns,
  suggestions,
  timelineLines,
} from "../lib/research-stream";

const SEARCHED: ResearchStatus = {
  step: "retrieve",
  text: "Searched: 8 passages",
  next: "grade",
  found: 8,
  kept: null,
};
const CHECKED: ResearchStatus = {
  step: "grade",
  text: "Checked: kept 3 of 8",
  next: "synthesize",
  found: 8,
  kept: 3,
};

test("before any event the timeline shows the starting line, working", () => {
  const lines = timelineLines([], true);
  assert.deepEqual(
    lines.map((line) => [line.label, line.state]),
    [["Starting the research run", "working"]],
  );
});

test("each finished step is a done line and the next step is working", () => {
  const lines = timelineLines([SEARCHED, CHECKED], true);
  assert.deepEqual(
    lines.map((line) => [line.label, line.state]),
    [
      ["Searched: 8 passages", "done"],
      ["Checked: kept 3 of 8", "done"],
      ["Writing the answer", "working"],
    ],
  );
});

test("a grade that asks for new papers shows the arXiv step as working", () => {
  const asked: ResearchStatus = { ...CHECKED, next: "discover" };
  const lines = timelineLines([SEARCHED, asked], true);
  assert.equal(lines[lines.length - 1].label, "Looking for new papers on arXiv");
  assert.equal(lines[lines.length - 1].state, "working");
});

test("a finished run has only done lines, with unique keys", () => {
  const lines = timelineLines([SEARCHED, CHECKED], false);
  assert.ok(lines.every((line) => line.state === "done"));
  assert.equal(new Set(lines.map((line) => line.key)).size, lines.length);
});

test("citations become the chat's cited passages with their text", () => {
  const cited = citedPassages({
    answer: "A [1].",
    limited_by: null,
    trace_id: "t",
    citations: [
      {
        marker: 1,
        chunk_id: "c1",
        document_id: "d1",
        filename: "raptor.pdf",
        page: 7,
        text: "RAPTOR builds a tree.",
      },
    ],
  });
  assert.equal(cited[0].source_id, 1);
  assert.equal(cited[0].passage.filename, "raptor.pdf");
  assert.equal(cited[0].passage.text, "RAPTOR builds a tree.");
});

test("a cap shows a note; a finished run shows none", () => {
  assert.equal(limitNote(null), null);
  assert.match(limitNote("rewrites") ?? "", /rewrite limit/);
  assert.match(limitNote("steps") ?? "", /steps limit/);
  assert.equal(limitNote("blocked"), null);
  assert.equal(limitNote("not_research"), null);
  assert.equal(limitNote("unclear"), null);
  assert.match(limitNote("papers") ?? "", /papers you have not added/);
});

test("the draft grows word by word and a discard empties it", () => {
  assert.equal(nextDraft(nextDraft("", "Self-RAG "), "critiques."), "Self-RAG critiques.");
  assert.equal(nextDraft("Self-RAG", null), "");
});

test("the draft is shown without citation numbers, even one still arriving", () => {
  assert.equal(draftText("A claim [2]. Another [1, 3]."), "A claim. Another.");
  assert.equal(draftText("A claim [1"), "A claim");
  assert.equal(draftText("A claim ["), "A claim");
});

test("delta goes to its handler and an early answer is handled as the answer", () => {
  const seen: (string | null)[] = [];
  const handlers = {
    onStatus: () => undefined,
    onDelta: (text: string | null) => seen.push(text),
    onDone: () => seen.push("done"),
  };
  dispatchResearchEvent({ event: "delta", data: { text: "Hi" } }, handlers);
  dispatchResearchEvent({ event: "delta", data: { text: null } }, handlers);
  dispatchResearchEvent({ event: "answer", data: {} }, handlers);
  assert.deepEqual(seen, ["Hi", null, "done"]);
});

test("status and done go to their handlers; an error event throws its message", () => {
  const seen: string[] = [];
  const handlers = {
    onStatus: (status: ResearchStatus) => seen.push(status.step),
    onDone: () => seen.push("done"),
    onDelta: () => seen.push("delta"),
  };
  dispatchResearchEvent({ event: "status", data: { ...SEARCHED } }, handlers);
  dispatchResearchEvent({ event: "done", data: {} }, handlers);
  assert.deepEqual(seen, ["retrieve", "done"]);
  assert.throws(
    () => dispatchResearchEvent({ event: "error", data: { detail: "RAG search failed." } }, handlers),
    /RAG search failed\./,
  );
});

test("the last grade is the latest status that has both counts", () => {
  assert.equal(lastGrade([SEARCHED]), null);
  assert.deepEqual(lastGrade([SEARCHED, CHECKED, SEARCHED]), { found: 8, kept: 3 });
});

test("a timeline line carries its counts for the tally", () => {
  const [searched, checked] = timelineLines([SEARCHED, CHECKED], false);
  assert.deepEqual([searched.found, searched.kept], [8, null]);
  assert.deepEqual([checked.found, checked.kept], [8, 3]);
});

test("the Mesh chip says none cited when the grader kept passages but the answer cites none", () => {
  assert.equal(meshChip(null, 0), "Done");
  assert.equal(meshChip({ found: 46, kept: 46 }, 0), "Kept 46 of 46 · none cited");
  assert.equal(meshChip({ found: 8, kept: 3 }, 2), "Kept 3 of 8");
});

test("a collection's conversation ID is kept across the sign-in screen, and a bad value is ignored", () => {
  const values = new Map<string, string>();
  const storage = {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => void values.set(key, value),
    removeItem: (key: string) => void values.delete(key),
  };
  const id = "3f2b8c1e-5d4a-4b7e-9c61-0a1b2c3d4e5f";
  assert.equal(loadConversation("col-1", storage), undefined);
  saveConversation("col-1", id, storage);
  assert.equal(loadConversation("col-1", storage), id);
  assert.equal(loadConversation("col-2", storage), undefined);
  values.set("knowledge-studio.mesh-conversation.col-3", "not-an-id");
  assert.equal(loadConversation("col-3", storage), undefined);
  // "Clear session" forgets the ID, so the next question starts a new conversation.
  clearConversation("col-1", storage);
  assert.equal(loadConversation("col-1", storage), undefined);
});

/** A fake sessionStorage that can refuse writes over a size, like a full browser quota. */
function fakeStorage(limit = Infinity) {
  const values = new Map<string, string>();
  return {
    values,
    get length() {
      return values.size;
    },
    key: (index: number) => [...values.keys()][index] ?? null,
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => {
      if (value.length > limit) {
        throw new Error("QuotaExceededError");
      }
      values.set(key, value);
    },
    removeItem: (key: string) => void values.delete(key),
  };
}

function finishedRun(id: number, answer = "An answer [1].") {
  const done = {
    answer,
    citations: [
      { marker: 1, chunk_id: "c", document_id: "d", filename: "a.pdf", page: 2, text: "passage" },
    ],
    limited_by: null,
    trace_id: "t",
  };
  return { id, question: `q${id}`, statuses: [], done, startedAt: id, elapsedMs: 1200 };
}

test("finished runs come back after a reload; a working run, bad JSON and bad entries are skipped", () => {
  const storage = fakeStorage();
  const working = { ...finishedRun(3), done: null };
  saveRuns("col-1", [finishedRun(1), finishedRun(2), working], storage);
  assert.deepEqual(loadRuns("col-1", storage).map((run) => run.id), [1, 2]);
  assert.equal(loadRuns("col-1", storage)[0].done?.citations[0].text, "passage");
  assert.deepEqual(loadRuns("col-2", storage), []);
  storage.values.set("knowledge-studio.mesh-runs.col-3", "{not json");
  assert.deepEqual(loadRuns("col-3", storage), []);
  storage.values.set("knowledge-studio.mesh-runs.col-4", JSON.stringify([{ id: 1 }, finishedRun(5)]));
  assert.deepEqual(loadRuns("col-4", storage).map((run) => run.id), [5]);
  saveRuns("col-1", [], storage);
  assert.deepEqual(loadRuns("col-1", storage), []);
});

test("a tab keeps the latest runs only, and a full storage drops the oldest first", () => {
  const storage = fakeStorage();
  const many = Array.from({ length: MAX_STORED_RUNS + 5 }, (_, index) => finishedRun(index + 1));
  saveRuns("col-1", many, storage);
  const kept = loadRuns("col-1", storage);
  assert.equal(kept.length, MAX_STORED_RUNS);
  assert.equal(kept[0].id, 6);
  const small = fakeStorage(JSON.stringify([finishedRun(8), finishedRun(9)]).length);
  saveRuns("col-1", [finishedRun(7), finishedRun(8), finishedRun(9)], small);
  assert.deepEqual(loadRuns("col-1", small).map((run) => run.id), [8, 9]);
});

test("signing out forgets every collection's runs and conversation but not other keys", () => {
  const storage = fakeStorage();
  saveRuns("col-1", [finishedRun(1)], storage);
  saveRuns("col-2", [finishedRun(2)], storage);
  saveConversation("col-1", "3f2b8c1e-5d4a-4b7e-9c61-0a1b2c3d4e5f", storage);
  storage.values.set("other.key", "kept");
  forgetResearchSession(storage);
  assert.deepEqual([...storage.values.keys()], ["other.key"]);
});

test("a run saved before suggestions existed has none", () => {
  const done = { answer: "A.", citations: [], limited_by: null, trace_id: "t" };
  const paper = { arxiv_id: "2411.00002v1", title: "A Paper", url: "https://arxiv.org/abs/x" };
  assert.deepEqual(suggestions(done), []);
  assert.deepEqual(suggestions({ ...done, suggested_papers: [paper] }), [paper]);
});

test("each add outcome says what happened", () => {
  assert.equal(addOutcomeNote("queued"), "Queued. It is searchable in a few minutes.");
  assert.equal(addOutcomeNote("already_held"), "Already added or waiting to download.");
  assert.equal(addOutcomeNote("cap_reached"), "A paper limit is reached. Nothing was added.");
  assert.equal(addOutcomeNote("lookup_failed"), "arXiv did not answer. Try again.");
  assert.equal(addOutcomeNote("not_found"), "arXiv has no such paper.");
  assert.equal(addOutcomeNote("out_of_scope"), "Outside this service's subject areas.");
});

test("adding sends only the picked IDs and returns each outcome", async () => {
  const sent: { url: string; body: unknown }[] = [];
  const results = [{ arxiv_id: "2411.00002v1", outcome: "queued" as const }];
  const fake = (async (url: RequestInfo | URL, init?: RequestInit) => {
    sent.push({ url: String(url), body: JSON.parse(String(init?.body)) });
    return new Response(JSON.stringify({ results }), { status: 200 });
  }) as typeof fetch;
  const body = { collection_id: "col-1", arxiv_ids: ["2411.00002v1"] };
  assert.deepEqual(await addPapers("http://gateway.test", body, fake), results);
  assert.deepEqual(sent, [{ url: "http://gateway.test/papers/add", body }]);
});

test("the answer does not repeat the papers that are listed to tick", () => {
  const paper = { arxiv_id: "2411.00002v1", title: "A Paper", url: "https://arxiv.org/abs/x" };
  const answer =
    "These arXiv papers may cover it:\n- A Paper (arXiv:2411.00002v1, https://arxiv.org/abs/x)\n" +
    "Nothing was added. Pick the ones you want added.";
  const done = { answer, citations: [], limited_by: "papers", trace_id: "t" };
  assert.equal(
    answerText({ ...done, suggested_papers: [paper] }),
    "These arXiv papers may cover it (listed below).\nNothing was added. Pick the ones you want added.",
  );
  assert.equal(answerText(done), answer);
  const bullets = "Two parts:\n- one [1]\n- two [2]";
  assert.equal(answerText({ ...done, answer: bullets, suggested_papers: [paper] }), bullets);
});
