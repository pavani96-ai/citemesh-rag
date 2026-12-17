"use client";

/**
 * Research mode for one collection (QueryMesh). Sends a question to the gateway, shows each
 * step of the run as it finishes, then the cited answer. Finished turns are saved on the server
 * and listed in the sidebar; this tab remembers only which conversation is open, so a reload
 * shows it again. Design: docs/design-research-ui.md.
 */

import { type FormEvent, type KeyboardEvent, useEffect, useState } from "react";

import {
  apiBase,
  ApiError,
  type CitedPassage,
  type ConversationSummary,
  collectionInfo,
  deleteConversation,
  getConversation,
  listConversations,
  resolveWorkspaceId,
  setCollectionResearch,
  TITLE_REFRESH_MS,
} from "../../lib/api";
import {
  type ResearchRun,
  answerText,
  EXAMPLE_QUESTIONS,
  citedPassages,
  clearConversation,
  gatewayBase,
  limitNote,
  loadConversation,
  runsFromMessages,
  saveConversation,
  streamResearch,
  suggestions,
  draftText,
  nextDraft,
} from "../../lib/research-stream";
import { AnswerText, SourcePanel } from "../components/answer";
import { DocumentsPanel } from "../components/documents-panel";
import { DeleteIcon } from "../components/icons";
import { RunView } from "../components/run-trail";
import { StudioShell } from "../components/studio-shell";
import { SuggestedPapers } from "../components/suggested-papers";

/** Read the collection ID from the page URL, or an empty string when it is missing. */
function collectionFromUrl(): string {
  return new URLSearchParams(window.location.search).get("collection") ?? "";
}

/** Send on Enter; Shift+Enter keeps its usual new line. */
function submitOnEnter(event: KeyboardEvent<HTMLTextAreaElement>): void {
  if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
    event.preventDefault();
    event.currentTarget.form?.requestSubmit();
  }
}

export default function ResearchPage() {
  const [collectionId, setCollectionId] = useState("");
  const [collectionTitle, setCollectionTitle] = useState("");
  // Whether Query Mesh may use this collection; null until the collection has loaded.
  const [research, setResearch] = useState<boolean | null>(null);
  const [runs, setRuns] = useState<ResearchRun[]>([]);
  const [selected, setSelected] = useState<CitedPassage | null>(null);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  // The conversation waiting for a "yes" before it is deleted. The question is part of the page
  // because a browser can block its own popups, and a blocked one answers "no" silently.
  const [deleting, setDeleting] = useState<ConversationSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  // QueryMesh keeps this conversation's earlier turns behind this ID.
  const [conversationId, setConversationId] = useState<string | undefined>(undefined);

  const base = apiBase();

  useEffect(() => {
    setCollectionId(collectionFromUrl());
  }, []);

  // A reload, or the sign-in screen that an expired token brings up, opens the same conversation.
  useEffect(() => {
    if (!collectionId) {
      return;
    }
    refreshList().catch((caught: unknown) =>
      setError(caught instanceof Error ? caught.message : "Could not load conversations."),
    );
    const open = loadConversation(collectionId);
    if (open) {
      void openConversation(open);
    }
    // Only the collection decides when to load; the helpers read the current state.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [collectionId]);

  useEffect(() => {
    if (!collectionId) {
      return;
    }
    const workspaceId = resolveWorkspaceId(process.env.NEXT_PUBLIC_WORKSPACE_ID);
    // The name is a label only. When the flag cannot load the page still works: the gateway
    // refuses a collection that is not a research collection.
    collectionInfo(base, workspaceId, collectionId)
      .then((info) => {
        setCollectionTitle(info.title);
        setResearch(info.research);
      })
      .catch(() => setCollectionTitle(""));
  }, [base, collectionId]);

  /** Replace the run with this ID by the result of `change`. */
  function updateRun(id: number, change: (run: ResearchRun) => ResearchRun): void {
    setRuns((previous) => previous.map((run) => (run.id === id ? change(run) : run)));
  }

  /** Turn the collection's research flag on or off; the gateway answers only when it is on. */
  async function changeResearch(on: boolean): Promise<void> {
    setError(null);
    try {
      const updated = await setCollectionResearch(base, collectionId, on);
      setResearch(updated.research);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The setting could not be changed.");
    }
  }

  /** Reload the list of saved research conversations. */
  async function refreshList(): Promise<void> {
    setConversations(await listConversations(base, collectionId, "research"));
  }

  /** Show a saved conversation; one that is gone leaves an empty page. */
  async function openConversation(id: string): Promise<void> {
    setError(null);
    setSelected(null);
    try {
      const detail = await getConversation(base, collectionId, id);
      setRuns(runsFromMessages(detail.messages));
      setConversationId(detail.id);
      saveConversation(collectionId, detail.id);
    } catch (caught) {
      if (caught instanceof ApiError && caught.status === 404) {
        startNew();
      } else {
        // It is still there: keep its ID, so the next question continues it.
        setConversationId(id);
        setRuns([]);
        saveConversation(collectionId, id);
      }
      setError(caught instanceof Error ? caught.message : "Could not open the conversation.");
    }
  }

  /** Start an empty conversation; the next question creates it on the server. */
  function startNew(): void {
    clearConversation(collectionId);
    setConversationId(undefined);
    setRuns([]);
    setSelected(null);
    setError(null);
  }

  /** Delete a confirmed conversation; an open one clears to an empty page. */
  async function removeConversation(id: string): Promise<void> {
    setDeleting(null);
    try {
      await deleteConversation(base, collectionId, id);
      if (id === conversationId) {
        startNew();
      }
      await refreshList();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "It could not be deleted.");
    }
  }

  /** Send the draft question and show each step of its run as the gateway reports it. */
  async function handleSend(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const query = draft.trim();
    if (!query || busy || !collectionId) {
      return;
    }
    const id = Date.now();
    const startedAt = Date.now();
    setBusy(true);
    setError(null);
    setSelected(null);
    setDraft("");
    setRuns((previous) => [
      ...previous,
      { id, question: query, statuses: [], done: null, startedAt, elapsedMs: null },
    ]);
    try {
      await streamResearch(
        gatewayBase(),
        { query, collection_id: collectionId, conversation_id: conversationId },
        {
          onStatus: (status) =>
            updateRun(id, (run) => ({ ...run, statuses: [...run.statuses, status] })),
          onDone: (done) => {
            if (done.conversation_id) {
              setConversationId(done.conversation_id);
              saveConversation(collectionId, done.conversation_id);
            }
            const elapsed = Date.now() - startedAt; // the first time: when the answer showed
            updateRun(id, (run) => ({ ...run, done, elapsedMs: run.elapsedMs ?? elapsed }));
            if (done.saved === false) {
              setError("This answer could not be saved to your conversation history.");
            }
          },
          onDelta: (text) =>
            updateRun(id, (run) => ({ ...run, draft: nextDraft(run.draft ?? "", text) })),
        },
      );
      // The answer stays on screen even when the list cannot be reloaded.
      await refreshList().catch(() => undefined);
      if (conversationId === undefined) {
        // A new conversation is named just after its answer: read the list once more.
        window.setTimeout(() => void refreshList().catch(() => undefined), TITLE_REFRESH_MS);
      }
    } catch (caught) {
      setRuns((previous) => previous.filter((run) => run.id !== id || run.done !== null));
      setDraft(query);
      setError(caught instanceof Error ? caught.message : "The research run could not be completed.");
    } finally {
      setBusy(false);
    }
  }

  if (!collectionId) {
    return (
      <div className="home">
        <div className="panel empty-panel">
          <h1>Choose a collection</h1>
          <p className="lead">
            Open a collection from the <a href="/">collections page</a> to start a research run.
          </p>
        </div>
      </div>
    );
  }

  return (
    <StudioShell collectionId={collectionId} current="research">
      <div className={selected ? "chat-shell with-source" : "chat-shell"}>
        <nav className="chat-sidebar" aria-label="Research conversations">
          {collectionTitle ? (
            <p className="collection-name" title={collectionTitle}>
              {collectionTitle}
            </p>
          ) : null}
          <button type="button" className="button-primary new-chat" onClick={startNew} disabled={busy}>
            New question
          </button>
          <label className="check-row">
            <input
              type="checkbox"
              checked={research === true}
              disabled={research === null || busy}
              onChange={(event) => void changeResearch(event.target.checked)}
            />
            Research collection
          </label>
          <h2 className="sidebar-heading">Conversations</h2>
          {deleting ? (
            <div className="clear-confirm" role="alert">
              <p>Delete "{deleting.title}"? Your documents stay. This cannot be undone.</p>
              <button
                type="button"
                className="button-danger"
                onClick={() => void removeConversation(deleting.id)}
                disabled={busy}
              >
                Yes, delete
              </button>
              <button type="button" className="button-secondary" onClick={() => setDeleting(null)}>
                Keep
              </button>
            </div>
          ) : null}
          <ul className="conversation-list">
            {conversations.length === 0 ? <li className="empty">No conversations yet.</li> : null}
            {conversations.map((conversation) => (
              <li
                key={conversation.id}
                className="conversation-row"
                aria-current={conversation.id === conversationId ? "true" : undefined}
              >
                <button
                  type="button"
                  className="conversation-open"
                  title={conversation.title}
                  aria-current={conversation.id === conversationId ? "true" : undefined}
                  onClick={() => void openConversation(conversation.id)}
                  disabled={busy}
                >
                  {conversation.title}
                </button>
                <span className="conversation-actions">
                  <button
                    type="button"
                    className="icon-button danger"
                    aria-label={`Delete conversation: ${conversation.title}`}
                    title="Delete"
                    onClick={() => setDeleting(conversation)}
                    disabled={busy}
                  >
                    <DeleteIcon />
                  </button>
                </span>
              </li>
            ))}
          </ul>
          <DocumentsPanel
            base={base}
            collectionId={collectionId}
            canAdd={false}
            note="Query Mesh suggests arXiv papers; only the ones you pick are added to this collection, which Custom RAG shares. Deleting a paper removes it from both."
          />
        </nav>

        <main className="chat-main">
          <div className="messages" aria-live="polite">
            {runs.length === 0 ? (
              <div className="chat-empty">
                <h1>Research {collectionTitle || "the collection"}</h1>
                <p className="lead">
                  QueryMesh searches this collection, keeps the passages that answer your question,
                  searches again when they do not, then writes a cited answer.
                </p>
                <ul className="examples" aria-label="Example questions">
                  {EXAMPLE_QUESTIONS.map((example) => (
                    <li key={example}>
                      <button type="button" className="button-quiet" onClick={() => setDraft(example)}>
                        {example}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
            {runs.map((run) => (
              <article key={run.id} id={`run-${run.id}`} className="message-group">
                <div className="message user">
                  <h2 className="visually-hidden">You asked</h2>
                  <p>{run.question}</p>
                </div>
                <div className="message assistant">
                  <h2 className="visually-hidden">Answer</h2>
                  <RunView run={run} running={run.done === null} />
                  {!run.done && draftText(run.draft ?? "") ? (
                    <AnswerText
                      message={{ content: draftText(run.draft ?? ""), citations: [] }}
                      onSelect={setSelected}
                    />
                  ) : null}
                  {run.done ? (
                    <>
                      <AnswerText
                        message={{ content: answerText(run.done), citations: citedPassages(run.done) }}
                        onSelect={setSelected}
                      />
                      {limitNote(run.done.limited_by) ? (
                        <p className="limit-note" role="note">
                          {limitNote(run.done.limited_by)}
                        </p>
                      ) : null}
                      <SuggestedPapers
                        collectionId={collectionId}
                        papers={suggestions(run.done)}
                      />
                    </>
                  ) : null}
                </div>
              </article>
            ))}
          </div>

          <div className="composer">
            {error ? <p role="alert">{error}</p> : null}
            {research === false ? (
              <p className="limit-note" role="note">
                Query Mesh is off for this collection, because it adds arXiv papers to the
                collection it answers over. Tick "Research collection" in the sidebar to turn it
                on, or open a research collection.
              </p>
            ) : null}
            <form onSubmit={handleSend} className="chat-form">
              <textarea
                aria-label="Research question"
                maxLength={2000}
                rows={2}
                value={draft}
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={submitOnEnter}
                placeholder="Ask a research question about these papers"
              />
              <button
                type="submit"
                className="button-primary"
                disabled={busy || !draft.trim() || research === false}
              >
                {busy ? "Researching…" : "Ask"}
              </button>
            </form>
            <p className="composer-hint">Enter to send, Shift+Enter for a new line.</p>
          </div>
        </main>

        {selected ? (
          <SourcePanel
            citation={selected}
            base={base}
            collectionId={collectionId}
            onClose={() => setSelected(null)}
          />
        ) : null}
      </div>
    </StudioShell>
  );
}
