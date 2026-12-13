"use client";

/** The documents panel: status, Reindex, and Delete for each document of one collection. */

import { type ChangeEvent, useEffect, useState } from "react";

import {
  type DocumentView,
  deleteCollection,
  changeEmbeddingProfile,
  deleteDocument,
  type EmbeddingProfileView,
  getEmbeddingProfile,
  importFromDrive,
  ingestUpload,
  listDocuments,
  reingestDocument,
  uploadFiles,
} from "../../lib/api";
import {
  addDriveToCollection,
  addFilesToCollection,
  anyInProgress,
  canDelete,
  canReingest,
  collectionDeleteConfirmation,
  deleteConfirmation,
  embeddingChangeConfirmation,
  embeddingStatusLine,
  statusLabel,
} from "../../lib/documents";
import { driveConfig, loadDrive, pickDriveFiles } from "../../lib/drive";

// Written out in full: Next.js puts a NEXT_PUBLIC_ value in the page only where it is named.
const DRIVE = driveConfig({
  clientId: process.env.NEXT_PUBLIC_GOOGLE_CLIENT_ID,
  apiKey: process.env.NEXT_PUBLIC_GOOGLE_API_KEY,
  projectNumber: process.env.NEXT_PUBLIC_GOOGLE_PROJECT_NUMBER,
});

/**
 * Lists the collection's documents with their status, a button to index each one again, and a
 * button to delete it. `canAdd` shows the upload control; `note` is a line of help under the title.
 */
export function DocumentsPanel({
  base,
  collectionId,
  canAdd = true,
  note,
}: {
  base: string;
  collectionId: string;
  canAdd?: boolean;
  note?: string;
}) {
  const [documents, setDocuments] = useState<DocumentView[]>([]);
  const [message, setMessage] = useState<string | null>(null);
  // Kept apart from `message`: a list that reloads must not wipe an action's error.
  const [listError, setListError] = useState<string | null>(null);

  /** Reload the list; a failed read shows a message instead of breaking the page. */
  async function refresh(): Promise<void> {
    try {
      setDocuments(await listDocuments(base, collectionId));
      setListError(null);
    } catch (caught) {
      setListError(caught instanceof Error ? caught.message : "Documents could not load.");
      setDocuments((previous) => [...previous]); // a new list, so the poll below runs again
    }
  }

  useEffect(() => {
    void refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [base, collectionId]);

  useEffect(() => {
    if (!anyInProgress(documents)) {
      return undefined;
    }
    const timer = setTimeout(() => void refresh(), 3000);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [documents]);

  const [embedding, setEmbedding] = useState<EmbeddingProfileView | null>(null);

  /** Read the embedding model. */
  useEffect(() => {
    getEmbeddingProfile(base, collectionId)
      .then(setEmbedding)
      .catch(() => setEmbedding(null));
  }, [base, collectionId]);

  /** While a change runs, including one just started here, read it again every few seconds. */
  useEffect(() => {
    if (embedding?.status !== "running") {
      return undefined;
    }
    const timer = setTimeout(() => {
      getEmbeddingProfile(base, collectionId)
        .then(setEmbedding)
        .catch(() => setEmbedding({ ...embedding })); // a failed read is tried again
    }, 3000);
    return () => clearTimeout(timer);
  }, [base, collectionId, embedding]);

  /** Ask, then start the rebuild with the chosen model. */
  async function changeModel(profile: string): Promise<void> {
    if (!profile || profile === embedding?.profile || !window.confirm(embeddingChangeConfirmation(profile))) {
      return;
    }
    try {
      setEmbedding(await changeEmbeddingProfile(base, collectionId, profile));
      setMessage(null);
    } catch (caught) {
      setMessage(caught instanceof Error ? caught.message : "The model could not be changed.");
    }
  }

  const [adding, setAdding] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);

  /** Add files by the given way, say how many were queued and what failed, then refresh. */
  async function addAndReport(count: number, add: () => Promise<string[]>): Promise<void> {
    setAdding(true);
    setMessage(null);
    setNotice(null);
    try {
      const problems = await add();
      const queued = count - problems.length;
      const plural = queued === 1 ? "" : "s";
      setNotice(queued > 0 ? `${queued} file${plural} queued for indexing.` : null);
      setMessage(problems.length > 0 ? problems.join(" ") : null);
    } catch (caught) {
      setMessage(caught instanceof Error ? caught.message : "Files could not be added.");
    } finally {
      setAdding(false);
    }
    await refresh();
  }

  /** Upload the picked files into this collection and queue them. */
  async function addFiles(event: ChangeEvent<HTMLInputElement>): Promise<void> {
    const files = Array.from(event.currentTarget.files ?? []);
    event.currentTarget.value = "";
    if (files.length === 0) {
      return;
    }
    const api = { uploadFiles, ingestUpload };
    await addAndReport(files.length, () => addFilesToCollection(api, base, collectionId, files));
  }

  const [driveReady, setDriveReady] = useState(false);

  /** Load Google's scripts ahead of the click, so the account window is not blocked. */
  useEffect(() => {
    if (DRIVE && canAdd) {
      loadDrive()
        .then(() => setDriveReady(true))
        .catch(() => setDriveReady(false));
    }
  }, [canAdd]);

  /** Pick files in Google Drive, have the API copy them, and queue them. */
  async function addFromDrive(): Promise<void> {
    if (!DRIVE) {
      return;
    }
    try {
      const picked = await pickDriveFiles(DRIVE);
      if (!picked) {
        return;
      }
      const api = { importFromDrive, ingestUpload };
      await addAndReport(picked.fileIds.length, () =>
        addDriveToCollection(api, base, collectionId, picked),
      );
    } catch (caught) {
      setMessage(caught instanceof Error ? caught.message : "Google Drive could not be opened.");
    }
  }

  /** Queue one document again, then refresh so its status shows as queued. */
  async function reingest(documentId: string): Promise<void> {
    try {
      await reingestDocument(base, collectionId, documentId);
      setMessage(null);
    } catch (caught) {
      setMessage(caught instanceof Error ? caught.message : "Reingest could not start.");
    }
    await refresh();
  }

  /** Delete one document after a confirmation, then refresh the list. */
  async function remove(item: DocumentView): Promise<void> {
    if (!window.confirm(deleteConfirmation(item.filename))) {
      return;
    }
    try {
      await deleteDocument(base, collectionId, item.document_id);
      setMessage(null);
      setNotice(`${item.filename} was deleted.`);
    } catch (caught) {
      setMessage(caught instanceof Error ? caught.message : "The document could not be deleted.");
    }
    await refresh();
  }

  /** Delete the whole collection after a confirmation, then go to the home page. */
  async function removeCollection(): Promise<void> {
    if (!window.confirm(collectionDeleteConfirmation())) {
      return;
    }
    try {
      await deleteCollection(base, collectionId);
      window.location.href = "/";
    } catch (caught) {
      setMessage(caught instanceof Error ? caught.message : "The collection could not be deleted.");
    }
  }

  return (
    <details className="documents">
      <summary>Documents ({documents.length})</summary>
      {note ? <p className="session-note">{note}</p> : null}
      {canAdd ? (
        <label className={adding ? "add-files busy" : "add-files"}>
          <input
            type="file"
            multiple
            className="visually-hidden"
            onChange={(event) => void addFiles(event)}
            disabled={adding}
          />
          {adding ? "Adding files…" : "Add files"}
        </label>
      ) : null}
      {canAdd && DRIVE ? (
        <button
          type="button"
          className="add-files add-drive"
          disabled={!driveReady || adding}
          onClick={() => void addFromDrive()}
        >
          Add from Google Drive
        </button>
      ) : null}
      {notice ? (
        <p className="notice" role="status">
          {notice}
        </p>
      ) : null}
      {listError ? <p role="alert">{listError}</p> : null}
      {message ? <p role="alert">{message}</p> : null}
      <ul className="document-list" aria-label="Documents">
        {documents.map((item) => (
          <li key={item.document_id} className={`document-row state-${item.status}`}>
            <span className="status-dot" aria-hidden="true" />
            <span className="document-text">
              <span className="file-name" title={item.filename}>
                {item.filename}
              </span>
              <span className="document-status">{statusLabel(item)}</span>
            </span>
            <button
              type="button"
              className="button-quiet"
              disabled={!canReingest(item)}
              onClick={() => void reingest(item.document_id)}
              aria-label={`Index ${item.filename} again`}
            >
              Reindex
            </button>
            <button
              type="button"
              className="button-quiet"
              disabled={!canDelete(item)}
              onClick={() => void remove(item)}
              aria-label={`Delete ${item.filename}`}
            >
              Delete
            </button>
          </li>
        ))}
      </ul>
      {embedding ? (
        <p className="note">
          <label>
            Embedding model{" "}
            <select
              value={embedding.target ?? embedding.profile}
              disabled={embedding.status === "running"}
              onChange={(event) => void changeModel(event.target.value)}
            >
              {embedding.options.map((option) => (
                <option key={option} value={option}>
                  {option}
                </option>
              ))}
              {embedding.options.includes(embedding.profile) ? null : (
                <option value={embedding.profile}>{embedding.profile}</option>
              )}
            </select>
          </label>{" "}
          {embeddingStatusLine(embedding)}
        </p>
      ) : null}
      <button type="button" className="button-quiet" onClick={() => void removeCollection()}>
        Delete collection
      </button>
    </details>
  );
}
