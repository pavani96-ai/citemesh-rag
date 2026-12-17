# Google Drive import (design, 2026-12-13)

## Intent

Add files to a collection straight from Google Drive. An imported file is copied into the app's own
storage and ingested exactly like an upload from the computer. To pick up a change, the user imports
the file again (owner, 2026-12-13).

**Not in scope:** syncing, watching Drive for changes or deletions, importing a whole folder,
SharePoint or OneDrive, storing a Drive token.

## Approaches

| Approach | Trade-off |
|---|---|
| **Drive picker, server downloads (chosen by the owner)** | One new endpoint; files do not pass through the browser. |
| Drive picker, browser downloads, then normal upload | Almost no server work; every file crosses the user's connection twice. |
| Paste a share link | Already built as link upload; public files only. |

## Flow

1. The documents panel shows **Add from Google Drive** beside **Add files** (editors only).
2. The browser asks Google for a short-lived access token with the `drive.file` scope and opens
   Google's file picker. The app can read only the files the user picks.
3. The browser sends the token and the picked file IDs to
   `POST /collections/{collection_id}/uploads/drive`.
4. The API checks edit access, downloads each file from Drive, validates it, and stores it. It
   returns one result per file, like `/uploads`.
5. The browser queues each stored file for ingestion through the existing route.

## Rules

- The token is used for that one request. It is never stored, logged, or traced.
- The server calls only `www.googleapis.com`. File IDs are validated, so a user cannot steer the
  request to another address.
- Google Docs become `.docx`, Sheets `.xlsx`, Slides `.pptx`. Other Google types are refused with a
  message. Ordinary files are downloaded as they are.
- The upload limits apply unchanged: file types, size per file, size and count per batch, and the
  upload rate limit. One bad file fails alone; the others are imported.
- Every Drive call has a timeout from settings. 429 and 5xx are retried with `app/utils/retry.py`.
  An expired or refused token returns a clear "sign in to Drive again" message.
- Importing a file again adds a new document. The old one stays until the user deletes it.

## Setup

- Enable the Drive API and the Picker API in the Google Cloud project.
- Create a browser API key, restricted to the Picker API and to the app's address.
- The web build reads the API key and the project number next to the existing
  `NEXT_PUBLIC_GOOGLE_CLIENT_ID`. Without them the button is hidden.
- The existing OAuth client is reused.

## Acceptance checks

- A PDF, a CSV, and a Google Doc picked from Drive become ready documents and can be asked about.
- A reader cannot import. A file of a refused type or over the size limit fails with its reason.
- Tests use a fake Drive; no test calls Google.

## Left to the builder

The panel layout on small screens, error wording, and the module names. Exact Picker and Drive
calls are checked against current Google documentation in the plan.
