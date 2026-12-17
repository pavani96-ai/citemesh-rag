# Google Drive Import Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Pick files in Google Drive and have them stored and ingested like uploads from the computer.

**Architecture:** The browser gets a `drive.file` access token and shows the Google Picker, then sends the token and file IDs to one new route. The API downloads each file from Drive, validates and stores it, and returns the same `UploadResult` list as `/uploads`; the web queues ingestion as it does today.

**Tech Stack:** FastAPI, httpx, Pydantic, Next.js 15, Google Identity Services, Google Picker, Drive API v3.

**Spec:** [docs/superpowers/specs/2026-12-13-google-drive-import-design.md](../specs/2026-12-13-google-drive-import-design.md)

## Global Constraints

- Branch `feature/querymesh-merge`; never commit to `main`; do not push.
- The token is used for that one request: never stored, logged, or traced.
- The server calls only `https://www.googleapis.com`; redirects are not followed.
- Google Docs become `.docx`, Sheets `.xlsx`, Slides `.pptx`; other Google types are refused.
- Upload limits apply unchanged: `ALLOWED_EXTENSIONS`, `MAX_UPLOAD_BYTES`, `MAX_BATCH_BYTES`, `MAX_BATCH_FILES`, the upload rate limit. One bad file fails alone.
- Every Drive call has a timeout from settings; 429 and 5xx are retried with `app/utils/retry.py`.
- Messages shown to users live in `rag/prompts/prompts.py`; fixed values in `rag/prompts/patterns.py`; limits in `config/settings.py`. Line length 100; every function has a docstring.
- Tests never call Google. Run `make check` before calling a task done.

## Review Focus

1. The browser blocks Google's window because scripts loaded after the click: scripts are loaded when the panel opens, so the click asks for the token at once (Task 3).
2. The user closes the account window or the picker, or refuses access: nothing happens, no error, the button works again (Task 3).
3. A Google Sheet or Doc whose export is over Google's 10 MB limit: that file fails with that reason, the others import (Task 1).
4. The token expires or is refused: one clear "choose the files again" message, not an app sign-out (Task 2: HTTP 400, never 401).
5. A Drive name with slashes or without an extension: only the last part is kept; an unknown type is refused with the usual message (Task 1).

---

### Task 1: Drive client

**Files:**
- Create: `src/app/rag/providers/drive.py`
- Modify: `src/app/rag/prompts/patterns.py`, `src/app/rag/prompts/prompts.py`, `src/app/config/settings.py`, `src/app/schema/models.py`
- Test: `src/tests/test_drive.py`

**Interfaces (produces):**
- `class DriveError(Exception)`: message safe to show. `class DriveAuthError(DriveError)`.
- `async def fetch_drive_file(file_id: str, token: str, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> tuple[str, bytes]`
- `patterns.DRIVE_EXPORTS: dict[str, tuple[str, str]]`: Google MIME type to (export MIME type, suffix), for `application/vnd.google-apps.document`, `.spreadsheet`, `.presentation`.
- `patterns.DRIVE_FILE_ID_PATTERN = r"^[A-Za-z0-9_-]{10,128}$"`
- Settings: `drive_timeout_s: float = 60.0` (`DRIVE_TIMEOUT_S`), `drive_max_attempts: int = 3` (`DRIVE_MAX_ATTEMPTS`), `drive_retry_base_s: float = 1.0` (`DRIVE_RETRY_BASE_S`), `drive_retry_after_max_s: float = 20.0` (`DRIVE_RETRY_AFTER_MAX_S`).
- Prompts: `DRIVE_SIGN_IN_AGAIN`, `DRIVE_NOT_FOUND`, `DRIVE_UNSUPPORTED`, `DRIVE_TOO_BIG_TO_EXPORT`, `DRIVE_UNAVAILABLE`.

- [ ] **Step 1: Write the failing tests** (an `httpx.MockTransport` that records requests)

```python
async def test_a_stored_file_is_downloaded_with_the_token() -> None:
    name, data = await drive.fetch_drive_file(FILE_ID, "tok", SETTINGS, transport)
    assert (name, data) == ("report.pdf", b"%PDF-1.7 x")
    assert {r.url.host for r in seen} == {"www.googleapis.com"}
    assert all(r.headers["authorization"] == "Bearer tok" for r in seen)

async def test_google_files_are_exported() -> None:
    # for each of document/.docx, spreadsheet/.xlsx, presentation/.pptx
    assert name == f"Plan{suffix}" and seen[-1].url.path.endswith("/export")
    assert seen[-1].url.params["mimeType"] == export_type

async def test_a_path_in_the_name_is_dropped() -> None:
    assert name == "report.pdf"            # Drive name "a/b/report.pdf"

async def test_refusals_say_why() -> None:
    # folder -> DRIVE_UNSUPPORTED; 401 -> DriveAuthError; 404 -> DRIVE_NOT_FOUND
    # 403 reason "exportSizeLimitExceeded" -> DRIVE_TOO_BIG_TO_EXPORT
    # body over MAX_UPLOAD_BYTES -> the size message; 302 -> DriveError, no second host

async def test_a_busy_drive_is_retried_then_reported() -> None:
    # 429, 503, then 200 succeeds in 3 attempts; 403 "userRateLimitExceeded" is retried too;
    # always 500 -> DriveError(DRIVE_UNAVAILABLE) after drive_max_attempts
```

- [ ] **Step 2:** Run `make check`; expect `test_drive.py` to fail on the missing module.

- [ ] **Step 3: Implement `drive.py`**

Metadata: `GET /drive/v3/files/{id}?fields=name,mimeType,size&supportsAllDrives=true`, validated with a Pydantic model `DriveFile` in `schema/models.py`. Content: `?alt=media&supportsAllDrives=true`, or `/export?mimeType=`. Stream the body and stop past `max_upload_bytes`. Retries go through `awith_backoff`; a retryable failure carries `status_code` (rate-limit 403s are given 429), and a `Retry-After` up to `drive_retry_after_max_s` is waited out. Log `drive_file_fetched` with the byte count only.

- [ ] **Step 4:** Run `make check`; expect PASS.

- [ ] **Step 5: Commit** `feat: fetch files from Google Drive`

### Task 2: Import route

**Files:**
- Modify: `src/app/schema/models.py`, `src/app/api/upload_pipeline.py`, `src/app/api/routes.py`, `docs/architecture.md`
- Test: `src/tests/test_drive.py`

**Interfaces:**
- Consumes: `fetch_drive_file`, `DriveError`, `DriveAuthError`, `DRIVE_FILE_ID_PATTERN`.
- Produces: `models.DriveUpload(access_token: SecretStr, file_ids: list[str])` (IDs match the pattern, 1 or more, duplicates removed); `async def process_drive(storage, collection_id: UUID, body: models.DriveUpload, settings: Settings) -> list[models.UploadResult]`; `POST /collections/{collection_id}/uploads/drive` with `Depends(rate_limit.limit_uploads)`.

- [ ] **Step 1: Write the failing tests** (patch `upload_pipeline.fetch_drive_file`; use the upload tests' storage fake)

```python
async def test_one_bad_file_fails_alone() -> None:
    assert [r.status for r in results] == ["stored", "failed", "stored"]

async def test_batch_limits_hold() -> None:
    # more than max_batch_files IDs -> HTTP 413
    # the file that would pass max_batch_bytes fails with the batch message; earlier ones stored

async def test_a_refused_token_is_400_not_401() -> None:
    assert error.status_code == 400 and error.detail == prompts.DRIVE_SIGN_IN_AGAIN

async def test_the_route_needs_edit_access_and_a_plain_id() -> None:
    # a reader -> 403; file_ids ["../x"] -> 422
```

- [ ] **Step 2:** Run `make check`; expect the new tests to FAIL.
- [ ] **Step 3: Implement.** Files are fetched one after another. Each goes through `document_storage.validate_upload` and `store_original`. The route authorizes with `write=True` before any Drive call. Add the route to the API contract in `docs/architecture.md`.
- [ ] **Step 4:** Run `make check`; expect PASS.
- [ ] **Step 5: Commit** `feat: add the Drive import route`

### Task 3: Web button

**Files:**
- Create: `apps/web/lib/drive.ts`, `apps/web/tests/drive.test.ts`
- Modify: `apps/web/lib/api.ts`, `apps/web/lib/documents.ts`, `apps/web/app/components/documents-panel.tsx`, `apps/web/app/globals.css`, `apps/web/Dockerfile`, `ops/compose.yaml`

**Interfaces:**
- Consumes: the route; body `{access_token, file_ids}`, reply `UploadResult[]`.
- Produces: `driveConfig(env): DriveConfig | null` with `{clientId, apiKey, projectNumber}`; `loadDrive(): Promise<void>`; `pickDriveFiles(config: DriveConfig): Promise<{ token: string; fileIds: string[] } | null>` (null when the user cancels or refuses); `importFromDrive(base, collectionId, token, fileIds): Promise<UploadResult[]>`; `addDriveToCollection(api, base, collectionId, picked): Promise<string[]>`.
- Build values: `NEXT_PUBLIC_GOOGLE_CLIENT_ID` (exists), `NEXT_PUBLIC_GOOGLE_API_KEY`, `NEXT_PUBLIC_GOOGLE_PROJECT_NUMBER`.

- [ ] **Step 1: Check the current Google Identity Services token client** (`initTokenClient`, `requestAccessToken`, `error_callback`) and Picker callback actions with Context7.
- [ ] **Step 2: Write the failing tests** (fake `window.google`)

```ts
test("the button is off unless all three values are set", ...);   // driveConfig -> null
test("picked files give the token and their ids", ...);
test("closing the window or the picker gives null", ...);          // no rejection
test("stored Drive files are queued and failures are named", ...); // duplicate -> "already in"
```

- [ ] **Step 3:** Run `make check`; expect the web tests to FAIL.
- [ ] **Step 4: Implement.** `addFilesToCollection` and `addDriveToCollection` share one queueing loop. The panel loads Google's scripts when it mounts (only with a config), so the click requests the token without waiting. The picker allows multiple files and sets `setAppId(projectNumber)`. The button reads **Add from Google Drive** and sits beside **Add files** when `canAdd`.
- [ ] **Step 5:** Run `make check`; expect PASS.
- [ ] **Step 6: Commit** `feat: add files from Google Drive in the documents panel`

### Task 4: Google setup and live check

**Files:** Modify: `readme.md`, `CHANGELOG.md`

- [ ] **Step 1: With the owner's approval**, enable the APIs and create the key:

```bash
gcloud services enable drive.googleapis.com picker.googleapis.com
gcloud services api-keys create --display-name=rag-drive-picker \
  --api-target=service=picker.googleapis.com \
  --allowed-referrers="http://localhost:3000/*,http://127.0.0.1:3000/*"
gcloud projects describe "$(gcloud config get-value project)" --format='value(projectNumber)'
```

- [ ] **Step 2: Owner:** add the `drive.file` scope on the OAuth consent screen, check `http://localhost:3000` is an authorized JavaScript origin, and put the three build values in `.env` (add empty placeholders to `.env.example`).
- [ ] **Step 3:** Rebuild `api` and `web` by name, with `docker compose --env-file .env -f ops/compose.yaml`.
- [ ] **Step 4:** In the browser, import a PDF, a CSV, and a Google Doc; each becomes ready and answers a question. Confirm the download was not refused as a redirect. Search the API logs for the token: none.
- [ ] **Step 5:** Write the setup steps in `readme.md` and a CHANGELOG entry. Run `regression-checker` and `security-reviewer`. Commit `docs: Google Drive import setup`.
