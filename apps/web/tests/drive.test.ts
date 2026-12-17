/**
 * Unit tests for the Google Drive picker wrapper and the import of picked files. Run with
 * `npm test`. Google's scripts are faked, so no network calls are made.
 */

import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import { addDriveToCollection } from "../lib/documents";
import { driveConfig, pickDriveFiles } from "../lib/drive";

const CONFIG = { clientId: "client", apiKey: "key", projectNumber: "42" };

/** What the fake Google does: the account window's outcome, then the picker's. */
interface Script {
  token?: { access_token?: string; error?: string };
  popupError?: string;
  action?: "picked" | "cancel";
  ids?: string[];
}

/** Install a fake window.google that follows the script. */
function fakeGoogle(script: Script): void {
  const builder: Record<string, unknown> = {};
  let callback: (data: unknown) => void = () => {};
  for (const name of ["addView", "enableFeature", "setOAuthToken", "setDeveloperKey", "setAppId"]) {
    builder[name] = () => builder;
  }
  builder.setCallback = (next: (data: unknown) => void) => {
    callback = next;
    return builder;
  };
  builder.build = () => ({
    setVisible: () => {
      callback({ action: "loaded" });
      callback({ action: script.action, docs: (script.ids ?? []).map((id) => ({ id })) });
    },
  });
  const view = { setIncludeFolders: () => view };
  (globalThis as { window?: unknown }).window = {
    google: {
      accounts: {
        oauth2: {
          initTokenClient: (config: {
            callback: (response: unknown) => void;
            error_callback: (error: unknown) => void;
          }) => ({
            requestAccessToken: () =>
              script.popupError
                ? config.error_callback({ type: script.popupError })
                : config.callback(script.token),
          }),
        },
      },
      picker: {
        PickerBuilder: function () {
          return builder;
        },
        DocsView: function () {
          return view;
        },
        Feature: { MULTISELECT_ENABLED: "multi" },
        Action: { PICKED: "picked", CANCEL: "cancel" },
      },
    },
  };
}

afterEach(() => {
  delete (globalThis as { window?: unknown }).window;
});

test("the button is off unless all three values are set", () => {
  assert.equal(driveConfig({ clientId: "a", apiKey: "b" }), null);
  assert.equal(driveConfig({ clientId: "a", apiKey: "", projectNumber: "1" }), null);
  assert.deepEqual(driveConfig(CONFIG), CONFIG);
});

test("picked files give the token and their ids", async () => {
  fakeGoogle({ token: { access_token: "tok" }, action: "picked", ids: ["one", "two"] });
  assert.deepEqual(await pickDriveFiles(CONFIG), { token: "tok", fileIds: ["one", "two"] });
});

test("closing the window, refusing access, or cancelling gives null", async () => {
  for (const script of [
    { popupError: "popup_closed" },
    { token: { error: "access_denied" } },
    { token: { access_token: "tok" }, action: "cancel" as const },
  ]) {
    fakeGoogle(script);
    assert.equal(await pickDriveFiles(CONFIG), null);
  }
});

test("a blocked pop-up says what to do", async () => {
  fakeGoogle({ popupError: "popup_failed_to_open" });
  await assert.rejects(pickDriveFiles(CONFIG), /pop-ups/);
});

test("stored Drive files are queued and failures are named", async () => {
  const api = {
    importFromDrive: async () => [
      { filename: "a.pdf", status: "stored" as const, upload_id: "1", error: null },
      { filename: "Drive file 2", status: "failed" as const, upload_id: null, error: "Not found." },
      { filename: "a copy.pdf", status: "stored" as const, upload_id: "1", error: null },
    ],
    ingestUpload: async (_base: string, _collection: string, _id: string, filename: string) => ({
      status: filename === "a copy.pdf" ? ("duplicate" as const) : ("queued" as const),
      document_id: "d",
      job_id: "j",
      filename,
    }),
  };
  const picked = { token: "tok", fileIds: ["x", "y", "z"] };

  assert.deepEqual(await addDriveToCollection(api, "base", "c", picked), [
    "Drive file 2: Not found.",
    "a copy.pdf: already in this collection.",
  ]);
});
