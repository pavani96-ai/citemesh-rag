/**
 * A thin wrapper over Google's account window and file picker, for importing from Drive.
 *
 * The token has the `drive.file` scope, so the app can read only the files the user picks. It is
 * handed to the API once and not kept here.
 */

import { loadGoogleScript } from "./google-identity";

const PICKER_SCRIPT_URL = "https://apis.google.com/js/api.js";
const DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.file";
const POPUP_BLOCKED = "Google's window could not open. Allow pop-ups for this site and try again.";
const DRIVE_FAILED = "Google Drive could not be opened.";

/** The three build values the picker needs. */
export interface DriveConfig {
  clientId: string;
  apiKey: string;
  projectNumber: string;
}

/** The files the user picked and the token that may read them. */
export interface PickedFiles {
  token: string;
  fileIds: string[];
}

interface PickerData {
  action: string;
  docs?: { id: string }[];
}

interface PickerBuilder {
  addView(view: unknown): PickerBuilder;
  enableFeature(feature: string): PickerBuilder;
  setOAuthToken(token: string): PickerBuilder;
  setDeveloperKey(key: string): PickerBuilder;
  setAppId(appId: string): PickerBuilder;
  setCallback(callback: (data: PickerData) => void): PickerBuilder;
  build(): { setVisible(visible: boolean): void };
}

/** The parts of Google's two scripts this file calls. */
interface DriveWindow {
  google: {
    accounts: {
      oauth2: {
        initTokenClient(config: {
          client_id: string;
          scope: string;
          callback: (response: { access_token?: string; error?: string }) => void;
          error_callback: (error: { type: string }) => void;
        }): { requestAccessToken(): void };
      };
    };
    picker: {
      PickerBuilder: new () => PickerBuilder;
      DocsView: new () => { setIncludeFolders(include: boolean): unknown };
      Feature: { MULTISELECT_ENABLED: string };
      Action: { PICKED: string; CANCEL: string };
    };
  };
  gapi: { load(name: string, loaded: () => void): void };
}

/** The settings, or null when any is missing: the button is then not shown. */
export function driveConfig(values: Partial<DriveConfig>): DriveConfig | null {
  const { clientId, apiKey, projectNumber } = values;
  return clientId && apiKey && projectNumber ? { clientId, apiKey, projectNumber } : null;
}

/**
 * Load Google's scripts before the user clicks. A script loaded after the click would make the
 * browser block the account window.
 */
export async function loadDrive(): Promise<void> {
  await loadGoogleScript();
  await addScript(PICKER_SCRIPT_URL);
  const { gapi } = window as unknown as DriveWindow;
  await new Promise<void>((resolve) => gapi.load("picker", () => resolve()));
}

/** Add one script to the page and resolve when it has loaded. */
function addScript(src: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = src;
    script.async = true;
    script.onload = () => resolve();
    script.onerror = () => reject(new Error(DRIVE_FAILED));
    document.head.appendChild(script);
  });
}

/** Ask for access to Drive: the token, or null when the user closes the window or refuses. */
function requestToken(config: DriveConfig): Promise<string | null> {
  const { google } = window as unknown as DriveWindow;
  return new Promise((resolve, reject) => {
    google.accounts.oauth2
      .initTokenClient({
        client_id: config.clientId,
        scope: DRIVE_SCOPE,
        callback: (response) => resolve(response.access_token ?? null),
        error_callback: (error) =>
          error.type === "popup_failed_to_open" ? reject(new Error(POPUP_BLOCKED)) : resolve(null),
      })
      .requestAccessToken();
  });
}

/** Show the file picker: the picked IDs, or null when the user cancels. */
function showPicker(config: DriveConfig, token: string): Promise<string[] | null> {
  const { picker } = (window as unknown as DriveWindow).google;
  return new Promise((resolve) => {
    new picker.PickerBuilder()
      .addView(new picker.DocsView().setIncludeFolders(true))
      .enableFeature(picker.Feature.MULTISELECT_ENABLED)
      .setOAuthToken(token)
      .setDeveloperKey(config.apiKey)
      .setAppId(config.projectNumber)
      .setCallback((data) => {
        if (data.action === picker.Action.PICKED) {
          resolve((data.docs ?? []).map((doc) => doc.id));
        } else if (data.action === picker.Action.CANCEL) {
          resolve(null);
        }
      })
      .build()
      .setVisible(true);
  });
}

/** Sign in to Drive and pick files. Null when the user backs out at either window. */
export async function pickDriveFiles(config: DriveConfig): Promise<PickedFiles | null> {
  const token = await requestToken(config);
  if (!token) {
    return null;
  }
  const fileIds = await showPicker(config, token);
  return fileIds && fileIds.length > 0 ? { token, fileIds } : null;
}
