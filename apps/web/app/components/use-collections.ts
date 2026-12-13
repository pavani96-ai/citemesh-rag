"use client";

import { useCallback, useEffect, useState } from "react";

import {
  type CollectionSummary,
  apiBase,
  listCollections,
  loadWithRetry,
  resolveWorkspaceId,
} from "../../lib/api";

/** Milliseconds to wait before each new try: together they outlast an API restart. */
const RETRY_DELAYS_MS = [1000, 3000, 6000];

export interface Collections {
  items: CollectionSummary[];
  /** True when the list could not be read, so an empty menu does not mean no collections. */
  failed: boolean;
  retry: () => void;
}

/**
 * The workspace's collections for the left menu. A failed load is tried again and then reported;
 * `reloadKey` changes to load again, for example after a collection is created.
 */
export function useCollections(reloadKey: number): Collections {
  const [items, setItems] = useState<CollectionSummary[]>([]);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let current = true;
    const workspaceId = resolveWorkspaceId(process.env.NEXT_PUBLIC_WORKSPACE_ID);
    setFailed(false);
    loadWithRetry(() => listCollections(apiBase(), workspaceId), RETRY_DELAYS_MS)
      .then((found) => current && setItems(found))
      .catch(() => current && setFailed(true));
    return () => {
      current = false;
    };
  }, [reloadKey, attempt]);
  const retry = useCallback(() => setAttempt((value) => value + 1), []);
  return { items, failed, retry };
}
