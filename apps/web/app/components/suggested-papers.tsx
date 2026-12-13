/**
 * The arXiv papers a Query Mesh answer suggests. Nothing is added until the user ticks papers and
 * asks for them; each then shows what happened to it.
 */

import { useState } from "react";

import {
  type AddOutcome,
  type SuggestedPaper,
  addOutcomeNote,
  addPapers,
  gatewayBase,
} from "../../lib/research-stream";

/** True when this paper is in the collection or on its way, so it cannot be picked again. */
function settled(outcome: AddOutcome | undefined): boolean {
  return outcome === "queued" || outcome === "already_held";
}

export function SuggestedPapers({ collectionId, papers }: {
  collectionId: string;
  papers: SuggestedPaper[];
}) {
  const [picked, setPicked] = useState<string[]>([]);
  const [outcomes, setOutcomes] = useState<Record<string, AddOutcome>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (papers.length === 0) {
    return null;
  }

  /** Tick or untick one paper. */
  function toggle(id: string): void {
    setPicked((previous) =>
      previous.includes(id) ? previous.filter((item) => item !== id) : [...previous, id],
    );
  }

  /** Ask for the ticked papers and show what happened to each. */
  async function add(): Promise<void> {
    setBusy(true);
    setError(null);
    try {
      const body = { collection_id: collectionId, arxiv_ids: picked };
      const results = await addPapers(gatewayBase(), body);
      setOutcomes((previous) => ({
        ...previous,
        ...Object.fromEntries(results.map((result) => [result.arxiv_id, result.outcome])),
      }));
      setPicked([]);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The papers could not be added.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <fieldset className="suggested-papers">
      <legend>Suggested papers</legend>
      <ul>
        {papers.map((paper) => (
          <li key={paper.arxiv_id}>
            <label className="check-row">
              <input
                type="checkbox"
                checked={picked.includes(paper.arxiv_id)}
                disabled={busy || settled(outcomes[paper.arxiv_id])}
                onChange={() => toggle(paper.arxiv_id)}
              />
              <span>
                {paper.title}{" "}
                <a href={paper.url} target="_blank" rel="noreferrer">
                  arXiv:{paper.arxiv_id}
                </a>
              </span>
            </label>
            {outcomes[paper.arxiv_id] ? (
              <p className="session-note" role="status">
                {addOutcomeNote(outcomes[paper.arxiv_id])}
              </p>
            ) : null}
          </li>
        ))}
      </ul>
      {error ? <p role="alert">{error}</p> : null}
      <button
        type="button"
        className="button-primary"
        disabled={busy || picked.length === 0}
        onClick={() => void add()}
      >
        {busy ? "Adding…" : "Add selected papers"}
      </button>
    </fieldset>
  );
}
