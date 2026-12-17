/** Splits an answer into text and citation markers like [1], so each marker can be a button. */

export type AnswerSegment = { kind: "text"; text: string } | { kind: "cite"; id: number };

/** Turn one bracket group such as "1" or "1, 2" into citation segments joined by ", ". */
function citeSegments(group: string): AnswerSegment[] {
  const ids = group.split(",").map((part) => Number(part.trim()));
  return ids.flatMap((id, index) =>
    index === 0
      ? [{ kind: "cite" as const, id }]
      : [{ kind: "text" as const, text: ", " }, { kind: "cite" as const, id }],
  );
}

/** Split the answer at each [n] or [n, m] marker, keeping the text between markers in order. */
export function splitCitations(text: string): AnswerSegment[] {
  const segments: AnswerSegment[] = [];
  let last = 0;
  for (const match of text.matchAll(/\[(\d+(?:\s*,\s*\d+)*)\]/g)) {
    const index = match.index ?? 0;
    if (index > last) {
      segments.push({ kind: "text", text: text.slice(last, index) });
    }
    segments.push(...citeSegments(match[1]));
    last = index + match[0].length;
  }
  if (last < text.length) {
    segments.push({ kind: "text", text: text.slice(last) });
  }
  return segments;
}

/**
 * One line of an answer. Bullet lines start with "*" or "-" and the marker is removed.
 * Markdown heading lines ("## Title") carry their level in `heading` and lose the hashes;
 * a line that is entirely bold ("**Summary**") is treated as a level-3 heading.
 * A Markdown rule line ("---", "***", "___") sets `rule` and has no text.
 */
export interface AnswerLine {
  bullet: boolean;
  text: string;
  heading?: number;
  rule?: boolean;
  table?: string[][];
}

/** A stretch of text: one table (its first row is the header), or everything else as written. */
export type TextBlock = { table: string[][] } | { text: string };

/** The cells of one "| a | b |" line. */
function tableCells(line: string): string[] {
  const inner = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return inner.split(/(?<!\\)\|/).map((cell) => cell.trim().replaceAll("\\|", "|"));
}

/**
 * A "|---|" line. Right under the header any number of dashes counts; further down it takes three
 * or a colon, so a data row of blanks or single dashes is not mistaken for one.
 */
function isDivider(cells: string[], line: number): boolean {
  const marked = cells.filter((cell) => cell !== "");
  const pattern = line === 1 ? /^:?-+:?$/ : /^(-{3,}|:-+:?|-+:)$/;
  return marked.length > 0 && marked.every((cell) => pattern.test(cell));
}

/** Rows of equal width, without the "|---|" lines, which a parsed passage can repeat. */
function tableRows(lines: string[]): string[][] {
  const rows = lines.map(tableCells).filter((row, line) => !isDivider(row, line));
  const width = Math.max(0, ...rows.map((row) => row.length));
  return rows.map((row) => [...row, ...Array<string>(width - row.length).fill("")]);
}

/** Group two or more lines in a row that start with a pipe into a table; keep other text. */
export function textBlocks(text: string): TextBlock[] {
  const groups: { piped: boolean; lines: string[] }[] = [];
  for (const line of text.split("\n")) {
    const piped = line.trim().startsWith("|");
    const last = groups[groups.length - 1];
    if (last && last.piped === piped) {
      last.lines.push(line);
    } else {
      groups.push({ piped, lines: [line] });
    }
  }
  return groups.map(({ piped, lines }) =>
    piped && lines.length > 1 ? { table: tableRows(lines) } : { text: lines.join("\n") },
  );
}

/** Classify one trimmed line as a heading, a bullet, or plain text. */
function toAnswerLine(line: string): AnswerLine {
  if (/^([-*_])(\s*\1){2,}$/.test(line)) {
    return { bullet: false, text: "", rule: true };
  }
  const heading = /^(#{1,6})\s+(.*)$/.exec(line);
  if (heading) {
    return { bullet: false, text: heading[2], heading: heading[1].length };
  }
  const boldLine = /^\*\*([^*]+?):?\*\*:?$/.exec(line);
  if (boldLine) {
    return { bullet: false, text: boldLine[1], heading: 3 };
  }
  const bullet = /^[*-]\s+(.*)$/.exec(line);
  return bullet ? { bullet: true, text: bullet[1] } : { bullet: false, text: line };
}

/** The answer lines of one stretch of text that holds no table. */
function proseLines(text: string): AnswerLine[] {
  return text
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .map(toAnswerLine);
}

/** Split an answer into lines and tables, marking headings and bullet points. */
export function answerLines(text: string): AnswerLine[] {
  return textBlocks(text).flatMap((block) =>
    "table" in block ? [{ bullet: false, text: "", table: block.table }] : proseLines(block.text),
  );
}

/** A run of answer text, bold when the model wrapped it in **double asterisks**. */
export interface EmphasisPart {
  strong: boolean;
  text: string;
}

/** Split text at **bold** spans so they can render as <strong> without raw asterisks. */
export function splitEmphasis(text: string): EmphasisPart[] {
  const parts: EmphasisPart[] = [];
  let last = 0;
  for (const match of text.matchAll(/\*\*(.+?)\*\*/g)) {
    const index = match.index ?? 0;
    if (index > last) {
      parts.push({ strong: false, text: text.slice(last, index) });
    }
    parts.push({ strong: true, text: match[1] });
    last = index + match[0].length;
  }
  if (last < text.length || parts.length === 0) {
    parts.push({ strong: false, text: text.slice(last) });
  }
  return parts;
}
