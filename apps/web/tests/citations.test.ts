/**
 * Unit tests for splitting an answer into lines, headings, rules, and citations. Run with
 * `npm test`.
 */

import assert from "node:assert/strict";
import { test } from "node:test";

import { answerLines, splitCitations, textBlocks } from "../lib/citations";

test("a Markdown rule line becomes a rule, not text", () => {
  const lines = answerLines("Intro\n---\n***\n___\nNext");
  assert.deepEqual(
    lines.map((line) => (line.rule ? "rule" : line.text)),
    ["Intro", "rule", "rule", "rule", "Next"],
  );
});

test("a dash bullet is still a bullet, and a short dash run stays text", () => {
  const [bullet, dashes] = answerLines("- item\n--");
  assert.deepEqual(bullet, { bullet: true, text: "item" });
  assert.equal(dashes.rule, undefined);
});

test("headings keep their level and lose the hashes", () => {
  const [heading] = answerLines("## What it is");
  assert.deepEqual(heading, { bullet: false, text: "What it is", heading: 2 });
});

test("citation groups split into one marker per number", () => {
  const segments = splitCitations("See [1, 2].");
  assert.deepEqual(segments, [
    { kind: "text", text: "See " },
    { kind: "cite", id: 1 },
    { kind: "text", text: ", " },
    { kind: "cite", id: 2 },
    { kind: "text", text: "." },
  ]);
});

test("lines that start with a pipe become one table, without the divider lines", () => {
  const lines = answerLines("Scores:\n| Model | MedQA |\n|---|---:|\n| Ours | 43.6 [1] |\nEnd.");
  assert.deepEqual(lines, [
    { bullet: false, text: "Scores:" },
    { bullet: false, text: "", table: [["Model", "MedQA"], ["Ours", "43.6 [1]"]] },
    { bullet: false, text: "End." },
  ]);
});

test("a passage's uneven table rows are padded and its other text is kept as written", () => {
  const blocks = textBlocks("Before\n  indented\n |  | Bench\n | --- | ---\n| A | 1 | 2 |\n| alone");
  assert.deepEqual(blocks, [
    { text: "Before\n  indented" },
    { table: [["", "Bench", ""], ["A", "1", "2"], ["alone", "", ""]] },
  ]);
  assert.deepEqual(textBlocks("|x| is the length."), [{ text: "|x| is the length." }]);
});

test("an escaped pipe stays inside its table cell", () => {
  assert.deepEqual(textBlocks("| name | n |\n|---|---|\n| a\\|b | 1 |"), [
    { table: [["name", "n"], ["a|b", "1"]] },
  ]);
});

test("a row of blanks or single dashes is data, not a divider", () => {
  assert.deepEqual(textBlocks("| a | b |\n|:---|---:|\n| - | - |\n|  |  |"), [
    { table: [["a", "b"], ["-", "-"], ["", ""]] },
  ]);
  assert.deepEqual(textBlocks("| a | b |\n|--|-|\n| 1 | 2 |"), [
    { table: [["a", "b"], ["1", "2"]] },
  ]);
});
