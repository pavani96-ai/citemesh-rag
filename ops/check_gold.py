"""Check that every evidence quote in a question file is in the stored text of that page.

    python3 ops/check_gold.py evals/agent/questions.json chunks.jsonl

`chunks.jsonl` holds one stored chunk per line: file, page, idx, text. No model is called.
"""

import collections
import json
import sys
import unicodedata
from pathlib import Path


def normalize(text: str) -> str:
    """Fold ligatures and collapse whitespace, so line breaks do not hide a quote."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


def pages(chunks: Path) -> dict[tuple[str, int], str]:
    """Return the text stored for each (file, page)."""
    stored: dict[tuple[str, int], list[str]] = collections.defaultdict(list)
    for line in chunks.read_text(encoding="utf-8").splitlines():
        chunk = json.loads(line)
        stored[(chunk["file"], chunk["page"])].append(chunk["text"])
    return {key: normalize(" ".join(texts)) for key, texts in stored.items()}


def missing(rows: list[dict], stored: dict[tuple[str, int], str]) -> list[str]:
    """Describe each quote that is not on its page, naming the pages that do hold it."""
    problems = []
    for row in rows:
        for proof in row["evidence"]:
            quote = normalize(proof["quote"])
            if quote in stored.get((proof["file"], proof["page"]), ""):
                continue
            found = [p for (f, p), text in stored.items() if f == proof["file"] and quote in text]
            problems.append(f"{row['id']} {proof['file']} p{proof['page']} "
                            f"{proof['quote']!r} found_on={found}")
    return problems


def main() -> None:
    """Print every unsupported quote and exit 1 when there is one."""
    rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    problems = missing(rows, pages(Path(sys.argv[2])))
    quotes = sum(len(row["evidence"]) for row in rows)
    sys.stdout.write("".join(f"{problem}\n" for problem in problems))
    sys.stdout.write(f"{len(rows)} rows, {quotes} quotes, {len(problems)} not found\n")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
