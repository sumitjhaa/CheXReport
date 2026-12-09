"""Build the paper inventory for the knowledge base.

Reads the three research round files, takes every arXiv link, and writes one row per paper:
id, short name (the link text), the rest of the row (method and numbers, trimmed), and the round it came from.
Nothing is invented: a row is what the round file says, minus the prose.

    python scripts/build_kb.py            # writes knowledge/papers/INVENTORY.md

Run it after any edit to the round files; it is idempotent.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ["enhancements-2026-12/2-RESEARCH-LOG.md", "enhancements-2026-12/6-ROUND-7.md",
           "enhancements-2026-12/7-ROUND-8.md"]
OUT = ROOT / "knowledge/papers/INVENTORY.md"
# [Name](https://arxiv.org/abs/2402.03300) rest-of-row
ROW = re.compile(r"\[([^\]]+)\]\(https?://arxiv\.org/(?:abs|html|pdf)/([0-9]{4}\.[0-9]{4,5})[^)]*\)(.*)")


def clean(text: str) -> str:
    text = re.sub(r"\*\*|`|\|", "", text)
    text = re.sub(r"\s+", " ", text).strip(" .;")
    return text


def main() -> None:
    seen, rows = {}, []
    for rel in SOURCES:
        path = ROOT / rel
        for line in path.read_text().splitlines():
            m = ROW.search(line)
            if not m:
                continue
            name, ident, rest = clean(m.group(1)), m.group(2), clean(m.group(3))
            # A table row ends at the next cell; a sentence ends at the next full stop.
            text = (rest.split("|")[0] if line.strip().startswith("|") else rest.split(". ")[0])[:220]
            if ident in seen:
                seen[ident]["rounds"].add(path.stem)
                continue
            entry = {"id": ident, "name": name, "text": text, "rounds": {path.stem}}
            seen[ident] = entry
            rows.append(entry)
    rows.sort(key=lambda r: float(r["id"]))
    lines = ["# Paper inventory (generated)", "",
             f"{len(rows)} unique arXiv papers from the three research rounds. "
             "`scripts/build_kb.py` regenerates this file; do not edit it by hand.", "",
             "| arXiv | Name | What it does, from the round file | Round |",
             "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| [{r['id']}](https://arxiv.org/abs/{r['id']}) | {r['name']} | {r['text']} | "
                     f"{', '.join(sorted(r['rounds']))} |")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} papers -> {OUT.relative_to(ROOT)}")
    dup = [r["id"] for r in rows if len(r["rounds"]) > 1]
    print(f"cross-round duplicates merged: {len(dup)} {dup}")


if __name__ == "__main__":
    main()
