#!/usr/bin/env python3
"""Check that the paper log, the BibTeX and the combined document agree.

Checks it makes (each prints PASS or FAIL, and any FAIL exits non-zero):

  1. The integer in the `# Paper log: N entries` header equals the number of `### <ID> ·` entries.
  2. No ID appears twice.
  3. Every round-5 ID (Y*, Z*, R24-R28) has exactly one `papers.bib` entry carrying `PAPER-LOG: <ID>`.
  4. Every `PAPER-LOG: <ID>` note in the bib resolves to an entry that exists in the log.
  5. Every round-5 entry has `**Use in CRRGN:**` and `**Caveat:**`, so no entry is a bare title.
  6. Every `arxiv.org/abs/<id>`-style eprint in the bib is a well-formed arXiv identifier.
  7. Every ID the combined document cites inside its round-5 sections exists in the log.
  8. Which bib entries have no PDF in `papers/pdf/`, reported as information, not a failure.

Standard library only; runs in a bare python3 from the repository root.
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # docs/crrgn/
LOG = os.path.join(ROOT, "papers", "PAPER-LOG.md")
BIB = os.path.join(ROOT, "papers", "papers.bib")
DOC = os.path.join(ROOT, "CRRGN-METHODS-AND-PLAN.md")
PDF = os.path.join(ROOT, "papers", "pdf")

ROUND5 = re.compile(r"^(Y\d+|Z\d+|R(2[4-9]|3\d))$")
ARXIV = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")

failures = []


def check(name, ok, detail=""):
    line = ("PASS " if ok else "FAIL ") + name
    print(line + ((" :: " + detail) if detail and not ok else ""))
    if not ok:
        failures.append(name)


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def log_entries(text):
    """(id, heading) for every `### <ID>[ ·] <title>` heading, in order.

    PAPER-LOG.md writes `### W2 REVA-PO: ...`; the combined document writes
    `### N1 · HalluCXR`. Both forms are accepted here.
    """
    out = []
    for match in re.finditer(r"^### ([A-Z]\d+)(?: · |\s+)(.+)$", text, re.M):
        out.append((match.group(1), match.group(2).strip()))
    return out


def bib_entries(text):
    """{key: {note: str, eprint: str}} from `@type{key, ... }` blocks."""
    out = {}
    for block in re.split(r"\n(?=@)", text):
        head = re.match(r"@\w+\{([^,]+),", block.strip())
        if not head:
            continue
        key = head.group(1)
        note = re.search(r"note\s*=\s*\{(.*?)\}\s*\n\}", block, re.S)
        eprint = re.search(r"eprint\s*=\s*\{([^}]*)\}", block)
        out[key] = {
            "note": re.sub(r"\s+", " ", note.group(1)).strip() if note else "",
            "eprint": eprint.group(1).strip() if eprint else "",
        }
    return out


def main():
    log = read(LOG)
    bib_text = read(BIB)
    doc = read(DOC)

    entries = log_entries(log)
    ids = [e[0] for e in entries]
    bib = bib_entries(bib_text)

    # 1 — header count
    header = re.search(r"# Paper log: (\d+) entries", log)
    check("header count matches entries", bool(header) and int(header.group(1)) == len(ids),
          "header says %s, found %d entries" % (header.group(1) if header else "nothing", len(ids)))

    # 2 — duplicates
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    check("no duplicate entry ids", not dupes, "duplicates: " + ", ".join(dupes))

    # 3 — round-5 ids have a bib entry
    r5 = [i for i in ids if ROUND5.match(i)]
    by_note = {}
    for key, meta in bib.items():
        for found in re.findall(r"PAPER-LOG:\s*([A-Z]\d+)", meta["note"]):
            by_note.setdefault(found, []).append(key)
    missing_bib = [i for i in r5 if i not in by_note]
    check("every round-5 id has a bib entry", not missing_bib,
          "missing: " + ", ".join(missing_bib))
    multi = {i: k for i, k in by_note.items() if len({x for x in k}) > 1 and i in r5}
    check("no round-5 id has two bib entries", not multi,
          "; ".join("%s -> %s" % (i, ", ".join(k)) for i, k in multi.items()))

    # 4 — bib notes resolve
    dangling = sorted(i for i in by_note if i not in set(ids))
    check("every bib PAPER-LOG reference resolves", not dangling,
          "dangling: " + ", ".join(dangling))

    # 5 — round-5 entries are complete
    bodies = {}
    for part in re.split(r"^### (?=[A-Z]\d+(?: · |\s))", log, flags=re.M)[1:]:
        head = re.match(r"([A-Z]\d+)", part)
        if head:
            bodies[head.group(1)] = part
    thin = [i for i in r5 if "**Use in CRRGN:**" not in bodies.get(i, "")
            or "**Caveat:**" not in bodies.get(i, "")]
    check("every round-5 entry has Use in CRRGN and Caveat", not thin,
          "incomplete: " + ", ".join(thin))

    # 6 — eprint shape
    bad_eprint = [k for k, v in bib.items() if v["eprint"] and not ARXIV.match(v["eprint"])]
    check("every bib eprint looks like an arXiv id", not bad_eprint,
          "bad: " + ", ".join("%s=%s" % (k, bib[k]["eprint"]) for k in bad_eprint))

    # 7 — every Y/Z/R2x id cited in the combined document exists
    cited = set(re.findall(r"\b([YZ]\d{1,2}|R2[4-9])\b", doc))
    unknown = sorted(i for i in cited if i not in set(ids))
    check("combined doc cites only ids that exist", not unknown,
          "unknown: " + ", ".join(unknown))

    # 8 — PDF coverage (information)
    have = {f.split("__", 1)[0] for f in os.listdir(PDF) if f.endswith(".pdf")} if os.path.isdir(PDF) else set()
    no_pdf = sorted(k for k in bib if k not in have)
    print("INFO %d/%d bib entries have a PDF in papers/pdf/; %d without"
          % (len(bib) - len(no_pdf), len(bib), len(no_pdf)))
    if len(no_pdf) <= 40:
        print("INFO without PDF: " + ", ".join(no_pdf))

    manifest = os.path.join(PDF, "manifest.json")
    if os.path.exists(manifest):
        rows = json.loads(read(manifest))
        fetched = sum(1 for r in rows if r.get("file"))
        print("INFO manifest.json: %d/%d entries fetched" % (fetched, len(rows)))

    print()
    if failures:
        print("FAILED %d check(s)" % len(failures))
        return 1
    print("All checks passed: %d log entries, %d bib entries." % (len(ids), len(bib)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
