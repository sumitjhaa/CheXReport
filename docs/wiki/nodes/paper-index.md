# Finding a paper across both logs

**Use `research/PAPER-INDEX.md`.** It has one row per unique paper, listing its rounds 1–2 ID (`research/`), its rounds 3–5 ID (`docs/crrgn/`) and whether a PDF is on disk. Rebuild it after either log changes:

```
python3 research/build_paper_index.py
```

**Why it exists.** The two logs reuse ID letters for different themes, so an ID alone is ambiguous:

| Letter | research/ means | docs/crrgn/ means |
|---|---|---|
| C | RL algorithms | conformal methods |
| D | small models and MoE | decoders |
| J | DeepSeek | the RL frontier |
| K | landmark small models | diffusion decoders |
| L | RL next-step advice | longitudinal, retrieval, agents |

R, T and W collide too. Checked by listing the heading prefixes in both logs on 2026-12-08. **Cite by link, never by bare ID.**

**How rows are merged:**
1. Rows merge on the arXiv ID, the DOI or the URL in the entry's Ref line.
2. A freebuff entry with no link takes the identifier from `papers.bib`, whose `PAPER-LOG: <id>` note names exactly one log entry each (checked).
3. A row that still has no link merges by method name, but only when exactly one other row matches.
4. Rows left with no identifier (claims, model cards) may still duplicate another row.

**Counts on 2026-12-08, after freebuff round 5 finished:** 254 entries, 221 unique papers, 27 written up in both logs, and 93 of the 95 PDFs mapped (the other 2 are the group's own papers).

**The PDFs are genuine.** All 95 in `docs/crrgn/papers/pdf/` match their claimed titles on page 1. Checked by script with pypdf on 2026-12-08: at least 0.87 word overlap each, the lowest ones because of superscripts such as H²-MRG. The 30 bib entries without a PDF were not checked. Freebuff's `docs/crrgn/code/check_paperlog.py` checks that the log and the bib agree (8 of 8 pass); it is read-only.
