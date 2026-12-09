# The LaTeX paper draft: build, references, and traps (2026-12-08)

**Where it is.** `research/paper/`. Its `README.md` covers the build, the honesty rules and the pre-submission checklist. The draft is the decision-aware proposal (see [[decision-aware-thesis]]) written up in IEEEtran journal format. Every result is a `\tbd` placeholder.

## Traps that took several steps to find (all checked on 2026-12-08)
- **IEEEtran.bst prints every `note` field and ignores `eprint`.**
  - freebuff's notes are research annotations, and one contained a bare `_` that crashed XeTeX.
  - `sync_refs.py` therefore moves notes to `annote` (keeping any note that contains TODO), and adds `howpublished = {arXiv:ID}` where nothing else would print.
- **freebuff's bib has defects; its file is left untouched.**
  - 72 of 125 entries had no author. 41 were filled from the arXiv API, Crossref and ACL Anthology `.bib` endpoints, with sources recorded in `refs-authors.json`.
  - ICLR proceedings entries have no API, so they stay empty.
  - Names written as `"Zhang, and others"` make IEEEtran fail. Fixed in the copy.
  - Crossref does not know two of its DOIs: `clarifid2026` (the PDF says arXiv:2507.17234) and `rlselector2026`.
- **Tectonic runs XeTeX.** IEEEtran's Times (`ptm`) does not exist under TU encoding, so bold silently falls back to Latin Modern. `main.tex` loads TeX Gyre Termes by file name inside `\ifXeTeX`; pdfLaTeX (Overleaf) is unaffected.
- **The paper's one-line descriptions of other papers were wrong five times** when written from memory: REVA-PO, CLARIFID (it decodes findings first, not the impression), UniRG, the GPT-4o follow-up study, and RS-GRPO (`steprs2026` is the diffusion-LLM variant; `rsgrpo2026` is the risk-seeking GRPO). Checking each description against the PAPER-LOG "What it does" line or the arXiv abstract caught all five.
- **CXRMate-RRG24 is arXiv 2408.03500.** Note B5 had linked 2406.13181, which is CXRMate-ED. Fixed in note B5 and in the index.
- **HalluCXR quotes were verified in the PDF:** the chest-tube sentence, the 61.9–82.3% rates, "normal radiographs attract the most severe errors", and the length result (AUC up to 0.908).
- **Calibration sizes, computed with Python:**
  - the marginal per-class bound needs n_a ≥ 1/α − 1, which is 19 at α = 0.05;
  - the simultaneous version (binomial tail plus a union bound over 8 classes, δ = 0.1) needs (1 − α)^n ≤ δ/8, which is 86 at α = 0.05.

## Unverified
- The FDA 2026 CDS guidance title, and the URL of the "LoRA Without Regret" blog post (both are hand entries marked TODO).
- Qwen3.5-2B as the base model, which has no technical report. The fallback, Qwen3-VL-2B, is cited.
