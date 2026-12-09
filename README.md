# CheXReport

**Navigation:** [INDEX.md](INDEX.md) — full index of plans, papers, code and tests.

This repo holds study notes on three chest X-ray papers, plus a new research project:
a small-model (sub-1B) reinforcement-learning study for chest X-ray report generation.

## Current project: small-model RL for chest X-ray report generation

Goal: test whether 2025-26 group-RL methods work under 1B parameters for chest X-ray
report generation, and whether RL improves seeing (clinical accuracy) or only wording.
Target: IEEE journal.

- Thesis: small-model RL study (decision-aware thesis dropped).
- Dataset: IU-Xray R2Gen split, 2,069 train / 296 val / 590 test.
- Writer: Qwen3-0.6B-Base, LoRA rank 16. Scorer: base RadGraph (for T4 memory).
- Runs on Kaggle free T4 (30 GPU-h/week).
- Status: canary kernel running; no measured numbers yet.
- Code: `research/smallrl/` and `research/smallrl/v2/`.
- Design: `research/smallrl/DESIGN.md`. Explainer: `research/smallrl/EXPLAINED.md`.
- Paper outline: `research/smallrl/PAPER-OUTLINE.md`.

Progress: see `PROGRESS.md`.

## Three source papers

Three papers by **Saurabh Agarwal, K. V. Arya and Yogesh Kumar Meena**,
explained from zero, with intuition and pictures, alongside their PDFs and code.

1. **[MultiFusionNet](papers/1-multifusionnet/EXPLAINED.md)** — *which disease?* Fuse features of two big CNNs from several depths.
2. **[CNN-O-ELMNet](papers/2-cnn-o-elmnet/EXPLAINED.md)** — *which disease, cheaply, and how severe?* Frozen CNN plus a classifier solved by linear algebra and tuned by evolutionary search.
3. **[RL-ACRGNet](papers/3-rl-acrgnet/EXPLAINED.md)** — *describe it in words.* CNN-LSTM report writer fine-tuned with reinforcement learning.

Common thread: all three reuse ImageNet-pretrained CNNs as frozen feature extractors
and put the new idea on top (fusion head, ELM classifier, RL-trained decoder).

## Key documents

| Document | What it is |
|---|---|
| `INDEX.md` | Full index of plans, papers, code and tests. |
| `PAPERS.md` | Serial-numbered catalog of all 152 papers: architecture, results, findings, use. |
| `PROGRESS.md` | Current status, done, next, open questions. |
| `GLOSSARY.md` | General jargon (X-ray terms, CNNs, metrics, LSTMs, RL). |
| `DATASETS.md` | Every dataset used and how to get it. |
| `CITATIONS.bib` | BibTeX entries for the three papers. |
| `docs/enhancements/9-ROADMAP-PIPELINE.md` | Roadmap: 12 coded techniques, 7 planned, Kaggle run plan, paper gaps. |
| `docs/enhancements/10-ARCHITECTURE.md` | Full architecture: 12-step pipeline, RL loop, config, dataset stats, evaluation, failure modes. |
| `docs/crrgn/README.md` | CRRGN paper (Chest Radiology Report Generation Network): memo, techniques, code, 149-paper log. |
| `docs/wiki/INDEX.md` | Wiki index: one line per topic. |

## Repository map

| Folder | What it holds |
|---|---|
| `papers/` | Three source papers: PDF, code, figures, explainers. |
| `reproduce/` | Re-implementations of the three papers, with tests. |
| `research/` | Survey, paper draft (`research/paper/`), small-model RL study (`research/smallrl/`). |
| `research/smallrl/v2/` | Study as small modules: reward, algos, drivers, evals, checks. |
| `docs/` | All research notes, sweeps and the wiki. |
| `docs/wiki/` | Wiki notes + paper inventory (119 papers). |
| `docs/crrgn/` | CRRGN paper: memo, techniques, code, 149-paper log, repro notes. |
| `docs/enhancements/` | Literature sweeps (rounds 7-9), gap audit, technique matrix, memo, plan, roadmap, architecture. |
| `figures/` | Pictures for the glossary. |
| `scripts/` | Tooling: `build_kb.py`, `kaggle_watch.sh`. |

## Paper logs

Three logs overlap but do not duplicate.

| Log | Count | Where |
|---|---|---|
| CRRGN paper log | 149 entries | `docs/crrgn/papers/PAPER-LOG.md` |
| Wiki inventory | 119 papers | `docs/wiki/papers/INVENTORY.md` |
| Cross-index | 221 unique papers | `research/PAPER-INDEX.md` |

## Code and tests

| Location | What it is | How to run |
|---|---|---|
| `papers/*/code/` | Source code from the three papers. | Read only. |
| `reproduce/` | Re-implementations with tests. | `pytest reproduce/tests/` |
| `research/crrgn/` | CRRGN core: rewards, group advantages, conformal layer. | `pytest research/crrgn/test_crrgn_core.py` |
| `docs/crrgn/code/` | Conformal decision module + repro checks. | `pytest docs/crrgn/code/` (needs `CONFORMAL_REPO`) |
| `research/smallrl/` | Small-model RL study engine. | `python -m v2.entry STAGE=checks` from `research/smallrl/` |

Checks for the study (six assertions, no data, no GPU, ~10 seconds):

    cd research/smallrl
    STAGE=checks ~/.venvs/lm/bin/python -m v2.entry

## Viewing

Diagrams in ` ```mermaid ` blocks render on GitHub.
In VS Code, install the *Markdown Preview Mermaid Support* extension.
All other pictures are plain PNG or SVG files.

## Sources

| # | Paper | Published | PDF | Code |
|---|---|---|---|---|
| 1 | MultiFusionNet | Soft Computing 2024 | arXiv 2401.00728, CC BY 4.0 | official: HAIx-Lab/MultiFusionNet @ 9fc1bec |
| 2 | CNN-O-ELMNet | IEEE TMI 43(12) 2024 | publisher, personal use only | no official code |
| 3 | RL-ACRGNet | arXiv 2606.02035, 2026 | arXiv v1, CC BY 4.0 | none public |

Figures from papers 1 and 3 are CC BY 4.0. Paper 2 pictures were drawn for these notes.

## Rules

- `D_design` tunes, `D_cal` sets thresholds, `D_test` is opened once.
- A number is quoted with its source and its protocol.
- No history rewrite: all commits are by Sumit Jha.
- New organized files only; do not delete existing folders.
