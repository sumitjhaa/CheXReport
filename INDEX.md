# CheXReport — index

One file, one job. This index tells you where every plan, paper log and piece of code lives.
Read it first. Then open only the file it points to.

Last updated: 2026-12-09.

---

## 1. Top-level map

| Folder | What it holds |
|---|---|
| `papers/` | The three source papers (PDF, code, figures, explainers). |
| `reproduce/` | Working re-implementations of the three papers, with tests. |
| `research/` | The survey, the paper draft, the small-model RL study. |
| `docs/` | All research notes, literature sweeps and the wiki. |
| `figures/` | Pictures for the glossary. |
| `scripts/` | Tooling (build the paper inventory, watch a Kaggle run). |
| `rl_acrgnet_out/` | Output from an RL-ACRGNet run. |

Inside `docs/`:

| Folder | What it holds |
|---|---|
| `docs/wiki/` | The wiki: one note per topic (`nodes/`) plus the paper inventory (`papers/`). |
| `docs/crrgn/` | The CRRGN paper: memo, techniques, code, 149-paper log, reproduction notes. |
| `docs/enhancements/` | Literature sweeps (rounds 7-9), gap audit, technique matrix, memo, plan, roadmap, architecture. |

## 2. Plans and roadmaps

Start here for the current plan of work.

| File | What it is |
|---|---|
| `docs/enhancements/9-ROADMAP-PIPELINE.md` | The 12 coded techniques, 7 planned ones, the Kaggle run plan, paper gaps and order of work. |
| `docs/enhancements/10-ARCHITECTURE.md` | Full end-to-end architecture: 12-step pipeline, components, RL loop, Kaggle runtime, config knobs, dataset stats, 5 contributions, evaluation protocol, comparison with 11 prior papers, failure modes. |
| `docs/enhancements/5-PLAN.md` | The plan for the third paper (round 6). |
| `docs/enhancements/4-MEMO.md` | The memo with two addenda (round 6). |
| `docs/enhancements/1-GAP-AUDIT.md` | Gap audit: what is missing against prior work. |
| `docs/enhancements/3-TECHNIQUE-MATRIX.md` | One row per technique: source, target file, verdict, test. |
| `docs/enhancements/README.md` | Index of the enhancements folder. |
| `docs/crrgn/MEMO.md` | The CRRGN paper design, losses, guarantees, ablations, milestones. |
| `docs/crrgn/CRRGN-METHODS-AND-PLAN.md` | The combined plan + 149 papers + code + ablation ladder. |
| `research/smallrl/DESIGN.md` | Design of the small-model RL study. |
| `research/smallrl/PAPER-OUTLINE.md` | Outline of the paper. |
| `research/smallrl/EXPLAINED.md` | Plain-language explainer of the study. |
| `PROGRESS.md` | Current status, done, next, open questions. |
| `PAPERS.md` | Serial-numbered catalog of all 152 papers: architecture, results, findings, use. |

## 3. Literature rounds

Each round adds papers. Read the round file for the papers it added.

| File | Round | What it adds |
|---|---|---|
| `docs/enhancements/2-RESEARCH-LOG.md` | Round 1 | 48 papers, full entries with numbers and use. |
| `docs/enhancements/6-ROUND-7.md` | Round 7 | Cheap RL, reward hacking, preference baselines, decoding, metrics, data, priors, fairness. |
| `docs/enhancements/7-ROUND-8.md` | Round 8 | Seed variance, simple baselines, inference arms, merging, newest objectives. |
| `docs/enhancements/8-ROUND-9.md` | Round 9 | Sub-1B correction, set-distance rewards, RL may fail at 0.6B. |
| `docs/crrgn/papers/PAPER-LOG.md` | Rounds 3-4 | 149 entries, one shape, each with a "use in our paper" line. |

## 4. Papers and literature (where to find them)

There are three paper logs. They overlap but do not duplicate.

| Log | Count | Where | What it is |
|---|---|---|---|
| `docs/crrgn/papers/PAPER-LOG.md` | 149 entries | `docs/crrgn/papers/` | Rounds 3-4. One shape per paper, with "use in our paper". |
| `docs/wiki/papers/INVENTORY.md` | 119 papers | `docs/wiki/papers/` | Built by `scripts/build_kb.py` from the round files. |
| `research/PAPER-INDEX.md` | 221 unique papers | `research/` | Cross-index between the research notes and the freebuff log. Use this to find both write-ups of one paper. |

Supporting files:

| File | What it is |
|---|---|
| `docs/crrgn/papers/papers.bib` | BibTeX for 100 of the 149 papers. |
| `docs/crrgn/papers/pdf/` | 95 fetched PDFs + `MANIFEST.md`. |
| `docs/crrgn/papers/fetch_pdfs.py` | Fetches open PDFs from the bib. |
| `research/build_paper_index.py` | Builds `research/PAPER-INDEX.md`. Run after either log changes. |
| `scripts/build_kb.py` | Builds `docs/wiki/papers/INVENTORY.md`. |
| `research/paper/sync_refs.py` | Builds `research/paper/refs.bib` from own + freebuff bibs. |

Wiki notes on literature:

| Note | What it answers |
|---|---|
| `docs/wiki/nodes/third-paper-survey.md` | Where the third-paper research (72 papers) lives. |
| `docs/wiki/nodes/third-paper-round-6.md` | What the 48-paper audit found and which findings change the design. |
| `docs/wiki/nodes/rrg-competitors-2026.md` | Who else does RL chest X-ray reporting in 2026. |
| `docs/wiki/nodes/rrg-baseline-genealogy.md` | Classical RRG baselines that must be in the main table. |
| `docs/wiki/nodes/technique-integration.md` | For each technique: adopt, adapt, defer or reject, and the test. |
| `docs/wiki/nodes/paper-index.md` | Where a paper is written up across `research/` and `docs/crrgn/`. |

## 5. Code and tests

| Location | What it is | How to run |
|---|---|---|
| `papers/*/code/` | Source code from the three papers. | Read only. |
| `reproduce/` | Re-implementations of the three papers. | `pytest reproduce/tests/` |
| `research/crrgn/` | CRRGN core: rewards, group advantages, conformal layer. | `pytest research/crrgn/test_crrgn_core.py` |
| `docs/crrgn/code/` | Conformal decision module + reproduction checks. | `pytest docs/crrgn/code/` (needs `CONFORMAL_REPO`) |
| `research/smallrl/` | The small-model RL study engine. | `python -m v2.entry STAGE=checks` from `research/smallrl/` |
| `research/smallrl/v2/` | Study as small modules: reward, algos, drivers, evals, checks. | Start at its `README.md`. |
| `research/paper/` | The LaTeX paper draft. | See `research/paper/README.md`. |

Checks for the small-model study:

    cd research/smallrl
    STAGE=checks ~/.venvs/lm/bin/python -m v2.entry

Six assertions, no data, no GPU, about ten seconds.

## 6. Quick find

| I want... | Go to |
|---|---|
| The current plan and order of work | `docs/enhancements/9-ROADMAP-PIPELINE.md` |
| The full architecture | `docs/enhancements/10-ARCHITECTURE.md` |
| What is done and what is next | `PROGRESS.md` |
| A paper by name | `research/PAPER-INDEX.md` |
| All papers read for the third paper | `docs/crrgn/papers/PAPER-LOG.md` |
| The wiki index (one line per topic) | `docs/wiki/INDEX.md` |
| The study design | `research/smallrl/DESIGN.md` |
| The paper outline | `research/smallrl/PAPER-OUTLINE.md` |
| The LaTeX paper | `research/paper/main.tex` |
| The conformal decision code | `docs/crrgn/code/conformal_decision.py` |
| The reward and RL code | `research/smallrl/v2/rewards.py`, `algos.py`, `drivers.py` |
| Dataset facts | `DATASETS.md` |
| Glossary of terms | `GLOSSARY.md` |

## 7. Reading order

For a new reader:

1. `README.md` (this repo's map).
2. `GLOSSARY.md` (jargon).
3. `docs/wiki/INDEX.md` then the notes it points to.
4. `papers/<n>-<name>/EXPLAINED.md` for the three source papers.
5. `docs/enhancements/9-ROADMAP-PIPELINE.md` and `10-ARCHITECTURE.md` for the third paper.
6. `research/smallrl/EXPLAINED.md` for the study.

## 8. Rules that hold across the repo

- `D_design` tunes, `D_cal` sets thresholds, `D_test` is opened once.
- A number is quoted with its source and its protocol.
- No history rewrite: all commits are by Sumit Jha.
- New organized files only; do not delete existing folders.
