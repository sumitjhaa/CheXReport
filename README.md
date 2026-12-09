# CheXReport: study notes on three chest X-ray papers

**Start here for navigation:** [INDEX.md](INDEX.md) — the full index of plans, papers, code and tests.

Three papers by **Saurabh Agarwal, K. V. Arya and Yogesh Kumar Meena**, explained from zero, with intuition and pictures, alongside their PDFs and the code that exists for them.

## Start here

1. **[GLOSSARY.md](GLOSSARY.md)**: the general jargon (X-ray terms, CNNs, metrics, LSTMs, reinforcement learning). Read it first, or keep it open beside the papers.
2. **[MultiFusionNet](papers/1-multifusionnet/EXPLAINED.md)**: *which disease?* Fuse the features of two big CNNs, taken from several depths.
3. **[CNN-O-ELMNet](papers/2-cnn-o-elmnet/EXPLAINED.md)**: *which disease, cheaply, and how severe?* A frozen CNN plus a classifier solved by linear algebra and tuned by an evolutionary search.
4. **[RL-ACRGNet](papers/3-rl-acrgnet/EXPLAINED.md)**: *describe it in words.* A CNN–LSTM report writer fine-tuned with reinforcement learning.
5. **[DATASETS.md](DATASETS.md)**: every dataset the papers use, and how to get each one.
6. **[CITATIONS.bib](CITATIONS.bib)**: BibTeX entries for citing the three papers.

## How the three papers connect

```mermaid
flowchart LR
    A["MultiFusionNet · 2024<br/>Soft Computing<br/>which disease?<br/>2 CNNs × 4 depths fused"] --> B["CNN-O-ELMNet · 2024<br/>IEEE TMI<br/>which disease, cheaply? how severe?<br/>frozen CNN + ICA-tuned ELM"]
    B --> C["RL-ACRGNet · 2026<br/>arXiv<br/>describe it in words<br/>CNN–LSTM + actor–critic RL"]
```

**The common thread:** all three reuse ImageNet-pretrained CNNs as frozen feature extractors and put their new idea in what sits on top:

| Paper | What sits on top of the frozen CNN |
|---|---|
| MultiFusionNet | a fusion head |
| CNN-O-ELMNet | a classifier trained without backpropagation |
| RL-ACRGNet | a text decoder trained with reinforcement learning |

Each paper also leads into the next:
- MultiFusionNet's future work names lung cancer, TB and pneumothorax, the tasks CNN-O-ELMNet then takes on.
- MultiFusionNet's related work already cites a CNN whose classifier is a metaheuristic-tuned ELM (Wu et al., 2021).
- RL-ACRGNet names the other two as its foundation, together with a fourth paper by the group that these notes don't cover: CXR-Net (Agarwal & Arya, *Expert Systems*, 2024).

A second thread: each paper's headline numbers need a careful second look, and each explainer has a *Reading it critically* section for that.

## How this folder is organised

**One file, one job.** Every paper folder has the same shape, so you can read any paper the same way. That shared shape is the "polymorphic" part.

```
README.md                 navigate (this file)
GLOSSARY.md               define the general terms
DATASETS.md               list the datasets and how to get them
CITATIONS.bib             cite the papers
figures/                  pictures for the glossary (anatomy, lobes vs zones)
papers/<n>-<name>/
    paper.pdf             the source
    EXPLAINED.md          explain the paper
    figures/              figN-*.png = crops from the paper · intuition-*.svg = drawn for these notes
    code/                 the code; code/SOURCE.md says where it came from (or that none exists)
```

Every `EXPLAINED.md` has the same ten sections, so you can jump straight to the same part of any paper:

1. TL;DR
2. Jargon this paper introduces
3. The problem
4. The big idea
5. How it works
6. Data and training
7. Results
8. Reading it critically
9. Code map
10. Check yourself

## Sources

| # | Paper | Published | PDF in this folder | Code in this folder |
|---|---|---|---|---|
| 1 | MultiFusionNet | *Soft Computing* 2024, [doi:10.1007/s00500-024-09901-x](https://doi.org/10.1007/s00500-024-09901-x) | arXiv preprint [2401.00728](https://arxiv.org/abs/2401.00728), CC BY 4.0 | **official**: [HAIx-Lab/MultiFusionNet](https://github.com/HAIx-Lab/MultiFusionNet) @ `9fc1bec`, Apache-2.0. Partial: only the ResNet half. |
| 2 | CNN-O-ELMNet | *IEEE TMI* 43(12) 2024, [doi:10.1109/TMI.2024.3416744](https://doi.org/10.1109/TMI.2024.3416744) | publisher version, © IEEE, personal use only, **kept out of git** by `.gitignore` | **no official code**; an unofficial, simplified third-party version ([atheeq2003/…](https://github.com/atheeq2003/Optimized-DLFramework-Lung-Disease-Classification-Severity-Assessment) @ `eb2e460`, GPL-3.0) |
| 3 | RL-ACRGNet | arXiv [2606.02035](https://arxiv.org/abs/2606.02035), 2026 | arXiv v1, CC BY 4.0 | **none public** (searched 2026-12-07) |

Figures cropped from papers 1 and 3 are © the authors, used under CC BY 4.0. Paper 2's pictures were drawn for these notes.

## Viewing

The diagrams in ` ```mermaid ` blocks render on GitHub. In VS Code, install the *Markdown Preview Mermaid Support* extension. All other pictures are plain PNG or SVG files.

## Map of the repository

| Folder | What it holds |
|---|---|
| `papers/` | The three source papers, their PDFs, figures, code and the zero-to-hero explainers. |
| `reproduce/` | Working re-implementations of MultiFusionNet, CNN-O-ELMNet and RL-ACRGNet, with tests. |
| `research/` | The survey, the paper draft (`research/paper/`) and the small-model RL study (`research/smallrl/`). |
| `research/smallrl/v2/` | The study as small modules: reward, algorithms, drivers, evaluation, checks. Start at its `README.md`. |
| `docs/enhancements/` | Three literature sweeps (119 arXiv papers), the technique matrix, the memo and the plan. |
| `docs/wiki/` | The wiki: one note per topic, plus `docs/wiki/papers/` for the paper inventory. |
| `docs/crrgn/` | The CRRGN design memo, its code and the 149-entry paper log. |
| `scripts/` | Tooling: `build_kb.py` builds the paper inventory; `kaggle_watch.sh` watches one kernel run. |

Run the checks in `research/smallrl/v2` with `python -m v2.entry STAGE=checks` from that folder: six
assertions, no data, no GPU, about ten seconds.
