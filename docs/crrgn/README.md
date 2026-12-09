# docs/crrgn/ — the third paper, round 3

Everything for the **Chest Radiology Report Generation Network (CRRGN)** paper lives here. Nothing
outside this folder is modified: `papers/`, `research/`, `docs/wiki/` and `reproduce/` stay exactly as
they were.

This round answers four questions the earlier rounds left open:

1. **Which 2026 training methods should replace the ones in the memo?** → [`techniques/`](techniques/)
2. **What can be reproduced today, and does it reproduce?** → [`code/check_repro.py`](code/check_repro.py)
   and [`reproduce/REPRODUCE.md`](reproduce/REPRODUCE.md)
3. **How does `conformal-worst-class` become the decision module?** → [`code/conformal_decision.py`](code/conformal_decision.py)
4. **What does RL-based prescription generation look like?** → [`prescription/RL-PRESCRIPTION.md`](prescription/RL-PRESCRIPTION.md)

## Read in this order

| # | File | What it is |
|---|---|---|
| 0 | [`CRRGN-METHODS-AND-PLAN.md`](CRRGN-METHODS-AND-PLAN.md) | **The single combined document.** The build plan stage by stage, all 149 papers with intuition/method/architecture/code/use, the code, the ablation ladder, evaluation, and what is on disk. Start here if you want one file. |
| 1 | [`MEMO.md`](MEMO.md) | The paper. Design, losses, guarantees, ablations, milestones. Start at §0. |
| 2 | [`papers/PAPER-LOG.md`](papers/PAPER-LOG.md) | 45 papers in one shape, each with a "use in our paper" line. |
| 3 | [`techniques/SFT-2026.md`](techniques/SFT-2026.md) | New SFT objectives: DFT, ASFT, EAFT, SDFT, EditGRPO, GRASP, AdaOPD. |
| 4 | [`techniques/RL-2026.md`](techniques/RL-2026.md) | GRPO family after GRPO: DAPO, Dr. GRPO, GDPO, GSPO, SAPO, CISPO, G²RPO, JANUSPO, GTPO, MRPO, SC-GRPO, SDPO, SPIRE, OWPO, and DeepSeek's four fixes. |
| 5 | [`techniques/SMALL-MOE-2026.md`](techniques/SMALL-MOE-2026.md) | Small models, MoE, routed LoRA experts, what actually wins at ≤4B. |
| 6 | [`techniques/CONFORMAL-2026.md`](techniques/CONFORMAL-2026.md) | Conformal selection, abstention and risk control, 2026 state. |
| 7 | [`prescription/RL-PRESCRIPTION.md`](prescription/RL-PRESCRIPTION.md) | The decision/prescription module: task, reward, data, evaluation, regulation. |
| 8 | [`reproduce/REPRODUCE.md`](reproduce/REPRODUCE.md) | What was run, what passed, what could not be run here. |

## Layout

```
docs/crrgn/
    README.md                     this file
    MEMO.md                       the paper: design and plan
    CRRGN-METHODS-AND-PLAN.md     the combined plan + papers + code document
    papers/
        PAPER-LOG.md              149 entries, one shape
        papers.bib                BibTeX for 100 of them
        fetch_pdfs.py             fetches open PDFs from the bib
        pdf/                      fetched PDFs + MANIFEST.md
    techniques/
        SFT-2026.md               supervised objectives and SFT/RL hybrids
        RL-2026.md                RL algorithms and DeepSeek methods
        SMALL-MOE-2026.md         small models, MoE, parameter-efficient routing
        CONFORMAL-2026.md         conformal prediction applied to generation
    prescription/
        RL-PRESCRIPTION.md        RL-based next-step generation
    code/
        conformal_decision.py     the multi-label decision module (runs standalone)
        test_conformal_decision.py tests for it (pytest)
        check_repro.py            MultiFusionNet + CNN-O-ELMNet reproduction checks
    reproduce/
        REPRODUCE.md              results of those checks, and what needs data
```

## How this round relates to the earlier ones

| Round | Where | Kept | Changed here |
|---|---|---|---|
| 1 (Dec 7) | `research/reports/RL radiology report generation survey.md` | The skeleton: frozen encoder, cached features, phased training, group RL, conformal gates | Replaced its RL algorithm choices with newer ones, and named the system CRRGN |
| 2 (Dec 8) | `research/research_notes/RL report generation 2026 methods/` | SFT-loss findings (I), DeepSeek methods (J) | Promoted to `techniques/`, with the 2026 papers found since |
| 3 (this) | `docs/crrgn/` | Everything above, plus 30 new papers | Adds the prescription module design, the working conformal code, and reproduction checks |

The name: round 1 called the proposal **CoRe-RGNet**. The user's own term for the network is
**CRRGN — Chest Radiology Report Generation Network**, so that is the name from here on. It is the same
system.

## Two rules that carry through every file

- **`D_design` tunes, `D_cal` sets thresholds, `D_test` is opened once.** This is the validity rule of
  `conformal-worst-class`, and it binds the reward weights too, not only the conformal thresholds.
- **A number is quoted with its source and its protocol.** BLEU-4 from a paper's own split is not
  comparable with BLEU-4 from ReXrank; every table says which it is.

## Status

Research only. No model has been trained, no clinical claim is made, and nothing here is a medical
device. The reproduction checks run on CPU in seconds; the training plan is untested on real data.

## Round 4 (2026-12-08)

The first pass was not complete. A second sweep added **47 papers** across seven axes — test-time
compute and verifiers (T), diffusion and non-autoregressive decoders (K), anatomy and grounding (U),
longitudinal/retrieval/agents (L), the RL frontier (J), efficiency (Q), and evaluation (N) — taking the
log to **124 entries** (77 + 47). Round 5 (below) takes it to **149**.

Four of them change decisions and one is a threat to the headline metric. The reasoning is in
`MEMO.md` §14; the papers are in `papers/PAPER-LOG.md` under the round-4 heading.

| Read this | For |
|---|---|
| `MEMO.md` §14.2 | the decoder, grounding, prior and risk-control decisions that changed |
| `MEMO.md` §14.3 | the length confound and the normal-cohort audit — the thing a reviewer would find |
| `MEMO.md` §14.5 | six new ablation rungs (R1b–R6b) |
| `PAPER-LOG.md` → N1 | HalluCXR, the paper that forces the evaluation rewrite |
| `PAPER-LOG.md` → L1 | CXRMate-2, the closest competitor, which must be positioned against |
