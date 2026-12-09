# Research for the third paper: a smaller, safer RL report generator

A literature survey (December 2026) for the paper after [RL-ACRGNet](../papers/3-rl-acrgnet/EXPLAINED.md). Its goals:
- smaller models on the latest architectures, with mixture-of-experts (MoE) and better retention
- small models for the easy cases
- a conformal decision module, built on your conformal-worst-class project
- next-step advice for a clinician to approve
- the latest parameter-efficient RL

## Start here

0. **[The decision-aware proposal](reports/Decision-aware%20RL%20for%20actionable%20reports.md)** (2026-12-08, current): the paper's thesis. Reports are rewarded for leading to the right next step, next-step recommendations are generated from the report text, and missed actions are bounded with conformal prediction. It supersedes the thesis of both earlier memos and lists what it cuts (§9). Its evidence trail is the [novelty check](research_notes/Decision-aware%20RL%20novelty%20check/novelty-check.md).
0b. **[The paper draft](paper/README.md)** (2026-12-08): the proposal written up as a full IEEE-format paper. Every section is drafted; every result is a placeholder until the experiments run. Its README says how to build, check and finish it.
1. **[The paper index](PAPER-INDEX.md)**: every paper from this folder and from `docs/crrgn/`, one row each. The two logs reuse ID letters for different themes, so look papers up here. Rebuild it with `python3 research/build_paper_index.py`.
2. **[The round-1 memo](reports/RL%20radiology%20report%20generation%20survey.md)**: what beats RL-ACRGNet, the 2024–2026 trends, and the round-1 design. Section 9 is the table of every round-1 paper.
3. **[The paper log](research_notes/RL%20radiology%20report%20generation%20survey/)**: one file per theme, with every paper written up in the same shape.

| File | Theme | Question it answers |
|---|---|---|
| `A-rl-report-generation.md` | RL and preference training for report generation | Which RL recipe and which reward? |
| `B-sota-models-metrics.md` | Best current report generators, leaderboards, clinical metrics | What beats RL-ACRGNet, and how should it be scored? |
| `C-rl-algorithms.md` | RL algorithms for LLMs and VLMs, training frameworks | GRPO or something newer? Which trainer? |
| `D-small-models-moe.md` | Small LLMs and VLMs, MoE, routing | Which decoder? How do easy cases reach a small model? |
| `E-vision-encoders.md` | Chest X-ray encoders and modern CNNs | What replaces the frozen ImageNet DenseNet? |
| `F-peft-retention.md` | LoRA and other parameter-efficient fine-tuning, forgetting, distillation | How do we adapt cheaply without forgetting? |
| `G-conformal-uq.md` | Conformal prediction and uncertainty | How does the conformal-worst-class work carry over? |
| `H-agents-decision.md` | Agents, tool use, next-step advice, regulation | What may the decision module output, and how do we test it? |

## Every paper entry has the same shape

Each entry has seven fields:
- **Ref**
- **Verified**
- **What it does**
- **Key numbers**
- **Size / cost**
- **Use in our paper**
- **Caveats**

An ID is the theme letter plus a rank. For example, A1 is the most important paper on RL for report generation.

Each file ends with three lists:
- **Checked, not kept:** every other paper that was looked at, and why it was dropped
- **Takeaways for the design**
- **Gaps**

## How far to trust it

- **How it was made.** Eight themed searches ran on 2026-12-07. Each kept paper was opened at its arXiv, venue, model-card or repo page, and anything that wasn't opened is marked **UNVERIFIED**.
- **Numbers.** Every number was copied from its source along with its table or section. Check the source again before you quote a number in the paper.
- **Decisions agreed on 2026-12-07:**
  - "Prescription" means next-step advice (follow-up imaging, tests, referrals) for a clinician to approve, not medication.
  - Compute is unknown, so the design targets one 24 GB GPU and shows how it scales up.

## Layout

```
research/
    README.md                 navigate (this file)
    PAPER-INDEX.md            list every paper in both logs (generated)
    build_paper_index.py      rebuild PAPER-INDEX.md
    reports/                  the memos, one per research round
    paper/                    the LaTeX paper draft (build: tectonic main.tex)
    crrgn/                    the paper's equations as code, one test per claim (python -m pytest research/crrgn)
    research_notes/           the paper logs behind each memo, one folder per round
```

To extend the survey later, add a new round: a new folder in `research_notes/` and a new memo in `reports/`. Leave earlier rounds unchanged, so each memo still matches its notes.
