# Gap audit: the repo and the paper, 2026-12-09

Ranked by what blocks the paper. Every gap names the file that shows it.

---

## A. Blocking gaps (the paper cannot be finished until these close)

### A1. The paper on disk is not the current thesis

| | |
|---|---|
| **What the paper is** | `research/paper/main.tex`: *"Does the Report Lead to the Right Next Step? Decision-Aware RL for Chest X-ray Reports and Next-Step Recommendations"*. MIMIC-CXR + MIMIC-IV, actionability gap, conformal action sets. |
| **What the thesis is** | `PROGRESS.md`, decided 2026-12-08: the **small-model RL study** on IU-Xray, free Kaggle T4s, seven RL objectives, seeing-vs-wording controls. Design in `research/smallrl/DESIGN.md`. |
| **Consequence** | The draft's §3–§5 assume MIMIC-IV realised outcomes, four-way patient splits and an annotation study. None of these exist on IU-Xray, and PhysioNet access is unconfirmed. |
| **Fix** | Write the study paper from `research/smallrl/PAPER-OUTLINE.md`. Keep the decision-aware draft as a second paper; its §2 (related work), §6 (conformal propositions) and Appendix A are reusable almost unchanged. |

### A2. No measured number anywhere

- `research/paper/sections/6-results.tex` has 204 `\tbd` markers. `check_paper.py` counts them and passes,
  which is correct: it checks structure, not content.
- `research/smallrl/` has code, tests and a split file, and no run has finished. `PROGRESS.md` says the
  Kaggle probe `smallrl-probe-t4` is outstanding.
- **Fix order:** T4 probe → precision default → one SFT run → one RL run. The last one decides whether the
  paper has its story at all.

### A3. The fp16 `inf` on the T4 is unresolved

From the wiki (`docs/wiki/nodes/small-model-rl-study.md`, 2026-12-09): SmolLM2-360M hit `inf` at layer 30
on the first SFT step with fp16 weights **and** with fp32 weights + autocast, in CUDA. On Apple hardware the
same model stays finite. So the failure is CUDA-specific and the suspect (unconfirmed) is cuBLAS fp16
reduced-precision reduction.

| Consequence | If it is cuBLAS | If it is the model or the data |
|---|---|---|
| Fix | `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False`, already in the probe | Drop SmolLM2; use Qwen3-0.6B-Base as the small decoder |

Either way the answer is one probe run, and it also gives the cost per RL run, which sets the whole
2–4 week budget. **This is gap #1 in practice.**

### A4. Two tracks that never touch

`docs/crrgn/` (CRRGN: conformal module, routed LoRA experts, prescription agent, 149-paper log) and
`research/smallrl/` (the actual study) share no code and no data path.

- `docs/crrgn/code/conformal_decision.py` (441 lines, tested) never sees a `smallrl` score.
- `smallrl.py` has no conformal layer, no routed experts, no router, no retention audit, no next-step
  module. Its `ALGOS` has the seven RL objectives and nothing else.
- **Fix:** one adapter module that takes the `smallrl` finding head's cached scores into
  `FindingBands.fit/classify`. That is roughly 100 lines and it is the bridge that turns two documents
  into one paper. See `5-PLAN.md` step 6.

---

## B. Missing evidence (does not block writing, blocks acceptance)

### B1. No baseline row that a reviewer will accept as fair

`research/smallrl/PAPER-OUTLINE.md` T1 lists "RL-ACRGNet re-implemented" plus published 2–8B models.
Problem: published models are quoted from different splits. `rrg-baseline-genealogy` already says which
numbers are second-hand.

- Missing: at least two **re-run** classical baselines on the same R2Gen split (R2Gen and one of
  KiUT/METransformer/PPKED). Reported accuracy from a paper's own split cannot sit in the same table.
- Missing: the floors are in the code (`floor_reports`) but there is no table row for them in the outline.

### B2. Reward and metric overlap is not yet resolved

`smallrl` rewards CheXbert and RadGraph, and evaluates CheXbert and RadGraph. `PAPER-OUTLINE.md` says
GREEN and RaTEScore are held out, but at 360M–1.7B parameters GREEN costs a second judge model and
RaTEScore is not in the code.

- Fix: add RaTEScore (cheap, BERT-based) and treat CheXbert/RadGraph as *secondary* rows only.

### B3. Retention is claimed in the objectives, absent in the code

The user's objective list says "better retention". `smallrl` measures no retained skill.

- Missing: a held-out general-text check before and after RL (for example NLL on a fixed general corpus,
  or a small instruction set), reported as **worst-1 drop**.
- The 2026 evidence says the mean hides the collapse: report worst-1 and worst-3 (see `2-RESEARCH-LOG.md`
  §2, entries `Plasticity-vs-Rigidity` and `PEFT-RLVR`).

### B4. Statistical plan is thin

Three seeds is stated. Missing: paired bootstrap against SFT is in `smallrl`, but the paper does not say
how a 3-seed spread is reported, or what counts as a difference given that spread.

- Fix: report mean ± s.d. over seeds and the paired bootstrap CI; pre-register the margin.

---

## C. Missing coverage of 2026 literature (the paper would be out of date)

The draft's §2 cites work to 2026-12-08. This round found 45 papers, 20 of which change a choice.

| The claim in the repo | The 2026 work that now sits next to it |
|---|---|
| "No reward scores the decision a report induces" | Mostly holds. `DobicVLM` (2607.18988) rewards structure + anatomy + a referral-ish checklist, and its referral quality **fell** under GRPO. Cite it, and add an explicit referral metric. |
| "Small + RL competes" (CXRMate-RRG24 0.2B) | Now supported by three more: `OraPO` (3B, 1K samples, RL only), `SDR` (2B/4B set-distance GRPO), `EditGRPO` (3B beats MAIRA-2 7B). |
| Reward = token or entity F1 | `SDR` (2606.00440) shows the **set-distance** reward beats exact-match GRPO by +6.8 BERTScore / +7.8 RadGraph, and that exact-match GRPO can score **below SFT** at 2B. This is the single most reusable finding of the round. |
| One reward term per aspect, summed | `DARA`, `SA-MRPO`, `CorrGRPO`, `RDPO`, `MRTPO` all show per-term normalisation (GDPO) is **not the end**. Saturated objectives still drown the others. |
| Length as a penalty term | `QGLAS`, `LACONIC`, `GR³`, `Leash`, `ALP` make length a **controlled variable** with a guarantee. Cheaper and better evidenced than a fixed penalty. |
| Group mean baseline is fine | `VCPO`, `Shrinkage baselines`, `Variance-aware baselines`: the group mean is not the minimum-variance baseline. A free win at small scale, where variance is the whole problem. |
| LoRA is the cheap default | `PEFT-RLVR` (12 methods) finds **DoRA/AdaLoRA beat standard LoRA under RLVR**, and SVD-initialised LoRA collapses. One config change. |
| Conformal per-class control transfers | `2608.18193`: per-organ CRC control holds in-distribution and **breaks on 7 of 12 organs** under site transfer. `2606.20115`: pooled federated CRC violates coverage at **40% of institutions**. This is the reviewer's counter-argument to the current §6 guarantees, and it must be answered with a per-site audit. |

---

## D. Code-level gaps, in `research/smallrl/smallrl.py`

Read from the file on 2026-12-09. `ALGOS` keys are `scst, rloo, grpo, drgrpo, dapo, gspo, cispo`.

| Missing | Evidence it matters | Size of fix |
|---|---|---|
| Set-distance reward (Chamfer/Hausdorff over sentence sets) | `SDR` 2606.00440 | ~40 lines; the frozen sentence encoder is the only new dependency |
| DoRA / AdaLoRA option for the LoRA adapter | `PEFT-RLVR` 2512.23165 | config flag |
| Shrinkage or dropout baseline for the advantage | 2511.03710, 2511.23310 | ~15 lines in `group_advantages` |
| Length control as a dual variable | `LACONIC` 2602.14468, `QGLAS` 2609.34718 | ~25 lines |
| Multi-reward density correction | `DARA` 2610.00574, `SA-MRPO` 2608.16072 | ~30 lines in `combine_rewards` |
| Retention audit (general-text NLL, worst-drop) | objective list; 2607.12048 | ~40 lines, one extra eval set |
| Conformal layer on cached scores | `docs/crrgn/code/conformal_decision.py` exists | ~100 lines adapter |
| Routed LoRA experts (the MoE arm) | `MedQwen` 2604.01310 | ~150 lines, or defer: it is an ablation, not a headline |
| Next-step / decision module | objective list | separate module; not needed for paper 3's main table |

**What is already good, and should not be touched:** `logits_to_keep` (memory), one loss with flag rows
(clean ablation), per-term GDPO normalisation (`combine_rewards`), the seeing checks
(`seeing_checks`: visual benefit, label flip, blank image), the floors, and the NaN-safe NLL.

---

## E. Process gaps

1. **No PROGRESS line for this round.** Added in this round's edits; see step 1 of `5-PLAN.md`.
2. **`PROGRESS.md` is untracked.** It is meant to stay uncommitted, which is fine, but that means a new
   session can lose it. Keep it, and keep the wiki as the durable copy.
3. **No figures yet.** The paper needs one system figure and one training-curve figure; neither exists.
   `research/paper/sections/4-method.tex` has a TikZ figure that can be reused for the study.
