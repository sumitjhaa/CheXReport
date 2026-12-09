# Round 8: optimisation for the best result, and the gap that can sink the paper

Third sweep. Five searches on the axis the first two rounds skipped: **how to get the best number out of
the budget we have**, and what a reviewer will say about it. **55 items** found; the 32 that change
something are below.

**How this was checked.** Web, 2026-12-09, each with its link. Numbers are the papers' own claims.

---

## 1. THE GAP: three seeds cannot answer our question

This is the most important finding in any of the three rounds, and it attacks the current design
(`research/smallrl/DESIGN.md` §4: 7 methods × 3 seeds).

| Paper | Design | Finding |
|---|---|---|
| [30-run Countdown study](https://arxiv.org/html/2612.04560) 2612.04560 | 30 runs, 10 seeds each of PPO / GRPO / DAPO-style, Qwen2.5-1.5B, identical data, reward, budget, **pre-registered analysis** | **"Run-to-run variation exceeded differences between method means."** One seed of GRPO scored 59.6% with no KL, 30.0% at β=0.001 and 41.9% at β=0.05 — a 30-point swing from one hyperparameter. 22 of 30 checkpoints solved *fewer* MATH-500 problems at 64 samples than the base model. |
| [DataFlex-RL](https://arxiv.org/html/2609.06107) 2609.06107 | 13 configs × **12 matched seeds**, 7B, 12 benchmarks | Uniform GRPO beats base by +7.76, but **none of 8 data-selection methods has a paired 95% CI excluding zero**. Benchmark choice alone flips the ranking (ρ = −0.33 between a 6-benchmark and a 12-benchmark summary). |
| [Spurious Rewards](https://arxiv.org/abs/2506.10947) 2506.10947 | Random reward, Qwen2.5-Math-7B | A **random** reward gives **+21.4 points** on MATH-500 against +29.1 for the real reward. A gain of 20 points can come from a signal with no information. Fails on Llama/OLMo — so the effect is model-family specific. |
| [ScaleRL](https://arxiv.org/html/2510.13786) 2510.13786 | 3 runs at 16k GPU-hours each | Fitted asymptote varies by only **≤0.015** across runs, so a ±0.02 margin is enough for *scaling* claims. Most design choices move the asymptote less than seed noise and only change efficiency. |
| [Hidden costs of RLVR](https://arxiv.org/abs/2509.21882) 2509.21882 | Position + budget-matched replications | Several widely cited RL gains "shrink substantially or disappear" under matched budgets. **3 seeds is 1 seed with error bars** at this scale. |
| [Imperfect verifier](https://arxiv.org/html/2604.07666) 2604.07666 | Explicit sensitivity table | top-p 1.00 → 0.95 drops best reward 0.905 → 0.817; temperature 1.0 → 0.7 drops 0.900 → 0.803; batch 96 → 768 drops 0.905 → 0.888. **Decoding settings move the number more than the algorithm.** |

**What this means for us, plainly:**

- With 7 methods × 3 seeds and a budget of 30 GPU-hours a week, we will probably measure **noise and
  report it as a method ranking**. The 30-run study is the direct evidence.
- The paper is still publishable, but only if it is designed as a **variance-aware** study, not a
  leaderboard.

**The fix, in four parts, all cheap:**

| # | Change | Cost |
|---|---|---|
| 1 | **Random-reward control** as a mandatory row: `REWARD=random`. `smallrl.py` has no such component today — its `REWARD` is a `+`-joined list of real metrics only. | ~10 lines + 3 runs |
| 2 | **Fewer methods, more seeds.** 3 methods × 10 seeds beats 7 methods × 3 seeds for a *ranking* claim. Keep the 7-method table as a **screening** table with 1–3 seeds, and run the 10-seed version only for the top three. | re-budget, no new code |
| 3 | **Pre-register a minimum detectable effect** from the first 10-seed block, and say in the paper that a difference below it is not claimed. | one paragraph |
| 4 | **Paired design**: same rollout budget and same data order per seed, so the comparison is paired, and report the paired bootstrap. | already in `smallrl` for bounded metrics |

The honest version of the contribution becomes: *"at under 1B parameters, with clinical rewards, the
differences between 2026 RL objectives are smaller than seed noise; what moves the number is the reward and
the decoding, not the objective."* That is a better paper than a fake ranking, and it is exactly what the
30-run study found at 1.5B.

---

## 2. Simple baselines that match or beat RL are missing

The table has seven RL objectives and no simple learner. Five 2026 papers say the simple learner is
competitive, and one careful study says it is not.

| Paper | Method | Result vs RL |
|---|---|---|
| [RL or Data?](https://arxiv.org/abs/2610.25812) 2610.25812 | Pre-registered 6-arm comparison, GRPO vs **RFT** with a 27-run hyperparameter sweep, Qwen3-4B-Base, LoRA | **GRPO +10.9 pp** on held-out test; iterated RFT recovers only 3.2 of the 10.9. The cleanest win for RL, and RFT was tuned more generously. |
| [ReST-RL](https://arxiv.org/html/2508.19576) 2508.19576 | ReST-EM / expert iteration as a baseline for GRPO and DAPO | ReST-DPO 0.523 vs GRPO 0.566 vs DAPO 0.570 — **RL wins** |
| [RAFT / Reinforce-Rej](https://arxiv.org/abs/2504.11343) 2504.11343 | Ablate GRPO's parts | RAFT 52.3, PPO 52.5, **GRPO 56.3**; GRPO's edge comes from dropping all-correct and all-wrong groups |
| [Canon](https://arxiv.org/html/2607.13643) 2607.13643 | Consensus-anchored self-distillation, no labels | Up to **+12 points**, in about **1 GPU-hour** versus 6–10 for the RL alternatives |
| [OPSD](https://arxiv.org/abs/2601.18734) 2601.18734 | Per-token KL to the same model conditioned on a verified trace | **8–12× more token-efficient** than GRPO at matched accuracy |
| [u-OPSD](https://arxiv.org/abs/2608.06296) 2608.06296 | Majority vote as privileged context, distil on disagreements only | +0.7 / +1.1 over GRPO in thinking mode; **+8.5 / +10.7 over base** without thinking |
| [Sampling-SFT](https://arxiv.org/abs/2610.02140) 2610.02140 | MCMC resampling of expert traces, then plain SFT | Best average 0.516 at 3B; "generalising better and forgetting less than strong on-policy baselines" |
| [MGPO ablation](https://arxiv.org/html/2507.05920v2) 2507.05920 | SFT vs GRPO on **vision-centric** VLM tasks | **"GRPO does not yield significant improvements over SFT"** — the one direct warning for our setting |

**Gap and fix:** add **two rows**: `RFT` (rejection sampling then SFT) and one **self-distillation** method
(majority-vote or verified-trace teacher). Both are cheap, both are what a reviewer will ask for, and MGPO's
result means the RL advantage over SFT on a vision task is not guaranteed.

---

## 3. Decoding-time gains cost no training, and we have almost none

"Optimisations for best results" that are free at inference. Our plan has only one row here
(decision best-of-N).

| Method | ID | Gain | Cost |
|---|---|---|---|
| **CCD** clinical contrastive decoding | [2509.23379](https://arxiv.org/abs/2509.23379) | up to **+17% RadGraph-F1** on MAIRA-2, training-free, no retrieval | 2 decodes per token step |
| **CWCD** category-wise contrastive decoding | [2604.10410](https://arxiv.org/abs/2604.10410) | F1-RadGraph **24.06 → 27.96**, BLEU-4 4.74 → 6.60 over LLaVA-Rad; transfers to IU-Xray | 2 decodes, category prompts |
| **Med-VCD** sparse contrastive decoding | [2512.01922](https://arxiv.org/html/2512.01922) | **+13% factual accuracy**, +6% hallucination accuracy; avoids the 2× cost | 1 extra forward |
| **CLARIFID** section forcing | [2507.17234](https://arxiv.org/html/2507.17234v4) | Findings CheXbert-F1 **0.536**; next-token forcing saturates at about 10 tokens | tiny |
| **RadFusion** threshold control | [2608.10505](https://arxiv.org/abs/2608.10505) | **+6.9% sensitivity** at matched specificity, +20.7% specificity at matched sensitivity | classifier + rewriter |
| **RA-RRG** cheap retrieval | [2504.07415](https://arxiv.org/html/2504.07415v2) | SOTA CheXbert on MIMIC and IU-Xray with **18 GPU-hours** of training vs >200 for comparable MLLMs | a phrase vector DB |
| **DRRG / ECHO** non-autoregressive | [2608.24105](https://arxiv.org/html/2608.24105), [2604.09450](https://arxiv.org/abs/2604.09450) | DRRG CheXbert-F1 **0.549** with a smaller decoder; ECHO up to **8× faster** | a decoder change, not a tweak |

**Gap and fix:** add one **inference arm** with two settings: plain sampling, and contrastive decoding
(CCD or CWCD) with section forcing. It is the cheapest quality lever in the log, and it separates "the
model is better" from "the decoding is better". Report it as an arm, never as the main claim.

**Also note:** the verifier-style selection can be replaced by contrastive decoding at similar cost, and
the two should not be double counted.

---

## 4. Merging is a free retention win, and RL adapters merge better

This is new, and it strengthens the retention objective directly.

| Paper | Finding |
|---|---|
| [RL models merge better](https://arxiv.org/abs/2607.22039) 2607.22039, ICLR 2026 | Pairwise merging with TIES: **RL-trained models drop 7.1%**, SFT-trained drop **19%** (instruction-following: −0.3% vs −28.7%). The RL update is smaller (Δθ norm 0.71 vs 6.50). |
| [MergeMedBench](https://arxiv.org/abs/2607.15661) 2607.15661 | First merging benchmark for **medical** LVLMs: 16 LoRA experts, 8 modalities. A hyperparameter-free "winner-take-all" selection wins. |
| [MMedExpert-R1](https://arxiv.org/abs/2601.10949) 2601.10949 | Merging a knowledge-SFT expert with a logic-RL expert beats pooled training: **23.35 vs 22.05** |
| [In-the-wild merging](https://arxiv.org/abs/2511.21437) 2511.21437, TMLR | 6 methods × 4 models × 12 checkpoints: **only task arithmetic** reliably beats both the base and the best single checkpoint |
| [Medical LLM merging](https://arxiv.org/abs/2511.13373) 2511.13373 | Simple averaging / task arithmetic 45.80% MedQA vs **36.45%** for DARE-TIES — pruning-based merges hurt |
| [Merging vs joint RL](https://arxiv.org/html/2607.16062) 2607.16062 | Merging specialists matches joint multi-task RL (statistically indistinguishable) |
| [ExOPD](https://arxiv.org/abs/2602.12125) 2602.12125 | On-policy distillation of several RL experts back into one student can **surpass the teachers** |

**Gap and fix:** add **checkpoint soup and adapter merge at the end of training** as the retention fix,
ahead of any new training. It costs evaluation only. Simple averaging or TIES, not DARE. And the
"RL merges better than SFT" result is a nice sentence for the retention section: it says the RL phase
*protects* the model as well as improving it.

---

## 5. The objective family moved past our seven

Seven 2026 losses beat DAPO on the **same** harness (Qwen3-8B, avg@8, DAPO = 34.6): TAPO 41.0, GPPO 41.5,
RIPO 40.5, DPPO 39.0. All come from one harness, so they are mutually comparable but not independently
replicated.

| Paper | ID | Idea |
|---|---|---|
| **GPPO** | [2610.13015](https://arxiv.org/html/2610.13015) | Trust region as a general f-divergence (KL, χ², TV, Hellinger); DAPO and DPPO are special cases |
| **TAPO** | [2610.13020](https://arxiv.org/html/2610.13020) | Trajectory-aware ratio plus length-aware dynamic clipping |
| **RIPO** | [2607.10169](https://arxiv.org/html/2607.10169v2) | Isometric update on the policy manifold instead of Euclidean clipping |
| **DPPO** | [2602.04879](https://arxiv.org/html/2602.04879) | Total-variation trust ball with a sequence-level divergence estimate; SOTA AlpacaEval 2.0 |
| **ACPO** | [2609.36816](https://arxiv.org/html/2609.36816v1) | Clips ratio × advantage instead of the ratio; equivalent to gradient clipping, with a proof |
| **GBMPO** | [2602.04380](https://arxiv.org/html/2602.04380v1) | Bregman mirror maps instead of KL: GSM8K 86.7 vs 81.2 for Dr. GRPO, with 36% shorter responses |
| **BPO** | [2609.15987](https://arxiv.org/html/2609.15987) | Bellman-form critic-free, trajectory-level: 50.5 avg vs CISPO 47.4 |

**Gap and fix:** do **not** expand the seven-objective table to eleven. Add **one** representative of the
divergence/trust-region family (GPPO's KL-atomic setting is the cheapest, because it is DAPO with a
different divergence) and cite the family in one sentence. The 30-run study says the ranking is within
noise at 1.5B anyway, so a longer list buys nothing.

---

## 6. A cheap non-LLM baseline can beat our model on the headline metric

[RA-RRG](https://arxiv.org/html/2504.07415v2) 2504.07415 reaches SOTA CheXbert on MIMIC-CXR **and** IU-Xray
with 18 GPU-hours: it extracts key phrases from reports into a vector database and conditions a plain LLM on
the retrieved phrases. No giant VLM, no RL.

**Gap:** it must be a baseline row. Otherwise the paper's "small model + RL is cheap and good" claim has an
obvious competitor that is cheaper. If RA-RRG beats a 600M RL writer, that is still publishable — but only
if we measured it.

---

## 7. The five edits this round makes to the plan

| # | Edit | Where |
|---|---|---|
| 1 | **Random-reward control** becomes a mandatory row | `5-PLAN.md` step 3, `smallrl.py` reward loader |
| 2 | **Seed budget rebalanced**: 3 methods × 10 seeds for the ranking, 7 methods × 1–3 seeds for screening | `5-PLAN.md` step 7 |
| 3 | **Two simple baselines**: RFT and one self-distillation method | `kaggle_job.py` new stage |
| 4 | **One inference arm**: plain vs contrastive decoding + section forcing | evaluation only |
| 5 | **Adapter merge / checkpoint soup** as the retention fix, and **RA-RRG** as a baseline row | end of training; Table 1 |

## 8. What did not change

The thesis, the set-distance reward, the hacking monitor, the omission-aware labels, the metric swap, the
conformal bridge and the cost curve. This round changes **the statistics, the baseline set and the
inference settings**, which is where the last 10 points of score live.

## What I could not verify

- The 30-run study, DataFlex-RL and several 2026 IDs are weeks old and not peer reviewed.
- TAPO/GPPO/RIPO/DPPO all report against DAPO on one harness; no independent replication exists.
- No paper found on speculative decoding for radiology reports, and none on kNN-style token datastores for
  reports. The retrieval work is all prompt-level.
