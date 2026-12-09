# Paper outline: the small-model RL study (IEEE journal, IEEEtran)

Working title: **"Small, Seeing, and Free: A Controlled Study of Group-Relative RL for Chest X-Ray Report Generation
under 1B Parameters"**. The title must not promise results we do not have: revisit once the numbers are in.

Every table names the run that fills it (`research/smallrl/kaggle_job.py` settings). "–" = not yet run.

## 1. Introduction
- Problem: RL-tuned report writers are 2–8B VLMs trained on A100s; most hospitals and students have neither.
- Evidence small can work: CXRMate-RRG24 (0.2B, SCST) on ReXrank; CPVB-RG (82M decoder).
- Gap: the 2025–26 RL family (GRPO, Dr. GRPO, DAPO, GSPO, CISPO, RLOO) has not been compared at <1B with
  clinical rewards, and "RL fixes wording, not vision" (2611.29783, 2609.31450) has not been tested there.
- Contributions:
  1. A controlled comparison of seven RL objectives at fixed data, model, reward and compute (RQ2).
  2. Seeing-vs-wording controls on every model (RQ3).
  3. A recipe that fits Kaggle's free T4s, with full cost accounting (RQ4).
  4. An independent reproduction of RL-ACRGNet, with clinical metrics (Appendix).

## 2. Related work (reuse the current draft's §2, trimmed)
RRG lineage (R2Gen → VLMs); RL for RRG (SCST → GRPO family; clinical rewards); small models; evaluation metrics
(CheXbert, RadGraph, GREEN, RaTEScore, CRIMSON, RadMatch).

## 3. Setup
- Data: IU-Xray, R2Gen split, findings (2,069 / 296 / 590). MIMIC-CXR only if PhysioNet access is confirmed (on the Mac).
- Metrics: CheXbert F1 (micro/macro-14, top-5, example F1), RadGraph-XL partial F1, official BLEU/ROUGE-L/CIDEr/
  METEOR-1.5; 95% bootstrap CIs; 3 seeds. External: ReXrank (needs the user's OK to send).
- Floors in every table: most-common training report; nearest-neighbour retrieval.

## 4. Method
- Model figure: RAD-DINO (frozen, cached) → 12×12 pool per view → projector → small LM + LoRA.
- One loss, seven rows (Table: the `ALGOS` flags, each with its source).
- Rewards: CheXbert example F1 + RadGraph partial F1, mixed GDPO-style.
- Precision on a T4: fp16 vs fp32 weights (M0 finding).

## 5. Results
| Table / figure | Question | Runs |
|---|---|---|
| T1 Main | RQ1: small + RL vs floors, SFT, RL-ACRGNet, published 2–8B models (R2Gen split) | sft; best rl × 3 seeds |
| T2 Methods | RQ2: 7 RL objectives, same reward and budget | rl ALGO=… × 3 seeds |
| T3 Rewards | RQ2: chexbert / radgraph / both (GDPO vs plain sum) | rl REWARD=… |
| F1 Size curve | RQ1/RQ4: 0.36B / 0.6B / 1.7B, accuracy vs GPU-hours | DECODER=… |
| T4 Seeing | RQ3: visual benefit, label-flip rate, blank-image outputs, before vs after RL | every run |
| F2 Training curves | reward, length, clip fraction, entropy per method | logs |
| T5 Cost | GPU-hours, peak memory, energy (T4 70 W × hours) | logs |
| T6 External | ReXrank scores (if sent) | best model |

## 6. Discussion and limitations
IU-Xray size and normal-heavy reports; metric validity on IU; reward–metric overlap (CheXbert/RadGraph rewarded and
evaluated: GREEN/RaTEScore/CRIMSON as held-out checks); contamination test (base-LM perplexity on test vs train).

## Appendix
Hyperparameters; compute log; RL-ACRGNet reproduction (`papers/3-rl-acrgnet/REPRODUCED.md`).
