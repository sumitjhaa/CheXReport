# Small-model RL for chest X-ray reports: study design (v0, 2026-12-08)

Status: design before data. Every number below marked *(est.)* is an estimate to be replaced by M0's measurements.
Decisions behind it: `PROGRESS.md` (2026-12-08) and the wiki note `small-model-rl-study`.

## 1. The question
Which of the 2025–26 RL techniques let a writer under 1B parameters, trained on free Kaggle T4s, match 2–8B
RL-tuned VLMs on clinical accuracy, and does RL make the small model *see* better or only *word* better?

Why it is worth asking (evidence from the local notes, `K-landmark-small-models.md`):
- CXRMate-RRG24 (0.2B, SCST with a RadGraph reward) scores 0.887 on ReXrank, ahead of MAIRA-2 (7B, 0.694) and
  MedGemma (0.744). Small plus RL already competes; nobody has tested the post-2024 RL family at this scale.
- GRPO-style gains may be wording, not vision (2611.29783; the 3B audit 2609.31450). A small model makes the controls
  cheap enough to run on every variant.
- FP16 reduces the train/inference mismatch in RL (2510.26788). The T4 has fp16 only, so the hardware limit is also
  a tested condition, not just a constraint.

## 2. Research questions
- **RQ1 (headline):** does a <1B writer + modern RL reach the clinical accuracy of 2–8B models on the same test
  (IU-Xray R2Gen split; ReXrank external sets)?
- **RQ2 (what matters):** which RL ingredients change clinical accuracy at small scale: the advantage baseline, the
  normalisation, the clipping, the ratio level, the reward and its normalisation, the group size, LoRA vs full?
- **RQ3 (seeing vs wording):** does RL raise image-dependence (visual benefit, image-shuffle flip rate) or only text
  quality?
- **RQ4 (cost):** accuracy per GPU-hour, peak memory, energy, on hardware anyone can get for free.

## 3. Model (fixed after M0)
- Encoder: RAD-DINO (ViT-B/14, 87M), frozen; features cached once per image; patch grid pooled to 12×12 per view
  (frontal + lateral = 288 visual tokens) *(est.; M0 measures the grid)*.
- Projector: 2-layer MLP + view embedding (trained).
- Decoder sizes for the scaling curve: SmolLM2-360M, Qwen3-0.6B-Base, Qwen3-1.7B-Base; LoRA r = 16 on all linear layers.
- Why not a 2B+ VLM: the T4 lacks bf16 and FlashAttention-2, and 30 GPU-h/week must cover every ablation × 3 seeds.

## 4. Training
- **SFT:** projector + LoRA on IU-Xray train (R2Gen split, 2,069 studies), early stop on validation loss.
- **RL variants (one loss function, a flag per ingredient):**

| Variant | Baseline | Normalise by std | Loss aggregation | Ratio / clip | KL | Source |
|---|---|---|---|---|---|---|
| SCST | greedy decode | no | sequence | none | no | Rennie 2017; CXRMate-RRG24 |
| RLOO | leave-one-out mean | no | sequence | none | no | Ahmadian 2024 |
| GRPO | group mean | yes | per-sequence mean | token, ε = 0.2 | yes | Shao 2024 |
| Dr. GRPO | group mean | no | token sum / const | token, ε = 0.2 | no | Liu 2025 |
| DAPO | group mean | yes | token-level | token, clip-higher 0.2/0.28; dynamic sampling | no | Yu 2025 |
| GSPO | group mean | yes | sequence | sequence-level ratio | no | Zheng 2025 |

- **Rewards:** CheXbert-label F1, RadGraph-partial F1, CIDEr (the NLG control), and their combination with
  GDPO-style per-reward group normalisation. Optional: a precision term against reward hacking (FORK, 2610.33512).
- **Fixed:** G = 8 *(est.)*, max 120 new tokens, fp16 autocast with fp32 adapters, 3 seeds per cell.

## 5. Evaluation
- IU-Xray R2Gen test (590 studies): CheXbert F1 (micro/macro-14, top-5), RadGraph F1, RaTEScore, GREEN (eval only),
  BLEU-1..4, METEOR, ROUGE-L, CIDEr (pycocoevalcap); 95% bootstrap CIs; paired bootstrap against SFT.
- Floors every table shows: the most-common report and RAD-DINO nearest-neighbour retrieval.
- Lineage baseline: RL-ACRGNet as re-implemented in `reproduce/rl_acrgnet.py`.
- External: ReXrank (email submission of `inference.py` + `environment.yaml`; their team runs MIMIC-CXR, IU-Xray,
  CheXpert Plus and the private ReXGradient test; metrics include CRIMSON, 1/RadCliQ-v1, GREEN). Needs the user's OK.
- MIMIC-CXR training and test on the Mac only, if PhysioNet access is confirmed.
- RQ3 controls on every model: visual benefit = NLL(reference | shuffled image) − NLL(reference | true image); label
  flip rate when the image is swapped; blank-image output.

## 6. Compute plan *(est.)*
- Feature cache: minutes. SFT per decoder: < 1 h. RL per run: 1–2 h. Main table 6 variants × 3 seeds ≈ 25 GPU-h;
  reward and size ablations ≈ 20 GPU-h. Two Kaggle weeks; two T4s run two seeds in parallel.

## 7. Threats to validity
- IU-Xray is small and mostly normal: report floors, use clinical metrics, show CIs.
- Contamination: Qwen3's web pretraining may contain OpenI reports; RAD-DINO's pretraining images do not include
  IU-Xray (to confirm from its paper). Test it: perplexity of test vs train reports under the untouched base model.
- Reward hacking: watch length, repetition and template collapse per run; report them.
- Metric validity on IU-Xray: CheXbert and RadGraph were built on MIMIC/CheXpert text.
