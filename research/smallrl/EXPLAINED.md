# Small-model RL report writer: how it works

## 1. TL;DR
A frozen chest X-ray encoder (RAD-DINO) turns each image into 144 region vectors. A small language model (0.36–1.7B parameters) learns to write the findings from them in two stages: first by copying radiologists (SFT), then by reinforcement learning that rewards clinically correct reports. The paper compares seven RL recipes, with data, model, reward and compute all held fixed, on a free Kaggle T4 GPU. It also checks whether RL improves *seeing* (using the image) or only *wording*.

## 2. Jargon
| Term | Plain meaning |
|---|---|
| Study | One patient visit: usually a frontal and a lateral X-ray, plus one report |
| Findings | The descriptive part of the report ("Heart size is normal…"). Only this is generated, the usual convention (R2Gen) |
| Encoder | A network that turns an image into vectors |
| ViT, patch | A Vision Transformer cuts the image into 14×14-pixel squares (patches) and outputs a 768-number vector for each |
| RAD-DINO | Microsoft's ViT-B/14, trained on chest X-rays without any text (DINOv2 self-supervision); MAIRA-2 uses it as its image encoder. *Frozen* means it is never updated |
| Token | One item the language model reads: a piece of a word, or here also an image region |
| Projector | A small network that converts image vectors into the LM's word-vector space |
| LM / decoder | The language model, which writes one token at a time. *Base* means pretrained only, not chat-tuned |
| LoRA | Instead of updating every weight, train small rank-16 add-on matrices on every linear layer |
| SFT (teacher forcing) | Show the true report and train the model to predict each next token. The loss is the NLL (negative log-likelihood) |
| RL | The model writes its own reports, they are scored, and the better ones are made more likely |
| Policy / rollout | Policy: the model, seen as a strategy for choosing words. Rollout: one sampled report |
| Reward / baseline / advantage | Reward: a report's score. Baseline: what an average report scores. Advantage = reward − baseline; a positive advantage gets reinforced |
| Group | The 8 reports sampled for the same X-ray. Group-relative methods use the group as the baseline, so no separate critic network is needed |
| Importance ratio, clipping | Ratio: π_new/π_old for a token, needed when several updates reuse the same samples. Clipping caps the ratio so one update can't move the model too far |
| KL penalty | A pull back toward the SFT model, so RL can't drift into text that games the reward |
| fp16 / bf16 | 16-bit number formats. fp16's largest value is 65,504; bf16 has fp32's range. The T4 is fast only in fp16 |
| CheXbert | A BERT model that reads a report and labels 14 observations (effusion, cardiomegaly, …) as positive, negative, uncertain or not mentioned |
| RadGraph | A tool that extracts a graph of entities (anatomy, findings) and their relations from a report. RadGraph F1 compares the two graphs |
| BLEU, ROUGE-L, METEOR, CIDEr | Scores for word overlap with the reference report |
| Bootstrap CI | Resample the test set 1,000 times; the middle 95% of the scores is the interval |
| Floor | A trivial method that every real model must beat |

## 3. The problem
- Today's RL-tuned report writers are mostly 2–8B vision-language models trained on A100-class GPUs. Most hospitals and students have neither.
- Small models can work: CXRMate-RRG24 (0.2B, trained with SCST) appears on the ReXrank leaderboard, and CPVB-RG uses an 82M decoder.
- The newer RL recipes (GRPO and its successors) were built for large LMs doing maths. Nobody has compared them below 1B parameters with clinical rewards.
- Two 2026 papers (arXiv 2611.29783 and 2609.31450) report that RL fixes *wording* but not *vision*. Nobody has tested this at small scale.
- The "prescription" (next-step advice) thesis was dropped. Only 372 of 3,851 IU-Xray reports contain a next-step sentence, too few to learn 8 action types.

## 4. The big idea
Hold everything fixed (data, model, reward, compute) and change one thing: the RL objective. Any difference in results can then be credited to the objective. Measure seeing separately from wording, and count the cost.

- **RQ1:** can a model under 1B plus RL reach published 2–8B models?
- **RQ2:** which RL objective and which reward work best at that size?
- **RQ3:** does RL improve seeing, or only wording?
- **RQ4:** what does it cost on free hardware?

```mermaid
flowchart LR
  X["Study: frontal + lateral X-ray"] --> E["RAD-DINO, frozen<br/>37×37 patches × 768"]
  E --> P["Pool to 12×12<br/>144 tokens per view, cached once"]
  P --> J["Projector + view tag"]
  J --> L["Small LM + LoRA<br/>reads 288 image tokens + 'Findings:'"]
  L --> R["Report"]
  R --> S["Rewards: CheXbert F1 + RadGraph F1"]
  S -->|"RL update"| L
```

The stages: features (computed once) → SFT (copy radiologists) → RL (7 recipes × 3 seeds) → evaluation and seeing checks.

## 5. How it works, step by step

**5.1 Two images per study.**
- Slot 1 holds the frontal image (else the lateral, else any image).
- Slot 2 holds the lateral image (else another image, else slot 1 repeated).
- Every study therefore has exactly two views, and the input length is fixed.

**5.2 Encode once (RAD-DINO, frozen).**
- Input is 518 px: 518/14 = 37, so the encoder outputs 37×37 = 1,369 patch vectors of 768 numbers each. The summary (CLS) vector is dropped.
- Measured on a Kaggle T4: 3.3 images/s, 1.2 GB of GPU memory, all values finite in fp16.

**5.3 Shrink to 12×12.**
- Average-pooling gives 144 vectors per view, 9.5× fewer tokens.
- Cached in fp16, that is 0.21 MB per image instead of 2.0 MB.
- The spatial layout survives, so the LM can still attend to regions.
- Every later job reuses these features.

**5.4 Projector and view tag.**
- The projector is Linear(768→d) → GELU → Linear(d→d), where d is the LM's width (1,024 for Qwen3-0.6B).
- One learned "view vector" is added to all 144 view-1 tokens and another to all view-2 tokens, so the LM can tell frontal from lateral.

**5.5 What the LM reads.**
```
[144 frontal tokens][144 lateral tokens]["Findings:"][report tokens …][<eos>]
  image + view 1      image + view 2      prompt      what the LM writes
```
The loss and the rewards apply only to the report part.

**5.6 The writer.**
- The LM is Qwen3-0.6B-Base by default. SmolLM2-360M and Qwen3-1.7B-Base give the size curve.
- LoRA uses rank 16 (alpha 32) on every linear layer.
- Trainable parts: projector, view vectors and LoRA. With SmolLM2-360M that is 10.35M of 372.2M parameters (2.8%, measured).
- Precision on the T4 (the `PRECISION` setting, to be fixed by the T4 probe):
  - compute runs in fp16 (autocast), with the frozen weights in fp16 (`fp16`) or fp32 (`fp32w`), or no fp16 at all (`fp32`);
  - trainable weights stay in fp32;
  - a GradScaler multiplies the loss so that tiny fp16 gradients don't round to zero.

**5.7 Stage 1: SFT.**
- Teacher forcing on the reference findings: learning rate 2e-4, batch 16, up to 15 epochs.
- Training stops after 2 epochs without validation improvement and keeps the best snapshot.
- The LM computes vocabulary scores only at report positions (`logits_to_keep`). Qwen's vocabulary has 151,936 entries. Scores at every position of a 128-report RL batch would need about 16 GB in fp16.

**5.8 Stage 2: one RL step (repeated 300 times).**
1. Merge the SFT LoRA into the LM, freeze the projector, and add a fresh LoRA. RL trains only this new LoRA.
2. Take 16 training studies and sample 8 reports for each: 128 reports, at most 150 new tokens each.
3. Score each report against its reference (5.10).
4. Turn the scores into advantages within each group of 8 (5.9).
5. Store each token's log-probability under the sampling model (the "old" policy).
6. Split the 128 reports into 4 minibatches and take 4 optimiser steps (learning rate 1e-5).
   - After the first step the model has moved, so the later minibatches are slightly stale.
   - That is why ratios and clipping matter, and it is where the recipes differ.
7. The KL reference is the same LM with the RL LoRA switched off, which is exactly the SFT model. No second copy of the model has to fit in the 16 GB.

**5.9 The seven recipes.** One loss function; each recipe is one row of flags in the `ALGOS` table.

| Recipe | Source | Baseline | Divide by std | Loss averaging | Ratio / clip | KL |
|---|---|---|---|---|---|---|
| SCST | Rennie 2017; the classic in report generation | the greedy report's reward | – | sum per report | none | – |
| RLOO | Ahmadian 2024 | mean of the other 7 | – | sum per report | none | – |
| GRPO | DeepSeekMath 2024 / R1 2025 | group mean | yes | mean per report | per token, 0.2/0.2 | k3, β 0.04 |
| Dr. GRPO | Liu 2025 | group mean | no | ÷ constant N·max_len | per token, 0.2/0.2 | – |
| DAPO | ByteDance 2025 | group mean | yes | per token, over the batch | per token, 0.2/0.28; drops zero-variance groups | – |
| GSPO | Qwen 2025 | group mean | yes | mean per report | one length-normalised ratio per report, 3e-4/4e-4 | – |
| CISPO | MiniMax-M1 2025 | group mean | yes | per token | weight = min(ratio, 4), with no gradient through the weight; every token keeps its gradient | – |

What each later recipe fixes:
- **RLOO:** the simplest unbiased group baseline.
- **Dr. GRPO:** GRPO's per-report averaging creates a length bias. Its division by std over-weights X-rays whose 8 reports score almost the same.
- **DAPO:**
  - "Clip-higher" lets unlikely tokens grow, so the model keeps exploring.
  - Per-token averaging counts long reports fairly.
  - Groups where all 8 reports score the same teach nothing, so they are dropped.
- **GSPO:** rewards are given per report, so it uses one ratio per report, which is more stable.
- **CISPO:** PPO's clipping silently drops the gradient of rare but important tokens. CISPO caps their weight instead.

**5.10 Rewards.**
- **CheXbert example F1:** label both the generated and the reference report with CheXbert (uncertain counts as positive, the usual convention), then take the F1 between the two label sets.
- **RadGraph partial F1:** the overlap of entities and relations.
- **Mixing (GDPO-style):** normalise each reward within its group before adding them, so the reward with more spread can't drown out the other. SCST is the exception: with only one greedy baseline per X-ray there is no group to normalise over, so the rewards are simply summed.
- Both rewards are also evaluation metrics. GREEN, RaTEScore and CRIMSON are therefore planned as held-out checks against reward hacking.

**5.11 Evaluation.**
- **Clinical metrics:** CheXbert F1 (micro and macro over 14 labels, top-5, example F1) and RadGraph F1.
- **Language metrics:** only the official pycocoevalcap BLEU-1–4, ROUGE-L, CIDEr and METEOR 1.5. The RL-ACRGNet reproduction showed that an NLTK-style METEOR comes out about 2× the official one (0.391 vs 0.195 on the same reports).
- **Uncertainty:** 95% bootstrap CIs and 3 seeds.
- **Floors, in every table:**
  - the most common training report given to every study, which is strong on IU-Xray because most studies are normal;
  - nearest-neighbour retrieval, which copies the report of the closest training X-ray by RAD-DINO features.
- **External test:** the ReXrank leaderboard, only with your OK, because it sends outputs to an outside group.

**5.12 Seeing checks (RQ3).** Each is measured before and after RL.
- **Visual benefit:** how much the true image lowers the NLL of the true report, compared with a wrong or blank image. A value near 0 means the image is ignored.
- **Label flips under image swap:** give the model another patient's X-ray. If the CheXbert labels of its report barely change, it is writing from habit.
- **Blank image:** if an empty picture gets a confident normal report, that is wording, not seeing.

## 6. Data and compute
- **IU-Xray** (Indiana University, 7,470 images), from Kaggle's raddar copy.
  - It uses the R2Gen split of 2,069 / 296 / 590 studies, the split most papers use, so the numbers are comparable.
  - Checked: all 2,955 studies exist in the Kaggle copy, and R2Gen's text equals the findings section exactly.
- **MIMIC-CXR:** only on your Mac, only if PhysioNet access is confirmed, and never on Kaggle or any other cloud.
- **Hardware:** a Kaggle T4 (16 GB, fp16 only) with 30 GPU-hours per week. `kaggle_job.py` builds each run, and RL runs read the SFT run's output.
- **Run order:** SFT → 7 recipes × 3 seeds → reward ablation → size curve.

## 7. Results
None yet. Status on 2026-12-09:
- **Built:** `smallrl.py`, with 38 passing tests of the objectives and the pipeline.
- **Measured on Kaggle:** RAD-DINO runs correctly in fp16.
- **Open: fp16 on the T4.** SmolLM2-360M turned inf near its last layer on a T4, even with fp32 weights.
  - On the Mac, no sublayer comes near fp16's limit: the peaks are about 20,000 for SmolLM2 and 6,400 for Qwen3-0.6B, against a limit of 65,504.
  - Both models stay finite in true fp16 on Apple's GPU, including padded batches and runs of end-of-text tokens.
  - So the fault is specific to the T4. The suspect is cuBLAS adding partial sums in fp16, which `fp16_probe.py` tests on a T4.
- **Fixed: the scorers.** Pinned transformers 4.57.6, the last 4.x release (RadGraph and CheXbert call `encode_plus`, which 5.x removed). The CheXbert checkpoint is now placed where f1chexbert looks for it. Both give the expected scores on sentences with known findings.
- **Done, for the appendix:** the RL-ACRGNet reproduction. RL helped, but BLEU-4 was 0.172 against the paper's 0.276.

## 8. Reading it critically: is it the latest?
| Part | Our choice | How current |
|---|---|---|
| Overall shape | frozen encoder → projector → LM | Standard since 2023–24 (LLaVA-Rad, MAIRA-2). Not novel, and not meant to be |
| Encoder | RAD-DINO, frozen | A strong X-ray-specific encoder (the one MAIRA-2 uses). Not fine-tuned, to save compute |
| Writer | Qwen3 / SmolLM2 base models | 2024–25 small LMs |
| RL objectives | the 7 above | Current: the family 2026 papers build on. This is the paper's core |
| Multi-reward mixing | GDPO-style normalisation | Recent |
| Rewards | CheXbert + RadGraph | Standard, but newer work rewards with LLM judges or generative reward models (GREEN, CRIMSON, RadMatch, GenRM scaling). Too heavy for a T4, so they are used for evaluation instead |
| Evaluation | ReXrank, clinical and language metrics, CIs, floors, seeing checks | Matches 2025–26 practice |
| Data | IU-Xray | Standard, but small and formulaic |

Recent papers do three things this design does not:
- reason before writing (ChestX-Reasoner);
- distil from a big teacher (AdaOPD, OPDArena);
- train on MIMIC-CXR, the main benchmark.

Still to cite: RadMatch, 2609.31911, CRIMSON, ChestX-Reasoner, MambaXray-PRB, CFA, FORK, AdaOPD, OPDArena, GenRM scaling, DualRead and CPVB-RG.

Questions a reviewer will ask:
- Why not MIMIC-CXR?
- Is this teaching to the test, since the rewarded metrics are also evaluated?
- Was IU-Xray in RAD-DINO's pretraining data? (Not checked yet.)
- Has the LM already seen the test reports? (A perplexity check is planned.)

## 9. Code map
| File | Job |
|---|---|
| `research/smallrl/smallrl.py` | the whole pipeline: `ALGOS`, `group_advantages`, `policy_loss`, `Writer` / `build_writer`, `train_sft`, `train_rl`, `Scorer`, `evaluate`, `seeing_checks`, `main` |
| `research/smallrl/kaggle_job.py` | builds one Kaggle run (STAGE, ALGO, REWARD, SEED, DECODER) |
| `research/smallrl/tests/` | the 38 tests |
| `research/smallrl/DESIGN.md`, `PAPER-OUTLINE.md` | the research questions, and which run fills which table |
| `research/smallrl/data/iu_r2gen_split.json` | the split, with its source and checksum |
| `research/smallrl/m0_spike.py`, `fp16_probe.py` | the feasibility spike; the fp16 overflow probe |
| `papers/3-rl-acrgnet/REPRODUCED.md` | the older method, reproduced |
| `knowledge/nodes/small-model-rl-study.md` | checked facts and lessons |

## 10. Check yourself
- **Why sample 8 reports per X-ray?** Each report is judged against its siblings, which gives a baseline without training a critic network.
- **Why switch off the LoRA to get the KL reference?** The LM without the RL LoRA is exactly the SFT model, so no second model has to fit in 16 GB.
- **Why does DAPO drop groups where all 8 rewards are equal?** Their advantages are all 0, so they produce no gradient and only waste compute.
- **Why not reward BLEU?** It teaches to the test. In the RL-ACRGNet reproduction, BLEU went up while CIDEr went down, and nobody checked whether the findings were right.
- **Why does fp16 break SmolLM2?** Some LMs carry "massive activations" of about 19,000, and later layers push them past fp16's limit of 65,504. The T4 has no bf16 to fall back on.

---

I answered from this session's notes, not by re-reading the files, so the code map and settings reflect the code as of the last edits I know of. The fp16 and scorer blockers were still open when this was written.