# Papers catalog: results, architecture, findings and use

Serial-numbered catalog of every paper in this repo. For each paper: its architecture,
its results, what was found (and what to watch for), and what we can use.

**PDFs:** all three source-paper PDFs (`papers/*/paper.pdf`) are committed and pushed
to `origin/smallrl-study`. The literature PDFs (95 of them) are in `docs/crrgn/papers/pdf/`.

---

## Part 1 — The three source papers

### 1. MultiFusionNet (Agarwal, Arya & Meena, Soft Computing 2024)

- **Ref:** arXiv 2401.00728, CC BY 4.0. Code: HAIx-Lab/MultiFusionNet @ 9fc1bec (official, ResNet half only).
- **Architecture:** Two frozen ImageNet backbones (ResNet50V2 + InceptionV3). Tap four feature maps from each depth. Resize every map to a common grid with FDSFM (max-pool + concat + 1x1 conv). Add the two branches (z = r + i). Dropout 30% -> Dense 256 -> Dense 3 (softmax). 61.4 M params total, 16.0 M trained.
- **Results:** Cov-Pneum dataset, 21,272 CXRs. 3-class accuracy 97.21%, 2-class 99.60%. Per class (M4): COVID-19 P 0.96/R 0.98/F1 0.97; pneumonia 0.99/0.97/0.98; normal 0.94/0.96/0.95. External (DarkCovid-Net): 95.96% (3-class), 98.25% (2-class).
- **Found:** "Multimodal" means multi-model, not multi-data. Parameter table compares trainable vs total (misleading). Fig. 4 panels (c)/(d) look swapped. Test set is 66% pneumonia. Dataset-merge risk (source leakage). Hyperparameter selection split unclear.
- **Use:** Multilayer fusion helps; two networks help more; both together best. Justifies keeping multiple visual tokens instead of one pooled vector. Direct ancestor of our learned pooling (P1 phase).

### 2. CNN-O-ELMNet (Agarwal, Arya & Meena, IEEE TMI 2024)

- **Ref:** doi:10.1109/TMI.2024.3416744. No official code; unofficial third-party version.
- **Architecture:** Frozen EfficientNetV2-L (117.7 M params) -> global average pool -> 1,280-dim vector. Classifier is an O-ELM: an extreme learning machine whose input weights are tuned by ICA (imperialist competitive algorithm) instead of left random. Hidden neurons 1,000-1,200.
- **Results:** TB vs normal 97.85% (98.20 in Table III); cancer vs healthy 97.72%; pneumothorax 84.69% (MCC 0.44); COVID-19 severity 96.24%. Beats S-ELM (plain ELM) by +2 to +11 points and TL-ENet by +2 to +3 points.
- **Found:** "Lightweight" means a light head, not a light model (backbone still runs). Pneumothorax confusion matrix looks mislabelled; MCC 0.44 is weak. Same experiment gives different numbers in different tables. Hyperparameters may have been tuned on the test set. No code, ICA constants not reported.
- **Use:** Shows tuning the random weights helps most where a plain ELM is weakest. A cautionary baseline: cheap head, heavy backbone. Genealogy entry Z (classical baselines).

### 3. RL-ACRGNet (Meena, Agarwal & Arya, arXiv 2026)

- **Ref:** arXiv 2606.02035. No public code.
- **Architecture:** DenseNet (frozen, ImageNet) -> global average pool -> 1,536-dim visual vector (cached). Captioner: word embeddings -> LSTM-I (256) -> LSTM-II (512) + multi-head attention -> softmax over 1,004 words. RL phase: policy + value + reward networks (Ren et al. 2017). Reward = metric score + reward-net score. Beam search guided by the value network. Two phases: supervised then RL.
- **Results:** IU-Xray: BLEU-4 0.276, METEOR 0.384, ROUGE-L 0.518 (best on every metric in its table). MIMIC-CXR: BLEU-4 0.124, METEOR 0.164, ROUGE-L 0.274 (mixed). Ablation: RL alone lifts BLEU-4 from 0.114 to 0.287; attention adds little.
- **Found:** Reward contains the evaluation metrics (taught to the test). No clinical-accuracy metric. "Percent" gains are fractions. Backbone size (1,536) matches no standard DenseNet. "Epochs" are probably steps. Our reproduction reached BLEU-4 0.172, not 0.276. Conclusion describes a different model.
- **Use:** The baseline method our study compares against. Proves RL can lift a weak supervised captioner. Its gaps (no clinical metric, metric hacking) are exactly what our study fixes (set-distance reward, seeing-vs-wording checks).

---

## Part 2 — Literature catalog (149 papers)

Source: `docs/crrgn/papers/PAPER-LOG.md`. Each entry's fields are renamed here:

- **Architecture** = "What it does"
- **Results** = "Key numbers"
- **Found** = "Caveat" (what to watch for)
- **Use** = "Use in CRRGN"
- Size/cost and Ref are kept.

Serial numbers continue from 4.

### 4. V1 RAD-DINO: a chest X-ray-specific vision transformer

- **Ref:** Pérez-García et al., *Radiology: Artificial Intelligence* / Microsoft `microsoft/rad-dino`, 2024–2026 · MIT weights.
- **Architecture:** DINOv2 self-supervised pretraining on ~800k chest X-rays; ViT-B/14, 86.6M parameters. Produces a CLS token and patch tokens.
- **Results:** Frozen probe macro-AUROC **92.26** on adults vs **77.60** for a frozen ImageNet DenseNet-121; **79.19 vs 56.11** on children. A *fully fine-tuned* DenseNet-121 reaches only **88.35**.  (Size/cost: 86.6M frozen; 518 px input; 37×37 patch grid.)
- **Found:** no text alignment, so it cannot serve a contrastive image–text loss on its own.
- **Use:** the encoder (memo §2). Replaces RL-ACRGNet's pooled ImageNet vector.

### 5. V2 Pooling destroys small findings

- **Ref:** round-1 note E3 (RAD-DINO probing study).
- **Architecture:** Compares CLS-token, global-average-pooled and lesion-box patch features for finding detection on RAD-DINO.
- **Results:** Nodule AUC **0.836** from CLS vs **0.964** from patch tokens inside the lesion box. On a controlled-perturbation panel, CLS sits at chance (0.500–0.524).  (Size/cost: one frozen encoder pass.)
- **Found:** measured on classification AUC, not on downstream report quality.
- **Use:** the justification for keeping 32 visual tokens instead of one vector.

### 6. V3 Learned multi-depth pooling is the modern MultiFusionNet

- **Ref:** round-1 note E4.
- **Architecture:** Attention-pools four depths of frozen RAD-DINO into finding queries, versus a linear head on CLS.
- **Results:** ≈**0.864** mean AUROC vs ≈**0.816** for a linear head on CLS. Layer choice barely matters: blocks 9–12 ≈0.865, blocks 3/6/9/12 ≈0.864.  (Size/cost: small trainable pooling module over a cached grid.)
- **Found:** higher mean accuracy did not reliably shrink subgroup gaps, so subgroup audits are required.
- **Use:** the P1 phase; the direct successor to MultiFusionNet's FDSFM concat.

### 7. V4 Small chest X-ray-pretrained encoders

- **Ref:** round-1 note E6 (EVA-X family).
- **Architecture:** Chest X-ray pretraining at 6M and 22M parameters.
- **Results:** EVA-X-S (22M) beat a five-model ImageNet ensemble, **0.828 vs 0.814** macro-AUROC, with a tenth of the parameters and ≈**7.8×** less latency.  (Size/cost: 6M / 22M.)
- **Found:** classification only; no generative evidence.
- **Use:** the fallback if a head on cached features underfits; also the "small models for trivial tasks" evidence.

### 8. W1 CARE-X

- **Ref:** ReXrank leaderboard entry, 2026 · SigLIP2-so400M + Phi-4-mini 3.8B.
- **Architecture:** Auxiliary classifier heads plus RL on a ≈4.2B VLM.
- **Results:** 1/RadCliQ-v1 **1.213**, GREEN **0.388**, RaTEScore 0.607, RadGraph 0.283, BLEU-2 0.267.  (Size/cost: ≈4.2B; weights not released.)
- **Found:** closed weights; numbers are leaderboard-only.
- **Use:** the stretch target and the "heads plus RL beat raw scale" precedent.

### 9. W2 REVA-PO: stabilising RL for chest X-ray report generation

- **Ref:** Li et al., arXiv **2607.10147** v2, Sep 2026 · code `LiGuo12/REVA_PO`.
- **Architecture:** Two fixes to GRPO for RRG: **RER** (per-response KL weights driven by advantage and reference entropy) and **VAPR** (periodic reset of reference and current policy to the best validation checkpoint). Three-stage pipeline: warm-up, classifier-guided SFT, RL.
- **Results:** CheXpert precision **0.569**, CheXpert F1 **0.506**, RadGraph F1 **0.246** on MIMIC-CXR; BLEU-4 +5.1% on MIMIC, +3.6% on IU-Xray; CheXpert F1 +4.5% and RadGraph F1 +12.8% over prior leaders. RadGraph 0.218 → 0.246 over STREAM.  (Size/cost: LoRA on 3B and 7B Qwen2.5-VL; two RTX 4090s.)
- **Found:** its BLEU-4 reward beat its RadGraph reward on CheXpert F1 (0.506 vs 0.480), so reward weights cannot be assumed.
- **Use:** the reference-discipline choice (resets, not an EMA KL anchor), and a like-for-like baseline because it uses the same datasets and metrics as RL-ACRGNet.

### 10. W3 UniRG-CXR: scaling medical imaging report generation with multimodal RL

- **Ref:** arXiv **2601.17151** v2, 2026.
- **Architecture:** GRPO with composite rule-based, model-based and LLM-based rewards; conditions on image, indication and optional priors.
- **Results:** 1/RadCliQ-v1 **1.18**, RadGraph 0.268, GREEN 0.36, RaTEScore 0.602, BLEU-2 0.259. SOTA across four datasets and two generation settings on the Feb 2026 ReXrank snapshot.  (Size/cost: 9B; open weights.)
- **Found:** trained on IU-Xray too, so its IU numbers are partly in-domain.
- **Use:** the strongest open baseline and the teacher for distillation (W2's own teacher is UniRG-CXR-8B).

### 11. W4 CXRG-SVLM: a parameter-efficient small VLM for multi-view CXR reporting

- **Ref:** *Scientific Reports*, Oct 2026.
- **Architecture:** QLoRA-tuned small VLM, multi-view, findings section, rule-based entity evaluation.
- **Results:** **1.99B** loaded parameters, **38.1M trainable (1.91%)**; IU-Xray ROUGE-L **0.3527**, METEOR **0.2744**; **5.27 s** per report on one GPU. Strongest F1 for normal descriptors; measurable agreement for effusion, pneumothorax and mediastinum.  (Size/cost: one GPU, one T4-class device.)
- **Found:** its own evaluation is rule-based entity matching, not RadGraph or GREEN; the numbers are not comparable with ReXrank.
- **Use:** proof that the 2B + LoRA regime is publishable at this venue level, and the latency benchmark.

### 12. W5 CXRMate-RRG24 / CXRMate-2

- **Ref:** ReXrank entry and round-1 notes A4/B5 · public weights.
- **Architecture:** Small encoder–decoder (0.2B) with SCST and a RadGraph reward; CXRMate-2 is a 3B decoder on frozen RAD-DINO that conditions on the prior study.
- **Results:** RRG24 1/RadCliQ-v1 **0.887**, RadGraph 0.22, GREEN 0.338, RaTEScore 0.521, BLEU-2 0.198. CXRMate-2: BLEU-4 0.245, ROUGE-L 0.421, RadGraph-XL 40.3, CheXbert 48.3, GREEN 46.6, RaTEScore 67.6.  (Size/cost: 0.2B and 3B.)
- **Found:** CXRMate-2 uses priors, so its numbers belong in a separate column.
- **Use:** the single most important comparison — it is RL-ACRGNet's family with a clinical reward, and it beats 7B models at 0.2B.

### 13. W6 MAIRA-2

- **Ref:** Microsoft, 2024–2026 · research licence.
- **Architecture:** 7B medical VLM; grounding, frontal + lateral, prior and indication.
- **Results:** On its own official test (2,461 findings reports): BLEU-4 **0.234**, METEOR 0.419, ROUGE-L 0.384, RadGraph F1 **0.346**, CheXbert micro-14 0.585 / macro-14 0.427. On ReXrank: 1/RadCliQ-v1 **0.694**, RadGraph 0.131, GREEN 0.224.  (Size/cost: 7B.)
- **Found:** the gap between its own numbers and its ReXrank numbers is the clearest evidence in the notes that protocols are not interchangeable.
- **Use:** the "official test" reference and the demonstration that protocol changes rankings (paper 0.384 ROUGE-L vs ReXrank 0.694 1/RadCliQ).

### 14. W7 CheXOne-R1

- **Ref:** ReXrank entry, 2026 · open weights, Qwen2.5-VL-3B, already GRPO-trained.
- **Architecture:** GRPO-tuned 3B chest X-ray reporter.
- **Results:** 1/RadCliQ-v1 **1.023** (best open at ≤3B), RadGraph 0.234, GREEN 0.314, RaTEScore 0.519, **CRIMSON 0.080**, BLEU-2 0.215.  (Size/cost: ≈3B; open weights.)
- **Found:** CRIMSON 0.080 shows a model can rank well on a composite and badly on clinical errors.
- **Use:** the starting checkpoint that skips most SFT, and the cautionary case for single-metric ranking (fifth on 1/RadCliQ, worst-but-two on CRIMSON).

### 15. W8 MedGemma: an open VLM for diverse medical applications

- **Ref:** *Nature Medicine*, Oct 2026 (MedGemma evaluation).
- **Architecture:** Systematic evaluation of MedGemma against general and medical models across tasks, including a compute-normalised comparison.
- **Results:** "medically specialized models such as MedGemma exhibited a distinct performance-efficiency advantage"; **a 500-fold difference in computational cost** between MedGemma 4B and the most expensive comparator, at competitive accuracy on medical vision tasks. Reports were equal or better than the original in **68% of normal** vs **49% of abnormal** studies.  (Size/cost: 4B and larger.)
- **Found:** the 68/49 figure is a study-level statistic on one dataset, not a guarantee.
- **Use:** the "normal is easy" evidence behind the triage gate, and the cost argument.

### 16. W9 CheXalign: preference fine-tuning without human feedback

- **Ref:** ACL 2025 long papers, `2025.acl-long.1342`.
- **Architecture:** Automated preference-pair generation for chest X-ray VLMs; offline DPO and KTO.
- **Results:** SOTA on MIMIC-CXR at the time; KTO moved GREEN 0.249 → 0.328 on CheXagent with **no alignment tax on six other chest X-ray tasks**. Under a GREEN-only objective reports ran **2.51×** longer than the reference; with length control, **1.23×**.  (Size/cost: CheXagent (8B) and CheXagent-2.)
- **Found:** offline DPO cannot optimise a metric the pairs were not built from.
- **Use:** the length-hacking evidence and the "offline preference stage with no reward model" alternative.

### 17. W10 CLARIFID: impression-centric RL with detailed findings

- **Ref:** *Expert Systems with Applications*, Mar 2026, S0957417425042484.
- **Architecture:** Section-aware pretraining (Findings → Impression), then **PPO with the CheXbert F1 of the Impression as the reward**, controlled decoding that completes Findings first, and a ViT multi-view encoder. Inference uses next-token forcing plus report-level re-ranking.
- **Results:** "state-of-the-art clinical efficacy on MIMIC-CXR" (the abstract gives no digits in the excerpt read).  (Size/cost: not stated in the excerpt.)
- **Found:** an Impression-only CheXbert reward is exactly the over-reporting risk OraPO showed (precision 0.24 vs recall 0.83); report precision and recall separately.
- **Use:** the strongest argument that the **Impression** deserves its own reward term, and a PPO baseline against our group RL.

### 18. W11 GRAIL: grounded visual alignment for medical VLMs

- **Ref:** Findings of EMNLP 2026, `2026.findings-emnlp.536`.
- **Architecture:** Uses a frozen expert's anatomical/label priors to **rank candidate reports by image consistency**, combined with textual and clinical rewards. LoRA r=16, α=32 on the decoder's self-attention and MLP.
- **Results:** Covered-label F1 **55.8 → 57.2**; uncovered-label F1 **42.1 → 42.4**, i.e. no degradation outside the expert's label space (−0.3 drop).  (Size/cost: LoRA on a medical VLM; 80 GB A100; batch 8, 3 epochs.)
- **Found:** the expert's label space is CheXpert's top-5, which is narrower than our 14.
- **Use:** the template for a *reranker* that does not narrow the output space, and its coverage metric for "does the reward bias the label space?"

### 19. W12 UR²-MLLM: uncertainty-aware revisit reasoning

- **Ref:** Findings of EMNLP 2026, `2026.findings-emnlp.696`.
- **Architecture:** Three stages — uncertainty-aware perception, grounded multimodal reasoning, clinically faithful generation via RL — plus a data pipeline of uncertainty-aware reasoning trajectories.
- **Results:** not extracted from the excerpt.  (Size/cost: not stated in the excerpt.)
- **Found:** no numbers captured; read the tables before citing.
- **Use:** the closest precedent for making *uncertainty* a first-class training signal rather than a post-hoc gate; a direct competitor to our claim that conformal bands belong inside training.

### 20. W13 DobicVLM: GRPO with programmatic clinical rewards

- **Ref:** arXiv **2607.18988**, 2026.
- **Architecture:** SFT on MedGemma-4B then GRPO with rule-based rewards: structural verification, an anatomical checklist, semantic similarity and length constraints — no neural reward model.
- **Results:** Trained on **1,000** image–report pairs from a private dataset; blinded expert review on **69** held-out cases; best impression accuracy **27.2%** and medical terminology **86.5%**, beating Gemini 2.5 Flash and the MedGemma-4B baseline on most criteria, with minor losses in completeness and referrals.  (Size/cost: 4B; 1,000 pairs.)
- **Found:** private data, 69 cases, no public split. Not reproducible; cite as a design precedent only.
- **Use:** the best evidence that **rule-based rewards suffice** at small data scale, and a precedent for "referrals" as a scored output — directly relevant to the prescription module.

### 21. W14 CURV: coherent uncertainty-aware reasoning for X-ray reports

- **Ref:** NeurIPS 2025.
- **Architecture:** Uncertainty modelling + a structured reasoning module + a **coherence-driven RL** strategy, so the report expresses diagnostic confidence.
- **Results:** qualitative claims of superior interpretability and clinically accurate reports; no digits in the excerpt.
- **Found:** coherence-driven RL is not formal risk control.
- **Use:** the "confidence in text" prior art; our difference is that confidence is *calibrated with a guarantee*, not merely expressed.

### 22. W15 Phrase-grounded APO

- **Ref:** CVPR 2026.
- **Architecture:** Phrase-grounded automatic preference optimisation for chest X-ray report generation, evaluated across several generators (RGRG, XrayGPT, GPT4-inhouse, R2GenGPT, CV2DisGPT2) and datasets (MIMIC-CXR, CheXpert, VinDr, Chest ImaGenome Gold).
- **Results:** Improvements of **8–42%** across evaluation measures on the main datasets and **13.5–78.29%** (mean 39.98%) on Chest ImaGenome Gold.  (Size/cost: applies to any generator; the APO stage is model-agnostic.)
- **Found:** gains are metric-specific and the baselines are weaker than 2026 leaders.
- **Use:** evidence that preference optimisation transfers across generators, which supports applying our reward to both the 0.8B and the 2B writer.

### 23. S1 EditGRPO

- **Ref:** Zhang et al., IJCNLP-AACL 2025 · arXiv **2509.22812** · `taokz/EditGRPO`.
- **Architecture:** Mixed-policy GRPO. Inside each group, interleave the model's own rollouts with minimally edited copies (sentences conflicting with the reference deleted or replaced, similarity-matched), then recompute log-probs and advantages. Built on Dr. GRPO with an unweighted sum of clinical metrics as reward.
- **Results:** Qwen2.5-VL-3B, MIMIC-CXR, average over 7 clinical metrics: SFT (ep3) **0.4401**; GRPO without SFT **0.1735**; SFT+GRPO **0.4228**; SFT+Dr. GRPO **0.4528**; **SFT+EditGRPO 0.4716**; paragraph-level edits 0.4380. RadGraph F1 slightly *lower* (0.2841 vs 0.2959). OOD: IU-Xray 0.4348 vs 0.4160; PadChest-GR **0.2595** vs 0.1926.  (Size/cost: 3B; 4×A100 80 GB, ~5 days for 1,000 steps; LR 1e-6; rollout batch 32.)
- **Found:** LoRA not stated; no forgetting measurement; RadGraph F1 regresses, so report it separately.
- **Use:** the default RL stage shape (memo §5). It is the only paper that fixes the exact failure our writer will have — groups collapsing to "no finding".

### 24. S2 ASFT: anchored supervised fine-tuning

- **Ref:** Zhu et al., ICLR 2026 · arXiv **2509.23753** · `zhuchichi56/ASFT`.
- **Architecture:** Reads DFT as reward-weighted regression; keeps DFT's token-probability weights and adds a light KL to the reference model. LoRA variant is the recommended one.
- **Results:** LLaMA-2-7B on medical data: base 31.38, SFT 33.44, DFT **25.97**, iw-SFT 33.04, **ASFT 42.03**, GRPO 32.53, DAPO 42.25, SFT→DAPO 40.24, **ASFT→DAPO 44.10**. Cost: ASFT-LoRA 0.594 h / 40.70 GB vs SFT 0.524 h / 38.96 GB; DAPO 21.6 h / 488 GB.  (Size/cost: ≈1.13× time and +4% memory over SFT with LoRA (7B reference).)
- **Found:** medical multiple-choice QA on a 2023 text model, not long reports or VLMs. The KL weight is not recorded.
- **Use:** the writer's SFT loss (memo §4).

### 25. S3 EAFT: entropy-adaptive fine-tuning

- **Ref:** Diao et al., 2026 · arXiv **2601.02151** · `PRIS-CV/EAFT`.
- **Architecture:** Traces SFT forgetting to "confident conflicts" — labels on tokens where the model is confident and wrong — and scales each token's loss by the normalised entropy of its prediction.
- **Results:** Qwen3-4B-Thinking on medical data: medical average SFT 73.6 vs EAFT 73.7; general average SFT **81.3 (−4.8)** vs EAFT **84.5 (−1.6)**. Qwen3-4B-Instruct on tool calls: BFCL v3 61.4 vs 60.8; general average **74.8 (−6.3)** vs **77.5 (−3.6)**.  (Size/cost: free — entropy comes from the same logits, no extra model or pass.)
- **Found:** improves retention, not target accuracy. Text only; effect on a later RL stage untested.
- **Use:** always-on gate on the SFT loss, for both writer and agent (memo §4, §8).

### 26. S4 SDFT: self-distillation enables continual learning

- **Ref:** Shenfeld et al., 2026 · arXiv **2601.19897** · in TRL as `trl.experimental.sdft.SDFTTrainer`.
- **Architecture:** On-policy learning from demonstrations. The student generates from the plain prompt; the same model with the demonstration in context is the teacher on those tokens. RL's on-policy data with SFT's dense signal, no reward function.
- **Results:** Qwen2.5-7B-Instruct, new-task accuracy / six-benchmark average — medical: SFT 35.5/60.2, DFT 36.2/64.0, **SDFT 40.2/65.4**, base 30.1/65.5; tool use: SFT 63.2/56.0, **SDFT 70.6/65.4**. With answer-only supervision on Olmo-3-7B-Think: base 31.2, SFT 23.5, **SDFT 43.7**.  (Size/cost: ≈2.5× FLOPs and 4× wall-clock vs SFT.)
- **Found:** needs the model to use an in-context demonstration well; untested on VLMs and report generation.
- **Use:** the prescription agent's SFT, which has few expert trajectories and must keep general tool skills. Also an ablation for the writer.

### 27. S5 Beyond log-likelihood: probability-based SFT objectives

- **Ref:** Li et al., ICML 2026 · arXiv **2510.00526**.
- **Architecture:** Compares NLL against −p-family objectives across 8 backbones, 27 benchmarks and 7 domains, and shows the winner depends on the model's prior for the target data, measured as the mean predicted probability of training tokens before fine-tuning.
- **Results:** Mean predicted token probability — maths (strong) 0.76–0.81, medical (intermediate) 0.50–0.59, puzzles (weak) 0.01–0.07. Medical accuracy NLL vs −p: Qwen2.5-1.5B 35.13 vs 35.02; LLaMA-3.1-8B 47.23 vs 45.89. Model-weak puzzles, exact match: NLL 35.20 vs **−p 0.00**.  (Size/cost: same as SFT.)
- **Found:** text only, medical tasks are QA; for a VLM the prior also depends on projector alignment.
- **Use:** the decision rule for which SFT loss to use (memo §4).

### 28. S6 SFT or RL for tool-calling agents

- **Ref:** Laskar et al., REALM @ EMNLP 2026 · arXiv **2609.17848**.
- **Architecture:** Controlled comparison of LoRA SFT, GRPO and SFT→GRPO on six Qwen3 models (0.6B–32B), three function-calling datasets and their mix, in-distribution and cross-dataset.
- **Results:** LoRA SFT best in-distribution in **15 of 18** settings; GRPO wins **29 of 54** cross-dataset settings by under one point on average; SFT→GRPO "rarely strongest". Qwen3-4B on xLAM: SFT 88.0, GRPO 83.3, SFT→GRPO 84.2 (zero-shot 76.6). Qwen3-0.6B: 85.6 / 79.2 / 81.1 (zero-shot 66.0).  (Size/cost: LoRA from 0.6B to 32B on one 8×H200 node.)
- **Found:** SFT→GRPO split the data in half, handicapping it; tasks are generic function calling, not clinical advice.
- **Use:** the prescription agent's training order — SFT is the main stage, GRPO is the test (memo §7).

### 29. S7 GRASP: group-adaptive hybrid RL-SFT

- **Ref:** Dong et al., 2026 · arXiv **2610.34561** · `sea-comet/GRASP-MedVQA`.
- **Architecture:** Applies RL and SFT to the same rollouts every update: a GSPO-style RL branch on the model's own reasoning, plus an SFT branch on the gold short answer weighted by group accuracy, so all-correct and all-wrong groups still teach.
- **Results:** Qwen3-VL-8B LoRA, exact match (in-domain / OOD open / OOD all): zero-shot 51.9/15.9/25.6; SFT 62.5/22.9/21.2; GSPO 60.4/22.8/28.0; staged SFT→GSPO 63.9/23.0/27.0; HPT switch 68.7/24.2/29.8; **GRASP 71.9/25.5/28.6**. On Gemma 3-4B, leads staged controls by 5.2–7.5 in-domain and 4.8–7.8 OOD.  (Size/cost: rank-32 LoRA on attention+MLP of vision encoder and LM = 102.7M trainable (1.17%); 4×A100 80 GB, 20 h (81 GPU-hours).)
- **Found:** short-answer VQA, not long reports; with a continuous reward the group-accuracy weight must be redefined.
- **Use:** the cheaper alternative to EditGRPO — add an NLL term on the reference weighted by (1 − group mean reward).

### 30. S8 DFT: generalisation of SFT from an RL perspective

- **Ref:** Wu et al., ICLR 2026 · arXiv **2508.05629** · in TRL as `SFTConfig(loss_type="dft")`.
- **Architecture:** Shows the SFT gradient is a policy gradient with an implicit reward inversely proportional to the model's probability of expert actions, then multiplies each token's NLL by that probability (stop-grad) — a one-line change.
- **Results:** Average@16 over five maths benchmarks: Qwen2.5-Math-1.5B base 15.92, SFT 18.01, **DFT 31.58**; with LoRA SFT 16.87 vs **DFT 32.90**. Qwen2.5-VL-3B: MathVerse 35.66 vs 37.54. **On medical QA: 25.97, below both base (31.38) and SFT (33.44)**.  (Size/cost: same as SFT (0.521 vs 0.524 h; 38.90 vs 38.96 GB on LLaMA-2-7B).)
- **Found:** collapses on model-weak tasks (−p exact match 0.00); its gains live where the model already has the knowledge.
- **Use:** the weight function inside ASFT; never used alone on medical text.

### 31. S9 On-policy distillation and teacher choice

- **Ref:** round-1 notes F7/F8.
- **Architecture:** The student writes its own outputs and a teacher scores every token — RL's on-policy data with SFT's dense signal; F8 isolates the teacher's role in what the student retains.
- **Results:** **74.4%** on AIME'24 for **1,800** GPU-hours vs 67.6% for **17,920** with RL. Students of an RL-trained teacher keep OOD skills (relative OOD-change **0.131** vs **1.998** with a base teacher).  (Size/cost: one teacher forward pass per student token.)
- **Found:** plain OPD collapses into repetition on report distillation (see W2's teacher in S-entry AdaOPD, round-2 note I3), so the weighted variant is required.
- **Use:** distilling the 4B writer into the 0.8B one, and the rule "distil from the RL teacher, never an SFT-only one".

### 32. R1 GRPO

- **Ref:** Shao et al. (DeepSeekMath), 2024 · round-1 note C1.
- **Architecture:** Group Relative Policy Optimization: sample G outputs per prompt, use the group mean (and originally std) reward as the baseline, no critic.
- **Results:** Removes "another model of comparable size as the policy model" from memory. Under the same reward, matches or beats SCST (GREEN **41.7** vs 41.5 with LoRA).  (Size/cost: one policy in memory.)
- **Found:** the 2024 loss has known length and difficulty biases, superseded by R2–R4.
- **Use:** the base algorithm.

### 33. R2 DAPO and Dr. GRPO

- **Ref:** round-1 notes C2 (DAPO), C3 (Dr. GRPO).
- **Architecture:** DAPO — token-level loss averaging plus **clip-higher** (ε_low 0.2, ε_high 0.28). Dr. GRPO — drop the length and std normalisations, keep only the mean baseline.
- **Results:** DAPO's fixes take a 32B model from **30 to 50** on AIME. TRL labels GRPO's std normalisation "not recommended".  (Size/cost: one policy.)
- **Found:** no VLM-with-long-text evidence; both were tuned on maths.
- **Use:** `loss_type="dr_grpo"` or `"dapo"` with `epsilon_high=0.28`.

### 34. R3 GDPO

- **Ref:** Liu et al., PMLR **v306**, 2026 (also round-1 note C4).
- **Architecture:** Shows that applying GRPO's normalisation to distinct multi-reward combinations **collapses them into identical advantage values**, destroying training-signal resolution and sometimes causing early failure. GDPO decouples per-reward normalisation before summing.
- **Results:** Consistently beats GRPO on tool calling, maths reasoning and coding reasoning, on both correctness and constraint-adherence metrics.  (Size/cost: free — it is a change to the advantage computation.)
- **Found:** evidence is text-only; report-like rewards untested.
- **Use:** required, because the reward has 5–6 terms (memo §5).

### 35. R4 CISPO and the ScaleRL study

- **Ref:** round-1 note C5; MiniMax ScaleRL, ~400,000 GPU-hours.
- **Architecture:** CISPO clips importance weights so every token keeps a gradient. ScaleRL compares recipes at scale and recommends CISPO, FP32 logits at the LM head, and zero-variance filtering.
- **Results:** 400k GPU-hours of comparison; GSPO diverged in their runs and the MoE run did not recover.  (Size/cost: cluster-scale study; the recommendations are cheap.)
- **Found:** its scale is 100× ours, so only the cheap recommendations transfer.
- **Use:** the robustness check and three free settings (FP32 logits, zero-variance filtering, CISPO).

### 36. R5 GSPO and SAPO

- **Ref:** round-1 note C6; Qwen's SAPO note for Qwen3-VL.
- **Architecture:** GSPO — one sequence-level probability ratio per report, claimed to stabilise MoE RL. SAPO — a soft gate instead of a hard clip.
- **Results:** GSPO's MoE stability claim is contested by R4, which saw it diverge.  (Size/cost: one policy.)
- **Found:** if we use it, report the divergence check, not just the final score.
- **Use:** ablation only, with the MoE arms.

### 37. R6 VAPO

- **Ref:** round-1 "checked, not kept" list.
- **Architecture:** A modern value-based PPO variant with a critic.
- **Results:** SPIRE reports VAPO retaining an advantage on Qwen2.5-7B AIME-2024 (60.4 vs 58.6) at the cost of a separate critic.  (Size/cost: a critic of comparable size — the thing group RL removed.)
- **Found:** irrelevant on 24 GB.
- **Use:** cluster-tier upper bound only.

### 38. R7 C-GRPO

- **Ref:** NeurIPS 2026, round-1 note C-list.
- **Architecture:** Conformal stopping rules for adaptive rollout budgets, with a finite-sample guarantee — the only paper found that puts conformal machinery inside RL.
- **Results:** not extracted.  (Size/cost: free at inference.)
- **Found:** it controls the *stopping* decision, not the output's correctness.
- **Use:** prior art for "conformal inside the loop", and a cheaper alternative for rollout budgeting than a fixed G.

### 39. R8 G²RPO

- **Ref:** Rad et al., PMLR **v306**, 2026.
- **Architecture:** Formalises GRPO as a dynamical flow on the probability simplex and shows it induces a collision field over correct modes, pushing towards a winner-take-all vertex. Adds an advantage bonus **inverse to each mode's probability** to keep under-represented correct modes alive.
- **Results:** 7B and 14B on maths, AIME 2024/2025 — GRPO loses up to **57%** of active correct modes; G²RPO raises correct-mode coverage by **172–205%**, reduces single-mode concentration, prevents late-stage entropy crash, and improves pass@1 by **+1.4 to +7.9** points over GRPO.  (Size/cost: free advantage change.)
- **Found:** "mode" is defined for maths answers; our instantiation (findings combination) is an untested adaptation.
- **Use:** the diversity guard, with the CheXbert label vector as the mode (memo §5, techniques/RL-2026 §2).

### 40. R9 GTPO and GRPO-S

- **Ref:** Tan et al., PMLR **v306**, 2026.
- **Architecture:** Dynamic entropy weighting — distribute reward across tokens (GTPO) or sequences (GRPO-S) in proportion to policy entropy, giving token-specific advantages.
- **Results:** New SOTA on AIME and MATH-500, beating prior entropy-guided baselines.  (Size/cost: small change to the advantage computation.)
- **Found:** entropy-weighted rewards interact with the length guard.
- **Use:** a variant of the G²RPO idea; try one, not both.

### 41. R10 MRPO

- **Ref:** Han et al., PMLR **v306**, 2026.
- **Architecture:** Enforces an **L1** constraint on policy updates instead of a KL: tolerant of low-probability actions, strictly suppressing small probability perturbations, with sparse updates and a TRPO-style monotonic improvement bound.
- **Results:** Doubles GRPO's gains in preference alignment; beats DAPO on mathematical reasoning; beats DPO offline using only binary rewards.  (Size/cost: one policy.)
- **Found:** no vision or generation evidence.
- **Use:** interesting for the offline preference stage; not the main loop.

### 42. R11 SDPO

- **Ref:** Hübotter et al., PMLR **v306**, 2026 ("Reinforcement Learning via Self-Distillation").
- **Architecture:** Treats the current model **conditioned on tokenised feedback** as a self-teacher and distils its feedback-informed next-token predictions back into the policy, converting feedback into a dense signal with no external teacher or reward model. Also works in scalar-only RLVR by using successful rollouts as implicit feedback for failures.
- **Results:** Improves sample efficiency and final accuracy over strong RLVR baselines on scientific reasoning, tool use and LiveCodeBench v6.  (Size/cost: one extra conditioned forward pass per rollout.)
- **Found:** needs feedback text; the mechanism overlaps with R12 and S4 — pick one.
- **Use:** the natural fit for the writer, whose "feedback" is the reference report; it is the principled version of EditGRPO.

### 43. R12 SC-GRPO

- **Ref:** Findings of EMNLP 2026, `2026.findings-emnlp.1766`.
- **Architecture:** Conditions the model on its own **verified** trajectories, measures the per-token KL between the original and conditioned distributions, and uses that KL as a **multiplicative weight on GRPO gradients**. Proves that distilling from such a self-teacher gives infeasible weighted-average solutions when several verified trajectories exist — which is why the KL is used as a weight, not as a distillation target.
- **Results:** **+8.1%** over GRPO and **+5.9%** over DAPO across five benchmarks (maths, code, agentic), with stronger OOD; beats OPD.  (Size/cost: one extra forward pass per group.)
- **Found:** needs a verified trajectory, i.e. a reliable reward; with a noisy reward the "verified" set is wrong.
- **Use:** credit assignment when a group contains several good reports with different wording — exactly our case.

### 44. R13 JANUSPO

- **Ref:** AACL 2026 long papers (`2026.aacl-long.200`).
- **Architecture:** Drop-in GRPO modification with **asymmetric PPO clipping** (ε⁺ < ε⁻, tolerating larger downward than upward updates), an **asymmetric KL schedule** (β_pos < β_neg) that doubles as a free entropy regulator, and a **turn-weighted terminal-reward decomposition** generalising single-turn CoT to multi-turn rollouts.
- **Results:** Qwen2.5-3B-Instruct / GSM8K: 74.8% → **84.3 ± 0.2** across 14 ablations; 7B: 85.3% → **93.6** with no hyper-parameter retuning. Reduces to GRPO exactly when n = 1.  (Size/cost: one policy; no extra memory.)
- **Found:** single-turn text evidence only; no VLM test.
- **Use:** the prescription agent, whose rollouts are multi-turn tool calls (memo §7).

### 45. R14 SPIRE

- **Ref:** EMNLP 2026 main (`2026.emnlp-main.1613`).
- **Architecture:** Unifies partial rollouts, replay and asynchrony with **segment-wise prefix importance sampling** and a variance-aware Rényi-2 clip per segment; one code change (replace the per-token PPO clip), plus a 5-line online variance update.
- **Results:** Best in **13 of 15** method-controlled cells at 1.5B and 7B. Llama-3.1-8B: **+4.9** on MATH-500 and **+5.2** on AIME-2024 over GRPO; gains largest where the off-policy fraction is largest. 6.8k GPU-hours on 8×H100.  (Size/cost: 1.5B and 7B; production rollout infra unchanged.)
- **Found:** the clip is tuned for long CoTs; report length differs.
- **Use:** required if rollouts are replayed or come from a separate vLLM process — the normal setup on one GPU.

### 46. R15 OWPO

- **Ref:** Yang et al., PMLR **v306**, 2026.
- **Architecture:** Decouples optimisation **direction** (set by the verifier) from **magnitude** (set by the reference policy): accelerates alignment where the policy lags the reference, locks gains where it leads. Iterative reference updates create a "ratchet effect".
- **Results:** Beats DAPO, OPD and MOPD; breaks the "fixed prior" bottleneck without an external reference model.  (Size/cost: one policy, no reference kept.)
- **Found:** brand-new, text-only, no replication yet.
- **Use:** strong candidate for the second RL stage (after a learned-judge term is added).

### 47. R16 DeepSeek-V3.2

- **Ref:** DeepSeek-AI technical report · arXiv **2512.02556** · MIT weights, no RL code.
- **Architecture:** Four GRPO fixes — unbiased KL (K3 × `π_θ/π_old`), off-policy sequence masking, **Keep Routing** (replay inference-engine expert choices), **Keep Sampling Mask** (apply the rollout's top-p/top-k mask to `π_θ`). Notes that for maths a weak or absent KL penalty can be better.
- **Results:** Post-training budget >10% of pretraining cost; >1,800 agentic environments, 85,000 prompts. No ablation numbers for the four fixes.  (Size/cost: ≈685B — only the recipe transfers.)
- **Found:** descriptive, from a 685B MoE at long context; on a dense 4B with one on-policy update per batch, masking may do nothing. Not checked whether TRL/verl/vLLM can return sampling masks and routing indices.
- **Use:** the sampling mask and staleness masking by default; Keep Routing for the MoE arms (memo §5).

### 48. R17 DeepSeek-R1

- **Ref:** DeepSeek-AI, *Nature* **645**, 633–638, 2025 · arXiv **2501.12948**.
- **Architecture:** R1-Zero with GRPO and only rule-based accuracy + format rewards, no SFT; then R1 with SFT and two RL stages. The v2/Nature version adds hyper-parameters, cost, a reward-hacking case and a language-consistency ablation.
- **Results:** R1-Zero LR 3e-6, KL 0.001, 16 samples/question, 32k→64k length. Cost 147K H800 GPU-hours total (R1-Zero 101K). **Reward hacking:** with a helpful reward model, reward rises while CodeForces falls (Suppl. B.5). Distilled 32B beats Qwen2.5-32B-Zero on all benchmarks.  (Size/cost: ≈684B; 64×8 H800.)
- **Found:** ε = 10 and 64k lengths are not settings for short LoRA reports.
- **Use:** three design rules — rule-based main reward plus an independent hacking monitor; expect any style term to cost accuracy; **distil before RL** (memo §5, §8).

### 49. R18 SFT forgets more than RL

- **Ref:** round-1 note F3.
- **Architecture:** Compares forgetting after SFT and after GRPO at similar target gains.
- **Results:** Llama-3.1-8B IFEval **−27.8** (SFT) vs **−3.4** (GRPO); Qwen-2.5-7B MMLU −14.6 vs −0.2. Regenerating SFT data each epoch shows mild-to-no forgetting. Protection comes from **on-policy data**, not the KL term.  (Size/cost: text models.)
- **Found:** no report-generation measurement.
- **Use:** the retention strategy's foundation (memo §8).

### 50. R19 CFA: a continual-learning defence that holds

- **Ref:** round-1 note F4.
- **Architecture:** A Gauss–Newton generalisation of EWC applied during RL; measured with worst-k held-out drop.
- **Results:** GRPO on medical VQA cut one held-out benchmark of a 2B VLM by **67.4%** (−36.0% with KL) while the suite average stayed flat; CFA held it to **−0.3%**. Across nine domain×scale cells CFA kept the worst drop between 0.1% and 9.1%, where every baseline lost ≥36% somewhere. Costs ≈**11%** extra time per step.  (Size/cost: +11% step time.)
- **Found:** unreplicated preprint; the 10% threshold is note F's inference.
- **Use:** the retention intervention when any held-out drop exceeds ~10%.

### 51. R20 Forward KL predicts forgetting

- **Ref:** round-1 note F2.
- **Architecture:** Label-free monitor — forward KL between the tuned and base policy on the new task's inputs.
- **Results:** R² **0.96** on a toy task, **0.71** for LLMs.  (Size/cost: free under LoRA (adapter off = the base).)
- **Found:** weaker for LLMs than the toy task; a monitor, not a guarantee.
- **Use:** the per-step forgetting monitor.

### 52. R21 StepRS-GRPO

- **Ref:** arXiv **2610.00661** v2, Oct 2026.
- **Architecture:** For diffusion LLMs, varies the risk coefficient of the group-advantage transformation across denoising states; for binary rewards this is a prompt- and state-dependent rescaling of centred advantages.
- **Results:** Improves pass@1 and pass@k coverage over centred GRPO while increasing answer diversity, across several dLLM backbones.  (Size/cost: same trainer.)
- **Found:** diffusion LMs only.
- **Use:** no. Logged because "risk-sensitive group advantage" may become relevant if the writer moves to a diffusion decoder.

### 53. R22 DeepSeek-V4

- **Ref:** arXiv **2606.19348**, 2026 · MIT weights, no training code.
- **Architecture:** Post-training: per-domain specialists (SFT then GRPO), a **generative rubric judge where "the actor network natively functions as the GRM"**, and multi-teacher **on-policy distillation** to merge specialists, minimising `Σ_i w_i · KL(π_θ ‖ π_E_i)` on student trajectories.
- **Results:** V4-Pro 1.6T total / 49B active; V4-Flash 284B / 13B; >32T pretraining tokens; at 1M context, 27% of V3.2's per-token FLOPs and 10% of its KV cache.  (Size/cost: not reproducible here; only the recipe.)
- **Found:** a model that judges its own output can collude with itself — keep a frozen judge for monitoring.
- **Use:** the 0.8B distillation recipe and LoRA-specialist merging (memo §8, techniques/RL-2026).

### 54. R23 DeepSeek-V4.1-Flash

- **Ref:** arXiv **2609.19969**, Sep 2026 · MIT weights.
- **Architecture:** Multimodal MoE (552B, 16B active decoding) with cross-layer KV reuse and an FP4 cache; images pass a **3×3 pixel-unshuffle** that folds each neighbourhood into channels before the projector. Documents two async-RL problems: **length bias** (short rollouts finish first and dominate early batches) and **stale tokens** (fix: bound the off-policy ratio and mask stale tokens).
- **Results:** Global KV cache 890 bytes/token, ≈1/4 of V4-Flash; 45T multimodal pretraining tokens.  (Size/cost: 552B backbone.)
- **Found:** infrastructure description, no ablations; a 9× token cut on chest X-ray is untested.
- **Use:** the pixel-unshuffle (9× fewer visual tokens, no new parameters — techniques/SMALL-MOE §4) and, if rollouts are asynchronous, keep them synchronous or drop early short returns.

### 55. D1 Qwen3.5 family

- **Ref:** model cards, 2026 · Apache-2.0 · no technical report.
- **Architecture:** Hybrid decoder mixing **Gated DeltaNet** (constant-size recurrent state) with gated full-attention layers. Sizes 0.8B / 2B / 4B / 9B dense plus a 35B-A3B MoE. Qwen3.6-35B-A3B: 35.95B total, 3B active, 256 experts (8 routed + 1 shared).
- **Results:** The 4B card reports MMMU 77.6, SLAKE 76.1, MedXpertQA-MM 42.9 — above Qwen3-VL-30B-A3B (68.8 on SLAKE). **Self-reported.**  (Size/cost: 4.66B dense for the 4B; 2.27B for the 2B.)
- **Found:** no technical report; LoRA and RL tooling for Gated DeltaNet layers was not verified; feeding external visual embeddings into it is untested.
- **Use:** the main writer.

### 56. D2 MedGemma 2 family

- **Ref:** model cards, Dec 2026.
- **Architecture:** Medical VLMs on Gemma 4: a 4B (E4B) and a 26B MoE with 3.8B active.
- **Results:** The 26B MoE beats its 4B on CheXpert macro-F1, **51.2 vs 48.8**; reports equal-or-better than the original in **68% normal / 49% abnormal**.  (Size/cost: 8.0B stored / 4.5B effective (E4B); 25.2B / 3.8B (26B-A4B); gated.)
- **Found:** days old at the time of research; no report-generation metric on its card.
- **Use:** the escalation writer, and the E4B as a decoder ablation.

### 57. D3 Gemma 4 E4B

- **Ref:** model release, 2026 · Apache-2.0.
- **Architecture:** The open route to the MedGemma 2 architecture.
- **Results:** MIMIC top-5 macro-F1 **74.2** vs **86.3** for MedGemma 2 4B — i.e. general weights lose 12 points to medical tuning on chest X-ray classification.  (Size/cost: ≈8B stored / 4.5B effective.)
- **Found:** classification, not generation.
- **Use:** the "general model is not a substitute for a tuned one" control.

### 58. M1 DeepSeekMoE

- **Ref:** round-1 note D6.
- **Architecture:** Fine-grained routed experts plus a **shared expert** that is always on, with loss-free load balancing.
- **Results:** DeepSeekMoE 16B matches LLaMA2 7B at about **40%** of the compute.  (Size/cost: 16B / ~2.8B active.)
- **Found:** pretraining-time design; we borrow the routing pattern only.
- **Use:** the design pattern for the routed-LoRA ablation (frozen base as shared expert).

### 59. M2 MedLiT

- **Ref:** *Redefining lightweight vision models for healthcare AI*, PMC13267714, May 2026.
- **Architecture:** Streamlined MoE with SwiGLU FFNs, grouped-query attention and depth-wise scaling; masked-autoencoding pretraining on ImageNet + MedMNIST, then fine-tuning on 12 MedMNIST 2D subsets.
- **Results:** MedLiT-seed best AUC on 4 subsets and second-best on 2, beating models with **10–20×** more parameters; MedLiT-nano matches or beats ResNet-18 and AutoML baselines. Increasing **embedding size** helped more than increasing **expert count**.  (Size/cost: on the order of **2M parameters**.)
- **Found:** MedMNIST-scale classification; multi-label performance is a stated limitation.
- **Use:** the "small models for trivial tasks" evidence and the embedding-vs-experts lesson.

### 60. M3 MoE-style adapters (LoRAMoE, MixLoRA, HydraLoRA, MoLE)

- **Ref:** round-1 notes D-list and F-list.
- **Architecture:** Route between several LoRA adapters instead of adding experts to the backbone.
- **Results:** LoRAMoE kept world knowledge as SFT data grew; CoPre-MoE used shared-and-private experts for continual instruction tuning. **No RL evidence, and no VLM report-generation test.**  (Size/cost: k adapters of rank r.)
- **Found:** SFT-era retention evidence only.
- **Use:** the design space for the ablation; M6 supersedes it with an actual retention number.

### 61. M4 MoPET

- **Ref:** arXiv **2607.29462**, Aug 2026.
- **Architecture:** Mixture of **parameter-efficient fine-tuned experts** — a learned router sends each input through a subset of a heterogeneous pool of LoRA and BOFT experts, with a dynamic minimum-size sampler and per-dataset heads for scale imbalance and disjoint label spaces. No modality labels at routing time.
- **Results:** Across 12 medical datasets, PEFT beat full end-to-end updates; the mixture beat isolated per-domain adapters on four heterogeneous datasets; auxiliary datasets acted as a performance booster.  (Size/cost: adapter-sized, so 24 GB-friendly.)
- **Found:** classification only; no generation, no RL.
- **Use:** evidence that a learned router over PEFT experts is trainable at our budget.

### 62. M5 MoE-ViE

- **Ref:** ECCV 2026.
- **Architecture:** Fine-grained MoE vision encoder with kernel optimisation and magnitude-aware loss-free load balancing.
- **Results:** Largest model comparable to a SOTA dense encoder **1.7× larger** while running at **76% of its latency**; beats dense and prior MoE encoders at all scales.  (Size/cost: encoder-scale.)
- **Found:** natural images/video, not radiographs; pretraining-time architecture.
- **Use:** the only clean evidence that MoE buys efficiency at matched quality in vision.

### 63. M6 MedQwen / Sparse Spectral LoRA

- **Ref:** CVPR 2026.
- **Architecture:** Initialises each routed expert from **non-overlapping SVD segments** of the pretrained weight, with residual compensation and scaling for stable expert specialisation and consistent routing under distribution shift.
- **Results:** Across **23 medical datasets** (VQA, report generation, radiology classification, hallucination mitigation): approaches full fine-tuning on zero-shot classification with **339× fewer trainable parameters**; reduces sequential forgetting to **~5%** where strong baselines degrade by **>20–50%**.  (Size/cost: LoRA-scale.)
- **Found:** the forgetting metric is classification-focused; report-generation retention is not separately reported.
- **Use:** the retention mechanism for claim C4 and hypothesis H8 (memo §3, §8).

### 64. M7 Generalist vs specialist medical VLMs

- **Ref:** arXiv **2506.17337** v4, Mar 2026 · `ubc-tea/MedVLMBench`.
- **Architecture:** First systematic paired comparison of generalist and specialist medical VLMs across imaging domains, in- and out-of-distribution.
- **Results:** Specialists better off-the-shelf in-distribution, but "lightweight fine-tuning enabled generalist VLMs to match or exceed specialist performance across most ID tasks", with **stronger OOD generalisation**; specialists often degraded on transfer.  (Size/cost: benchmark study.)
- **Found:** benchmark coverage, not report generation.
- **Use:** the justification for tuning a generalist Qwen3.5 rather than starting from a specialist.

### 65. C1 Conformal Alignment

- **Ref:** round-1 note G1.
- **Architecture:** Conformal **selection**: an alignment predictor trained on design data, a threshold set on calibration data, certifying which generated outputs to trust with FDR control.
- **Results:** Certifies generated MIMIC-CXR reports with realised FDR tight at target; "hundreds of reference data suffice". In the scoping review (C8): EFDR **0.234** at target 0.2 with power **0.604** on MIMIC-CXR.  (Size/cost: CPU once features are cached.)
- **Found:** the definition of "aligned" decides what the guarantee means — see C8's ρ finding.
- **Use:** layer 3, the report gate (memo §6.1).

### 66. C2 Cost-aware conformal deferral

- **Ref:** Kwon & Kim, *Scientific Reports* **16**, 10016, Feb 2026.
- **Architecture:** Selective prediction for clinical triage: calibrated probabilities, split CP, a **Mondrian variant for group-conditional coverage**, an importance-weighted variant for shift, and a **single deferral threshold chosen to minimise expected clinical cost** on held-out calibration data.
- **Results:** Early sepsis prediction — error on retained cases reduced by **49.6%** in-distribution and **46.7%** out-of-distribution; 8,401 accesses, 25 citations.  (Size/cost: CPU.)
- **Found:** single-label binary outcome, not 14 co-occurring findings.
- **Use:** the escalation policy's operating point (memo §6.4), replacing a flat α with a cost matrix.

### 67. C3 ConfGuide

- **Ref:** arXiv **2604.14980** v2, 2026.
- **Architecture:** Finetuning-free pipeline: an ML model produces multi-label pathology predictions, **CRC selects a prediction set with a capped false-negative rate**, then a VLM generates arguments **for and against** each alternative decision, grounded in the risk-controlled set, for a physician to decide.
- **Results:** Preliminary evaluation on multi-label chest X-ray pathology classification; the paper frames its contribution as the pipeline and the argument structure, not a metric win.  (Size/cost: inference only, no training.)
- **Found:** preliminary; the guidance quality is not quantitatively benchmarked in the excerpt read.
- **Use:** the bridge between the report gate's prediction set and the prescription module's option list (memo §6.4, §7).

### 68. C4 CAP: conformalized abstention policy

- **Ref:** Tayebati et al., PMLR **v304**, Apr 2026.
- **Architecture:** Integrates CP with **deep RL** to learn a **per-instance** conformal risk level: the policy chooses point prediction, set prediction or full abstention, driven by downstream utility. Introduces **Policy-Calibrated Coverage** so the learned policy's empirical coverage reliably estimates true expected performance.
- **Results:** Holds **90%** target coverage; hallucination-detection AUROC **+22.2%**; uncertainty-guided selective-generation AUARC **+21.2%**; calibration error reduced **>70%**; extends to free-form generation by learning an optimal risk level **per sub-claim**.  (Size/cost: one RL policy on top of a frozen model.)
- **Found:** the guarantee is conditional on the learned α — hence their Policy-Calibrated Coverage; any adaptation of our own must report it.
- **Use:** the closest prior art for "conformal inside RL". Our difference: per-finding guarantees from the worst-finding law, not one per-instance risk level (memo §6.4).

### 69. C5 StratCP

- **Ref:** Moon, Jin, Saleh, Gusev, Zitnik, medRxiv, Oct 2026 (DOI 10.64898/2026.02.23.26346927).
- **Architecture:** Stratified conformal prediction that decides, **per patient**, whether a foundation-model prediction may directly guide care or the patient should be deferred, controlling FDR at a user-set level. Builds on conformal selection plus **selection-conditional conformal prediction**, and returns prediction sets **with coverage conditional on deferral**.
- **Results:** Applied to retinal imaging, H&E whole-slide histopathology and longitudinal data (no single headline metric in the excerpt).  (Size/cost: CPU post-hoc.)
- **Found:** preprint; single-label disease status per patient, not multi-label findings.
- **Use:** the two-arm design of the triage gate, and the deferral-conditional coverage metric that our paper must report (memo §6.4, techniques/CONFORMAL §5).

### 70. C6 SCoRE: selective conformal risk control

- **Ref:** arXiv **2603.24704**, 2026.
- **Architecture:** Selective CP with **e-values**, for **any** user-defined, bounded, continuously-valued risk, with two kinds of guarantee on the risk among the cases the system trusts; handles covariate shift with doubly robust calibration.
- **Results:** General risk control framework; graded asymmetric risks supported.  (Size/cost: CPU.)
- **Found:** needs a risk function the clinician agrees with; that is a study of its own.
- **Use:** the report gate when "acceptable" is graded and asymmetric (memo §6.4), and the second-hospital calibration.

### 71. C7 IntroConformal

- **Ref:** EMNLP 2026 main (`2026.emnlp-main.2585`).
- **Architecture:** Training-free conformal **factuality** control for large VLMs using introspective signals — **layer-wise semantic stability** and a **verification probability** — with CRC on response-level non-factual risk, no external verifier.
- **Results:** `S_prob` discriminates factual from non-factual better than CLIP-based verification and generation-time confidence, giving **lower abstention at valid coverage**.  (Size/cost: one forward pass.)
- **Found:** response-level, not finding-level.
- **Use:** free features for the alignment predictor; a model-internal signal to compare against report-text-vs-band conflict (memo §6.4).

### 72. C8 Uncertainty-aware LLMs: a scoping review of conformal methods

- **Ref:** *Philosophical Transactions of the Royal Society A*, **384**(2327), 20260061, Aug 2026.
- **Architecture:** Surveys conformalised selection methods for LLMs, tabulates FDR-controlling methods, and works through selection, deferral and abstention with an example.
- **Results:** Conformal Alignment **EFDR 0.214** (mean over 2 LLMs × 2 datasets) and **0.234 on MIMIC-CXR**, power 0.890 / 0.604; COIN-CP EFDR **0.224**, power 0.844.  (Size/cost: survey.)
- **Found:** a review; the underlying numbers come from the primary papers.
- **Use:** the reference table for choosing a selection method, and the source of the like-for-like FDR numbers.

### 73. P1 RadAgent

- **Ref:** arXiv **2604.15231** (v2), 2026.
- **Architecture:** A **14B language agent** trained with **GRPO** to orchestrate ten chest-CT tools. It first calls a 3D VLM (CT-Chat) for a draft, then traverses a clinician-reviewed checklist item by item, verifying and refining until evidence suffices.
- **Results:** Large accuracy gains over CT-Chat on internal and external benchmarks, significantly more robust under adversarial conditions; reaches **37.0%** on a faithfulness metric (unnormalised).  (Size/cost: 14B agent plus tool models.)
- **Found:** chest CT, 14B, needs a cluster; our version must run at ≤4B.
- **Use:** the blueprint for "call the report generator first, then verify with other tools" (memo §7).

### 74. P2 ACTOR

- **Ref:** EMNLP 2026 main (`2026.emnlp-main.2402`).
- **Architecture:** Agentic CT reasoning where every intermediate state is a human-readable image matching PACS operations; builds **ActiveCTR-Bench** (7 tasks, 7,112 vision-verified items), synthesises **108K** multi-turn trajectories, and trains a **7B** model with SFT + GRPO.
- **Results:** **73.2%** closed-ended accuracy, **44.2** LLM-J. Tool images provide task-critical evidence; RL increases measurement intensity. A radiologist collaboration study found **+11.0 LLM-J** and **−33% reading time**.  (Size/cost: 7B; 108K synthesised trajectories.)
- **Found:** CT, not radiography; the reading-time result is from a small study protocol.
- **Use:** evidence that synthesised trajectories plus GRPO yield measurable workflow gains (reading time), which is the kind of outcome metric a prescription module needs.

### 75. P3 LA-CDM: language agents for clinical decision making

- **Ref:** ICLR 2026.
- **Architecture:** Two agents sharing LLM weights — a **hypothesis agent** trained by SFT for accurate hypotheses and by RL for uncertainty awareness, and a **decision agent** trained by RL for decision-making. Proves that an optimal policy under their reward design produces **perfectly calibrated confidence expressions**.
- **Results:** Theoretical calibration result plus empirical clinical decision-making results (numbers not extracted).  (Size/cost: shared weights, two objectives.)
- **Found:** no numbers captured; read the tables.
- **Use:** the only paper found that **learns** calibrated confidence language rather than post-hoc calibrating it — the strongest precedent for the prescription module's abstention wording.

### 76. P4 MMedAgent-RL

- **Ref:** ICLR 2026.
- **Architecture:** RL framework for multi-agent medical collaboration that mimics a clinical **triage-and-referral** system: GP → specialist(s) → GP, with **curriculum RL** (easy → medium → hard) and entropy regulation, training a primary model to handle noisy or conflicting specialist input.
- **Results:** Strong performance across multiple medical VQA datasets; format and accuracy rewards (0/0.5 and 0/1).  (Size/cost: multi-agent; sizes not extracted.)
- **Found:** VQA, not generation; "specialists" are simulated agents, not clinicians.
- **Use:** the curriculum and the triage→referral structure, which is the prescription module's workflow in miniature.

### 77. P5 GPT-4o for automated follow-up determination

- **Ref:** *Scientific Reports*, Apr 2026 (`s41598-026-40317-9`).
- **Architecture:** Zero-shot prompting of GPT-4o on radiology request forms to specify **the exact timeframe and imaging modality** for follow-up, against a reference standard, over 100 test cases across four subspecialties.
- **Results:** 100-case test set; prompt refined over 10 development cycles on 4 cases with 5 repeats each for consistency.  (Size/cost: API inference.)
- **Found:** the excerpt read does not give accuracy; read the results table before citing.
- **Use:** the evaluation template for the prescription task (exact modality + timeframe), and the non-RL baseline.

### 78. P6 Guideline retrieval over ACR Appropriateness Criteria

- **Ref:** round-1 note H7.
- **Architecture:** A fine-tuned ColBERT-style retriever over ACR Appropriateness Criteria, retrieve-then-select.
- **Results:** recall@10 **93.9%**, exact-match clause selection **81%**.  (Size/cost: a small retriever.)
- **Found:** US guideline corpus; other health systems need their own.
- **Use:** the `lookup_guideline` tool; the 81% selection ceiling is why the module must abstain rather than guess.

### 79. P7 FDA CDS guidance, January 2026

- **Ref:** US FDA guidance on clinical decision support software, Jan 2026 · round-1 note H2.
- **Architecture:** Sets the criteria under which clinician-facing advice software is **not** a medical device. Software that **analyses a medical image** fails the first criterion "whatever it outputs"; the non-device examples start from a radiologist's findings.
- **Results:** not applicable — a regulatory document, not an experiment.  (Size/cost: not applicable.)
- **Found:** US-only and non-binding; EU MDR Rule 11 classification is UNVERIFIED.
- **Use:** the reason the prescription module's input is the **signed report text**, and the reason the paper must not call the full pipeline "non-device CDS" (memo §7).

### 80. P8 Follow-up recommendation detection

- **Ref:** round-1 note H5.
- **Architecture:** Attention BiLSTM and GPT-4 baselines for detecting whether an impression contains a follow-up recommendation.
- **Results:** BiLSTM **F1 0.979** on impressions; GPT-4 **0.969** on 2,000 MIMIC-CXR reports.  (Size/cost: tiny (BiLSTM) to API.)
- **Found:** retrieval of the labels is unconfirmed.
- **Use:** the "detect" sub-task of the prescription module, and its cheapest baseline.

### 81. T1 SDR: set-distance rewards make the reward permutation-invariant

- **Ref:** *SDR: Set-Distance Rewards for Radiology Report Generation*, arXiv 2606.00440, 2026.
- **Architecture:** Splits each report into sentences, embeds them with a frozen sentence transformer, and uses **set-to-set distance** between generated and reference embedding sets as a continuous, permutation-invariant GRPO reward. Two datasets; Qwen3-VL-2B/4B and Gemma3-4B.
- **Results:** vs SFT and vs exact-match GRPO, average **relative** gains of **+6.80% BERTScore, +7.82% RadGraph F1, +4.45% CheXbert F1**. The same distance does test-time best-of-N: **+16.4% BERTScore** over random selection on their models and on Mistral-Small, Gemini-2.5-Flash-Lite and GPT-4o-mini. Used as a streaming signal, pruning low-scoring candidates mid-generation cuts generated tokens by **>50%** with quality preserved.  (Size/cost: no extra parameters; one frozen embedder; two forward passes per comparison.)
- **Found:** distances to a bank of training reports reward *typicality* as well as correctness; a report can be close to the reference set and wrong in the same way the corpus is wrong.
- **Use:** this is the paper behind round-1 note A7, now with an ID and numbers. It **replaces the token-F1 term** in the reward with a set distance, and supplies mid-generation pruning as the cheap form of test-time scaling (memo §5, §10).

### 82. T2 CCS: clinical consensus beats text-similarity for best-of-N

- **Ref:** *CCS: Clinical Consensus Selection for Radiology Report Generation*, arXiv 2605.30131, 2026.
- **Architecture:** Decoder-agnostic inference-time selection. Samples a rollout pool, scores every candidate by its **mean consensus with the rest of the pool** under a radiology-adapted multimodal embedder (Qwen3-VL-Embed), and returns the winner.
- **Results:** beats single-path decoding and generic best-of-N across **three datasets** and several radiology MLLMs, with the clearest gains on **clinical** metrics. The image-grounded utility is shown to be a selection axis **distinct from textual consensus**.  (Size/cost: N generations per study plus N² embedding comparisons (or N against a summary); no training.)
- **Found:** consensus is not correctness — a pool that is confidently wrong agrees with itself. Report selection accuracy against an oracle top-1.
- **Use:** the inference-time selector for the study gate's "confident" branch (memo §6.3). No trained verifier needed.

### 83. T3 Transition-aware best-of-N: longitudinal selection with no training

- **Ref:** *Transition-Aware best-of-N sampling for Longitudinal Chest X-ray Reports*, arXiv 2606.28393, 2026.
- **Architecture:** First training-free longitudinal best-of-N. Each report becomes an unordered sentence set; each (prior, current) pair is reduced to a **directional vector** via four set-to-set distances (mean-shift, novelty residual, directed-Hausdorff anchor, cost-weighted optimal transport); candidates are scored by cosine distance to a cached bank of ground-truth transition vectors (min or kNN).
- **Results:** beats random selection across the board on a multi-visit AP/PA cohort, three prompts, three generators; **largest relative gains on the Impression section** — the section where change is stated.  (Size/cost: no training; a cached bank of transition vectors.)
- **Found:** multi-visit AP/PA cohort; the transition bank is MIMIC-specific.
- **Use:** the selection rule whenever a prior exists. Pairs with the prior-aware arm (memo §2, L1).

### 84. T4 The oracle best-of-N ceiling

- **Ref:** *Best-of-N Verification for Radiology Report Generation*, MSc/FA thesis, University of Stuttgart, 12 Aug 2026.
- **Architecture:** Quantifies the **oracle** best-of-N upper bound on LLaVA-Rad candidate pools using CheXbert clinical efficacy and RadEval, then builds a verifier mapping N candidates to one report.
- **Results:** the thesis's stated premise is that best-of-N quality is bounded by the **verifier, not the generator**; oracle ceiling computed per pool size.  (Size/cost: a fixed candidate pool, freely subsampleable to any N.)
- **Found:** a thesis, not peer-reviewed; LLaVA-Rad pools only.
- **Use:** the number to quote when justifying verifier work rather than more decoding. Also the cheapest possible baseline to report.

### 85. T5 FlexiVe / Solve-Detect-Verify: a small verifier is enough

- **Ref:** *Solve-Detect-Verify: Inference-Time Scaling with Flexible Generative Verifier*, ACL 2026 long, aclanthology 2026.acl-long.2190.
- **Architecture:** Trains a generative verifier that flexibly judges partial solutions; at inference, a likelihood probe detects when a solution is complete (curbing overthinking) and the verifier gives targeted correction.
- **Results:** new open-source SOTA on **ProcessBench**, beating GenPRM-32B with **~2.3× fewer TFLOPS and 15× less training data**. Full pipeline reaches **83.3% on AIME 2024** with significantly fewer tokens.  (Size/cost: small verifier, cheap inference.)
- **Found:** maths; the "completeness probe" has no direct report analogue.
- **Use:** justifies a **≤1B verifier** for the reward firewall and for test-time selection (memo §5, §6.3).

### 86. T6 SMK-RRG: self-critique as a no-training baseline

- **Ref:** Allaberdiev et al., *Radiology Report Generation via Self-Critical Multisource Knowledge Reasoning with LLMs*, **IET Software**, 2026.
- **Architecture:** Self-critical thought prompting: multi-stage candidate generation → LLM self-critique → CheXbert-guided clinical selection, with structured clinical knowledge and pathology-aware visual evidence in the prompt.
- **Results:** reported improvements in accuracy, interpretability and clinical consistency over baselines on public CXR benchmarks.  (Size/cost: several LLM calls per study.)
- **Found:** no gradient; cost per study is high; numbers are not on ReXrank splits.
- **Use:** the prompt-only baseline that any RL improvement must beat (memo §10 ablation ladder).

### 87. K1 DRRG: a discrete diffusion decoder beats autoregressive ones while smaller

- **Ref:** *DRRG: A Discrete Diffusion Framework for Radiology Report Generation*, arXiv 2608.24105, 2026.
- **Architecture:** Formulates RRG as iterative **masked-token denoising** with a diffusion LLM; adds a clinical-entities-aware complementary mask (better supervision coverage of clinically important tokens) and a concept-conditioning module injecting image-derived concepts.
- **Results:** MIMIC-CXR **BLEU-4 0.210, CheXpert-F1 0.549, RadGraph-F1 0.281, GREEN 0.360, RaTEScore 0.604** — beating compared methods on most metrics **despite a substantially smaller LLM decoder**. Also run on CheXpert Plus.  (Size/cost: many denoising steps unless distilled; smaller decoder than AR baselines.)
- **Found:** green 0.360 while Green is precision-degenerate (see N3); RL on discrete diffusion LMs is very young (round-2 note: StepRS-GRPO is diffusion-only and untested here).
- **Use:** the strongest evidence that **decoder family, not parameter count, is the lever**. Add as an arm of the R4 decoder ablation (memo §3, §9).

### 88. K2 ECHO: one-step block diffusion, 8× faster

- **Ref:** *ECHO: Efficient Chest X-ray Report Generation with One-step Block Diffusion*, arXiv 2604.09450, ECCV 2026; code `github.com/midea-ai/ECHO`.
- **Architecture:** Converts a pretrained autoregressive model into a **one-step-per-block** decoder. *Direct Conditional Distillation* builds non-factorized supervision from on-policy teacher trajectories to beat the mean-field bias of token-factorized denoisers; *Response-Asymmetric Diffusion* cuts training FLOPs.
- **Results:** **RaTE +64.33%, SemScore +60.58%**, up to **8× inference speedup** (390% in the paper's own phrasing) with negligible clinical-accuracy loss; **training FLOPs −72.3%** (~3.61× faster training). Bilingual EN/ZH.  (Size/cost: one decoding step per block; fused block KV cache.)
- **Found:** the headline gains are on RaTE/SemScore, not GREEN; a +64% single-group claim needs replication.
- **Use:** the latency answer if the conformal loop makes N-sample inference expensive — one-step blocks make a 4-sample pool affordable (memo §3, §9).

### 89. K3 SEDRRG: discrete diffusion with evidence gating

- **Ref:** *Structured evidence-guided discrete diffusion for image-conditioned radiology report generation*, **Scientific Reports**, 2026 (s41598-026-60948-2).
- **Architecture:** Full-sequence denoising conditioned on Swin-V2 global + patch evidence, with **denoising-time global-local gating** and multi-factor structured supervision (medical token/phrase cues, image-text alignment, section organisation).
- **Results:** motivated by two failures it targets — AR error propagation of early entity/negation/anatomy errors, and language-prior reliance under weak visual evidence.  (Size/cost: iterative denoising.)
- **Found:** limited baselines; no public comparison on ReXrank.
- **Use:** shows the *same* failure modes RL fights (early-token lock-in, language prior) can be attacked at the decoder; useful in related work.

### 90. K4 DiffusionGemma-26B: any-order infill is the drafting affordance

- **Ref:** *Discrete Diffusion Language Models for Interactive Radiology Report Drafting*, arXiv 2607.01436, 2026.
- **Architecture:** Adapts a **mixture-of-experts diffusion LM** (DiffusionGemma-26B, 3.8B active) with LoRA and compares it to its same-size AR sibling (Gemma-4-26B) under an identical recipe on medical VQA.
- **Results:** diffusion matches or exceeds AR on **all** benchmarks (SLAKE 0.700→**0.863** fine-tuned vs AR 0.817; VQA-RAD 0.649 vs 0.649; VQA-Med 0.666 vs 0.631); decoding **3.5–4.4× faster**; the fine-tuned 3.8B-active model is competitive with frontier VLMs.  (Size/cost: 26B total / 3.8B active — an MoE diffusion model.)
- **Found:** VQA, not RRG; scored by an LLM judge (Claude Sonnet 4.6), so verbosity effects are only partly controlled.
- **Use:** the technical basis for the **interactive drafting** mode of the report tool: fill or rewrite one region/section without regenerating the report (memo §7). Also a datapoint that MoE + diffusion coexist.

### 91. K5 RoentMod: synthetic edits as a shortcut test

- **Ref:** *RoentMod: a synthetic chest X-ray modification model to identify and correct image interpretation model shortcuts*, **npj Digital Medicine**, 2026 (s41746-026-02497-6).
- **Architecture:** Text-guided CXR editing (Stable Diffusion image encoder + CLIP text encoder + RoentGen denoising U-Net) that changes a named attribute while preserving patient identity; used to test whether interpretation models rely on off-target pathology as a shortcut, and whether training on edited images removes it.
- **Results:** identifies genuine off-target shortcuts and improves interpretation performance when edited images are added to training.  (Size/cost: an image-to-image diffusion model; runs offline.)
- **Found:** image-space synthetic edits can introduce their own artefacts; validate edits with a radiologist subset.
- **Use:** the **shortcut stress test** for the encoder: perturb an off-target region and require the report to be unchanged. Cheaper and more targeted than a subgroup audit alone.

### 92. U1 Grounding genuinely helps, and noisy grounding still helps

- **Ref:** *Does Grounding Improve Radiology Report Generation? An Empirical Study on PadChest-GR*, PMLR v315, 2026.
- **Architecture:** ViT encoder + GPT-2 decoder + lightweight bridge; grounding introduced through **bounding boxes of anatomical regions and pathologies**; also defines a region-to-text task.
- **Results:** grounding substantially improves BLEU, ROUGE-L, CIDEr, BERTScore, **CheXbert F1 and RadGraph F1**; the full-image-plus-grounding-mask configuration is strongest across all six; partial or **noisy grounding yields consistent benefits**.  (Size/cost: box annotations at training time only; PadChest-GR is 4,555 studies (7,037 positive and 3,422 negative finding sentences, each positive sentence linked to reviewed boxes).)
- **Found:** PadChest-GR is Spanish/English and small; GPT-2 decoder, so the gains may not transfer to a 2–4B writer.
- **Use:** the cheapest quality lever I had omitted — grounding as an **auxiliary task** during SFT (memo §4), and the reason the notation should keep "absence" sentences, not just positive findings.

### 93. U2 CURE: curriculum over grounded tasks cuts hallucination with no extra data

- **Ref:** Messina et al., *CURE: Curriculum-guided Multi-task Training for Reliable Anatomy Grounded Report Generation*, **CVPR 2026**.
- **Architecture:** Error-aware curriculum learning over three tasks — phrase grounding, grounded report generation, anatomy-grounded report generation — dynamically resampling toward harder examples.
- **Results:** **+0.35 IoU** grounding accuracy, **+0.192 CXRFEScore**, **−18.6% hallucination**, with **no additional data**. Code and weights released.  (Size/cost: curriculum bookkeeping only.)
- **Found:** CXRFEScore is not a standard metric; the −18.6% is on their own hallucination definition.
- **Use:** the *training schedule* for the SFT phase: order grounded tasks by model performance rather than hand-tuning a mixture (memo §4). Also a second, independent hallucination-reduction mechanism to compare against a reward term.

### 94. U3 AnatomiX: anatomy first, then language

- **Ref:** *AnatomiX, an Anatomy-Aware Grounded Multimodal LLM for Chest X-Ray Interpretation*, arXiv 2601.03191, 2026.
- **Architecture:** Two-stage: identify anatomical structures and extract their features, then hand those to an LLM for phrase grounding, report generation, VQA and image understanding; multitask across VinDr-Instruct, MS-CXR, an anatomy-grounding set and MIMIC-CXR.
- **Results:** argues existing grounding fails to establish *true anatomical correspondence*; evaluated on grounded diagnosis, grounded captioning, anatomy grounding and full report generation.  (Size/cost: an MLLM plus an anatomy detection stage.)
- **Found:** no RL; parameter count and ReXrank numbers not established from the excerpt.
- **Use:** supports making anatomy an explicit intermediate rather than an attention side-effect (memo §2).

### 95. U4 H²-MRG: co-occurrence as a structured prior, not just a grouping

- **Ref:** *H²-MRG: Hierarchical Heterogeneous Graph-Based Medical Report Generation with Fine-Grained Disease-Specific Modeling*, EMNLP 2026 findings, aclanthology 2026.findings-emnlp.2374.
- **Architecture:** A heterogeneous graph over anatomical and disease nodes with an **H²-GAT** modelling spatial, diagnostic and co-occurrence relations; anatomy-level contrastive sampling to fix CLIP-style false negatives at patch-sentence level.
- **Results:** SOTA on both NLG and CE metrics on MIMIC-CXR and IU-Xray.  (Size/cost: requires an anatomy detector.)
- **Found:** depends on an external anatomy detector; the graph must be rebuilt per dataset.
- **Use:** the graph view of the clustered conformal bands — finding co-occurrence is a *model*, and its false-negative problem (a true pair never sampled as negative) is the same problem the contrastive loss has.

### 96. U5 MMRad-22K: which evidence format actually helps

- **Ref:** *MMRad-22K: A Structured Multimodal Evidence Dataset for Chest X-ray Report Generation*, EMNLP 2026 findings, aclangthology 2026.findings-emnlp.1618.
- **Architecture:** 22K studies with intermediate evidence; a **pilot oracle-trace analysis** giving the model the same region as (1) an image crop, (2) a textual observation, (3) text + bbox coordinates, (4) both text and crop.
- **Results:** the point is the *comparison* of formats — intermediate supervision helps, but which format is not interchangeable.  (Size/cost: a dataset plus four conditioning modes.)
- **Found:** pilot-scale oracle analysis; "oracle trace" is not available at inference.
- **Use:** settles a design question I left open (memo §4): feed text+bbox rather than designing a new module, and cite this instead of guessing.

### 97. U6 RadSCR: verify regions, not tokens

- **Ref:** Yan et al., *Learning Self-Critiquing Mechanisms for Region-Guided Chest X-ray Report Generation*, **ICLR 2026**.
- **Architecture:** Constructs visual proposals for hypothesised abnormalities, **self-critiques** them so that a finding is only reported if it can be grounded, then retrieves to generate.
- **Results:** outperforms SOTA RRG methods on clinical accuracy and on localisation reliability.  (Size/cost: relies on trained detectors/proposers (TDIL, HAAL, Swin+MLP).)
- **Found:** cascading detector errors; no conformal coverage claim.
- **Use:** the region-level alternative to the token-level reward firewall: a finding enters the report only after passing a region check. This is a *structural* guarantee where my conformal gate is statistical.

### 98. U7 TRACE: change detection only emerges when temporal and grounding are learned together

- **Ref:** *TRACE: Temporal Radiology with Anatomical Change Explanation for Grounded X-Ray Report Generation*, Springer LNCS, 2026; code `github.com/UTSA-VIRLab/TRACE`.
- **Architecture:** First model to jointly do temporal comparison, change classification (worsened/improved/stable) and spatial localisation for each finding, given prior + current.
- **Results:** **>90% grounding accuracy**; ablation finds an emergent effect — change detection arises **only** when temporal comparison and grounding are trained jointly; neither alone enables meaningful change detection.  (Size/cost: prior + current pairs; box supervision.)
- **Found:** conference chapter with a small cohort; "emergent" is from one ablation.
- **Use:** the strongest argument to pair the prior branch with grounding rather than adding either alone (memo §2), and a warning that a change head trained without boxes may be inert.

### 99. L1 CXRMate-2: the closest published competitor

- **Ref:** *CXRMate-2: Structured Multimodal Temporal Embeddings and Tractable Reinforcement Learning for Clinically Acceptable Chest X-ray Radiology Report Generation*, arXiv 2604.18967, 2026.
- **Architecture:** Structured multimodal temporal embeddings plus high-resolution visual feature compression so that GRPO becomes **tractable** on visual + textual + temporal context; reward is semantic alignment with the radiologist report.
- **Results:** on MIMIC-CXR, **+11.2% GREEN and +24.4% RadGraph-XL** vs MedGemma 1.5 (4B); significant gains on MIMIC-CXR, CheXpert Plus and ReXgradient; **blinded, randomised qualitative retrospective evaluation against radiologist reporting**.  (Size/cost: a small model (the CXRMate line is ~0.2B) with priors and a compressed visual stream.)
- **Found:** its reward is semantic alignment only — no calibrated error rate, no abstention; the radiologist evaluation is qualitative.
- **Use:** **the paper CRRGN must be positioned against.** It already combines small model + priors + GRPO, which is three quarters of my story. What remains genuinely mine: the conformal gate with a stated error budget, the reward firewall, and the ablation that isolates each. The memo's related-work section must say this plainly, and §10's ladder must benchmark against it.

### 100. L2 CPVB-RG: an 82M decoder competing with 7–8B

- **Ref:** *CPVB-RG: Cross-Prior Visual Bridging for Prior-Aware Chest X-Ray Report Generation*, arXiv 2610.28289, 2026.
- **Architecture:** Cross-Prior Visual Bridge with *Progression-Guided Focus Attention* (contrast progression-difference attention against shared-spatial attention) plus two cross-attention units connecting longitudinal evidence to clinical semantics.
- **Results:** -  (Size/cost: 82M decoder.)
- **Found:** 82M is the *decoder*, not the total; RadGraph-favouring architectures look better on RadGraph.
- **Use:** the size argument for a prior-aware small model — it matches 7B models on RadGraph at ~1% of the parameters. Supports the paper's "smaller" claim with an external datapoint.

### 101. L3 STRIVE: ordered progression states, and task interference

- **Ref:** *STRIVE: Multi-Agent Structured Temporal Reasoning with Integrated Verification for Longitudinal Radiology Report Generation*, arXiv 2608.24237, 2026.
- **Architecture:** Decomposes longitudinal reporting into specialised agents (diagnosis, attribute estimation, temporal comparison, language generation) with integrated verification; models progression as **ordered states** so a missed change and a direction reversal are not scored equally.
- **Results:** argues joint implicit modelling causes task interference and destroys evidence traceability; ordering-aware labels fix the "missed change = reversal" error.  (Size/cost: multi-agent; several model calls per study.)
- **Found:** multi-agent cost; no conformal or calibrated component.
- **Use:** two design changes — **ordered** change labels (worse/stable/better as an ordinal, not a binary) and explicit task decomposition to prevent interference in the shared encoder (memo §2, §7).

### 102. L4 STAR3: retrieval conditioned on indication and interval change

- **Ref:** *Spatio-Temporal and Clinical Conditioning for Fine-Grained Radiology Report Retrieval*, arXiv 2607.02024, 2026.
- **Architecture:** Object detector identifies anatomical regions; retrieves relevant report sentences conditioned on **current clinical indication and the change between prior and current**.
- **Results:** outperforms current retrieval-based methods on retrieval, NLP and clinical metrics on MIMIC-CXR.  (Size/cost: detector + retriever; no decoder training.)
- **Found:** MIMIC only.
- **Use:** the retrieval baseline that must be in the ladder — if retrieval alone matches generation, the RL is not paying for itself.

### 103. L5 RAG in radiology: 45 studies, no guarantees

- **Ref:** *Retrieval-Augmented Generation in Radiology: A Scoping Review of Architectures, Imaging Applications, and Directions for Equitable Deployment*, **J Imaging Informatics in Medicine**, 2026.
- **Architecture:** Systematic search (PubMed, Embase, Scopus, IEEE Xplore, arXiv) → 45 RAG studies in radiology; RAG most commonly applied to **report generation and QA**; dense retrieval predominates.
- **Results:** 45 studies; no study provides a coverage or error-rate guarantee — the review's own gap statement.  (Size/cost: —)
- **Found:** scoping review, no pooled effects.
- **Use:** the citation for "RAG is the standard hallucination mitigation" and for the gap the conformal gate fills.

### 104. L6 Agentic QA: a real deployment number

- **Ref:** *Multi-agent AI system for radiology report structuring and quality assurance with independent radiologist evaluation*, **Frontiers in Radiology**, 2026; plus *A Multimodal Multi-agent Framework for Radiology Report Generation*, Springer, 2026.
- **Architecture:** Locally deployed multi-agent system structuring reports into anatomical sections and flagging Findings↔Impression mismatches, gender–anatomy conflicts and undocumented critical findings; 638 CT reports from 15 radiologists.
- **Results:** 22,270 sentences structured; **90 reports (14.1%) flagged**, mostly section mismatches (12.5%); on a 45-report enriched subset both radiologists agreed **31 (69%) correctly restructured**, 3 (7%) incorrect, 11 (24%) disagreed.  (Size/cost: regex + local LLMs; runs on-premises.)
- **Found:** CT, and agreement of 69% is a warning about how noisy "report quality" labels are.
- **Use:** the deployment-side evidence that **section-consistency checking catches ~12% of reports** — an argument for the audit trail the paper proposes (memo §11), and an inter-rater-agreement number to expect.

### 105. J1 RS-GRPO: risk-seeking exploration, and the risk-averse mirror

- **Ref:** *Risk-Sensitive RL for Alleviating Exploration Collapse*, **ICLR 2026**.
- **Architecture:** Replaces the mean-reward advantage with an objective interpolating between **mean and maximum** reward — a drop-in change to the advantage computation.
- **Results:** improves **pass@k** on six maths benchmarks across five–six LLMs while maintaining or improving pass@1. The paper's motivating figure: from a sharply peaked policy concentrated on suboptimal rewards, standard RL **collapses further** and fails to reach the optimum; risk-sensitive RL converges.  (Size/cost: a few lines of code; no extra model.)
- **Found:** maths only; pass@k has no direct report analogue — use distinct-finding coverage at k samples as the surrogate.
- **Use:** **directly targets the collapse-to-normal-report failure mode** that GRPO's own mean produces on a reward where 68% of reports are normal. And the interpolator run toward the **minimum (or a CVaR tail)** is a risk-*averse* variant: optimise the worst reward term instead of the average, which is what clinical safety wants. Two-sided risk control on reward aggregation, cheap to implement, not done in RRG.

### 106. J2 DEPO: 20% of the data matches the full set

- **Ref:** Tang et al., *Towards High Data Efficiency in Reinforcement Learning with Verifiable Reward*, **ICLR 2026**.
- **Architecture:** Data-Efficient Policy Optimization — coordinated **offline and online data selection** for RLVR.
- **Results:** using only **20% of the data**, DEPO matches full-dataset training; beats Random and LearnAlign at every sampling ratio.  (Size/cost: selection overhead only.)
- **Found:** the selection signal is built for a binary verifiable reward; it must be rebuilt for a 7-term composite (use per-term variance, not correctness).
- **Use:** the budget saver for a 24 GB single-GPU plan: spend compute on a selected subset per round rather than a full epoch (memo §5, §12 M3–M4).

### 107. J3 MRACL: curriculum for multi-objective RL

- **Ref:** *MRACL: Multi-Reward Space Guided Adaptive Curriculum Reinforcement Learning for LLMs*, **AAAI 2026**.
- **Architecture:** Builds a multi-dimensional reward space by offline inference to profile each sample, then prioritises samples by capability distance, optimisation direction and historical evolution; algorithm-agnostic; the reward space is re-estimated each iteration.
- **Results:** **1.62× faster convergence** than the best curriculum method and **2.55× faster** than non-curriculum; better win rate and rule-based score.  (Size/cost: an offline profiling pass plus per-iteration scoring.)
- **Found:** alignment tasks; profiling cost grows with sample count.
- **Use:** exactly the multi-objective setting of the 7-term reward — sample by *which reward dimension* the model is failing, not by overall score (memo §5).

### 108. J4 PAC: allocating rollouts between report RL and prescription RL

- **Ref:** *PAC: Progress-Augmented Advantage Curriculum for Multi-Task Reinforcement Learning of LLMs*, EMNLP 2026 main, aclanthology 2026.emnlp-main.1127.
- **Architecture:** Task-level curriculum combining *advantage-derived learnability* with *recent reward gains*, allocated by a Bayesian Thompson-sampling controller during GRPO.
- **Results:** matching validation scores with **fewer rollout steps**, and higher final averages than random and advantage-only curricula, in both multi-level and multi-domain settings. Key insight: update magnitude alone misallocates budget to tasks with large but **ineffective** updates.  (Size/cost: per-task reward tracking.)
- **Found:** needs several tasks to be worth it; two tasks may be too few.
- **Use:** the controller for splitting a fixed rollout budget across report generation, prescription and consistency sub-tasks (memo §5, §7).

### 109. J5 HiPER: hierarchical plan-execute for the agent

- **Ref:** *HiPER: Hierarchical Plan–Execute RL for Multi-Turn LLM Agents*, PMLR v306, 2026.
- **Architecture:** Jointly models high-level subgoal planning and low-level execution with **Hierarchical Advantage Estimation** (two-timescale policy gradient) and explicit subgoal-switch decisions.
- **Results:** reduces variance relative to flat advantage estimation and improves long-horizon, sparse-reward learning on agent benchmarks.  (Size/cost: one backbone, two advantage scales.)
- **Found:** agent benchmarks, not radiology; subgoal labelling is manual.
- **Use:** the prescription agent's structure — subgoals are *identify finding → retrieve clause → choose option → state interval or abstain*, and the sparse reward is the rule checker at the end (memo §7).

### 110. J6 STEP-HRL: offline, step-level RL for expensive rollouts

- **Ref:** *Hierarchical Reinforcement Learning with Augmented Step-Level Transitions for LLM Agents*, ACL 2026 long, aclanthology 2026.acl-long.318.
- **Architecture:** Behaviour cloning on demonstrations, then **step-level offline RL**, with a local progress module so the policy conditions on single-step transitions rather than full history; high/low-level policies share a backbone with separate value networks.
- **Results:** improves performance and generalisation on ScienceWorld and ALFWorld.  (Size/cost: parameter-efficient two-stage pipeline.)
- **Found:** needs demonstrations; offline RL is prone to distribution shift on unseen findings.
- **Use:** offline RL for the prescription module, where each rollout may need a clinician to score it — learn from logged decisions instead (memo §7).

### 111. J7 TOOL-CURE: screen out dirty samples instead of trusting them

- **Ref:** *TOOL-CURE: Tool Selection via Curriculum-Enhanced RL with Sample Screening for LLMs*, **WSDM 2026**.
- **Architecture:** Proficiency-Scaled Curriculum (easy→hard) plus **Online Policy Guarding via Sample Screening**, which continuously assesses rollout quality and masks dirty samples before they produce gradients.
- **Results:** addresses GRPO's instability from conflicting reward signals and learning from weak signals.  (Size/cost: a screening pass per batch.)
- **Found:** tool selection; the "dirty" definition is task-specific.
- **Use:** the mechanism for the **reward-noise** problem: when CheXbert and the report disagree, or the labeler is unreliable on a finding, mask the sample rather than let it push the policy (memo §5 firewall).

### 112. J8 Two maps of the field

- **Ref:** *A Survey of Reinforcement Learning for LLMs under Data Scarcity*, ACL 2026 long, aclangthology 2026.acl-long.1045; *Modularized Reinforcement Learning on LLMs: From MDP Creation to Exploration and Learning*, arXiv 2606.21943, 2026.
- **Architecture:** -
- **Results:** curriculum table (E2H, Re-Schedule, DARS, R³, MARGE, FR3E, DELTA-Code, SRL) with the mechanism of each.  (Size/cost: —)
- **Found:** surveys; the RL-for-RRG slot is nearly empty in both, which is itself the gap this paper fills.
- **Use:** cite instead of re-deriving; pick one curriculum mechanism (J3 or J4) and one starting-state trick, not five.

### 113. J9 RadHiera: severity-aware, section-hierarchical reward

- **Ref:** *RadHiera: Semantic Hierarchical Reinforcement Learning for Medical Report Generation*, arXiv 2511.10065.
- **Architecture:** Base reward = linguistic quality + medical factuality; then a **severity-aware Impression reward** weighting errors on critical conditions (e.g. pneumothorax) above lexical deviations; then **cross-section consistency** via expert-model label sets with **subset constraints** and hallucination penalties.
- **Results:** improves diagnostic accuracy and inter-section consistency on three public CXR benchmarks; transfers to ultrasound.  (Size/cost: a frozen classifier for labels; no extra parameters in the writer.)
- **Found:** severity weights are hand-set and unaudited; "critical" differs by guideline.
- **Use:** two upgrades to my reward table — **severity weights** per finding (I weight all findings equally) and **Findings ⊂ Impression as a set constraint** rather than a soft consistency term (memo §5).

### 114. J10 Self-consistent RL: narrative↔conclusion agreement as a reward

- **Ref:** *Aligning Findings with Diagnosis: A Self-Consistent Reinforcement Learning Framework for Trustworthy Radiology Reporting*, arXiv 2601.03321, 2026.
- **Architecture:** Five-term composite reward; the core term is a "Self-Check" **Clinical F1 Score** between the CheXbert labels of the generated narrative and of the generated conclusion, enforcing internal consistency.
- **Results:** motivated by SFT failing to bind text to visual evidence and by existing RL being either too costly or too weakly exploring; reports improved clinical accuracy and format compliance.  (Size/cost: one extra labeler pass per rollout.)
- **Found:** the weighting across the five terms is ad hoc; no conformal calibration of the consistency claim.
- **Use:** independent evidence that findings↔impression consistency is *trainable*, and a direct baseline for my consistency term. Note it is a **label-level** check (CheXbert), so it inherits the labeler's blind spots.

### 115. J11 Precision-recall control at inference

- **Ref:** *Precision Recall Controllable Radiology Report Generation via Hybrid Natural Language and Clinical Reward Learning*, arXiv 2606.21447, 2026.
- **Architecture:** A continuous control parameter that adjusts the precision/recall balance **at inference time**, without retraining or changing the decoding strategy; the clinical reward supervises presence and absence of findings.
- **Results:** one trained model serves multiple operating points; reports improved clinical efficacy over language-only optimisation.  (Size/cost: one scalar input.)
- **Found:** P/R control is not a guarantee; the realised error still needs calibration.
- **Use:** **replaces the MPO preference-vector idea** from round 2. A deployment needs a knob, not a retrain — and it composes with the conformal threshold (the knob sets the target, the gate certifies it) (memo §5, §6).

### 116. Q1 MedPruner: under 5% of visual tokens, no loss

- **Ref:** *MedPruner: Training-Free Hierarchical Token Pruning for Efficient 3D Medical Image Understanding in VLMs*, arXiv 2603.11625, 2026.
- **Architecture:** Two stages — inter-slice anchor-based filtering, then dynamic information-nucleus selection by cumulative attention.
- **Results:** **MedGemma-1.5 keeps or exceeds its original performance with <5% of visual tokens**, across three 3D benchmarks and three medical VLMs.  (Size/cost: training-free, model-agnostic.)
- **Found:** 3D volumes have far more redundancy than one CXR; expect smaller savings in 2D.
- **Use:** cut the visual-token bill *before* adding parameters (memo §2). The paper's cost argument should lead with this, not with MoE.

### 117. Q2 MedSTP: 38% faster prefill at 10% retention

- **Ref:** *MedSTP: Preserving Subspace and Transition Evidence for Medical VQA Token Pruning*, arXiv 2610.22751, 2026.
- **Architecture:** Estimates each token's spectral support in principal-component space, keeps the compact subspace, and adds a bounded token-grid transition prior to protect boundary/texture tokens.
- **Results:** at **10% retention**, prefill latency **34.58 → 21.43 ms (38.0%, 1.61×)**; peak incremental GPU memory **84.06 → 42.43 MiB (−49.5%)**; end-to-end **80.09 → 74.70 ms**.  (Size/cost: training-free.)
- **Found:** VQA; the end-to-end gain is only 6.7%.
- **Use:** the concrete numbers for the efficiency claim, and the warning that prefill savings do not translate 1:1 to end-to-end latency.

### 118. Q3 RLSelector: RL that optimises cost, not text

- **Ref:** *RLSelector: Downstream-aligned discrete visual token selection for efficient large VLMs*, **Knowledge-Based Systems**, 2026.
- **Architecture:** A one-step fixed-budget discrete selection policy (lightweight scorer + hard Gumbel-Top-k) optimised by a policy-gradient surrogate with the model's own **autoregressive loss as feedback**; deterministic top-k at inference.
- **Results:** at the most aggressive compression, **+4.5 and +5.4 percentage points** average normalised performance over the strongest baselines (LLaVA-1.5-7B, Qwen2.5-VL-7B), and **−48.3% time-to-first-token**.  (Size/cost: a small scorer; backbone frozen.)
- **Found:** general domain; the selector must be retrained if the backbone changes.
- **Use:** a **second, orthogonal use of the RL machinery** — the same policy-gradient tool that fixes the report can pay for itself by cutting tokens. A genuinely novel framing for the paper's efficiency section.

### 119. Q4 Adaptive token-reduction vs early-exit

- **Ref:** *Adaptive Inference for Medical Vision Transformers: Token Reduction or Early Exit?*, PMLR v315, 2026.
- **Architecture:** Profiles spatial redundancy (Jensen–Shannon divergence) and intermediate confidence, then a lightweight predictor chooses reduction or exit per input.
- **Results:** **71.4% average FLOPs reduction at 0.1pp accuracy loss**, beating either strategy alone (EE-only 55.9%, TR-only 57.7%); on PathMNIST +1.3pp accuracy at 77.2% less compute.  (Size/cost: one small predictor.)
- **Found:** classification, not generation.
- **Use:** a per-study inference router — most normal studies need less compute, which is exactly the distribution of the task.

### 120. Q5 VisionTrim / MedARC: text-guided merging

- **Ref:** *VisionTrim: Unified Vision Token Compression*, **ICLR 2026**; *MedARC: Training-Free Adaptive Redundancy Compression of Visual Tokens for 3D Medical VLMs*, arXiv 2607.26554, 2026.
- **Architecture:** VisionTrim pairs dominant-token selection with **text-guided** complement merging; MedARC fuses encoder self-attention, token–text similarity and deviation from the volume feature centre, then *merges* rather than discards.
- **Results:** both preserve or improve diagnostic performance while cutting token overhead; MedARC's multi-cue cost is outweighed by the token savings.  (Size/cost: training-free.)
- **Found:** marginal savings on 2D CXR.
- **Use:** the text-guided idea matters here — the *query* (or the finding being generated) should decide which regions survive, which is a natural companion to region-grounded generation (U1).

### 121. N1 HalluCXR: normal radiographs attract the worst hallucinations

- **Ref:** *HalluCXR: Benchmarking and Mitigating Hallucinations in Medical Vision-Language Models for Chest Radiograph Interpretation*, arXiv 2605.20469, 2026.
- **Architecture:** 856 stratified MIMIC-CXR radiographs × 3 query types × 6 architecturally diverse VLMs = **15,408 evaluations**; an **eight-category hallucination taxonomy with clinical severity ratings**; two-layer detection validated against 250 human annotations.
- **Results:** auto-detection **F1 0.959**, LLM judge **F1 0.907**. **61.9–82.3% of outputs contain hallucinations**, with clinically dangerous errors in **up to 80.2%**. Three patterns: (1) **normal radiographs paradoxically attract the most severe hallucinations**; (2) common findings are systematically **over-fabricated** while rare findings are **under-detected**; (3) **response length alone predicts hallucination risk, AUC up to 0.908**.  (Size/cost: a benchmark plus a detector.)
- **Found:** benchmark, 6 models, MIMIC only; "hallucination" is defined by the taxonomy, not by outcome.
- **Use:** **this is the paper that changes the evaluation plan**, in three ways. (a) Report **per-severity** hallucination, not only GREEN — GREEN is aggregate and precision-degenerate (N3). (b) **Length is a confound**: my length cap is now a *reported covariate*, and every headline metric must be reported at matched length, because a model can buy GREEN with verbosity. (c) The **normal cohort is the highest-risk stratum**, so the conformal study gate must be audited on normals specifically — the opposite of the usual "we only checked abnormals" audit.

### 122. N2 RadEval: the metric harness

- **Ref:** Xu et al., *RadEval: A framework for radiology text evaluation*, EMNLP 2025 system demonstrations, aclanthology 2025.emnlp-demos.40; `github.com/jbdel/RadEval`.
- **Architecture:** One open framework over BLEU/ROUGE, BERTScore, **F1CheXbert, F1RadGraph, RaTEScore, SRR-BERT, TemporalEntityF1** and the LLM judge **GREEN**; released RadEvalModernBERT weights.
- **Results:** consolidates the metric zoo behind one interface and one install.  (Size/cost: local; needs the labelers.)
- **Found:** a wrapper, not a new metric; version drift in the labelers changes numbers.
- **Use:** the M0 harness, so every table is regenerable from a script (memo §9).

### 123. N3 GREEN is precision-degenerate; CRIMSON is balanced

- **Ref:** *Beyond Scalar Scores: Exploring LLM-based Metrics for Clinical Significance Evaluation in Radiology Reports*, EMNLP 2026 findings, aclanthology 2026.findings-emnlp.1788; ReEvalMed benchmark.
- **Architecture:** Decomposes nine metrics into **detection (D)** and **reasoning (R)** accuracy and their maximin gap.
- **Results:** NLP metrics are symmetric (BLEU 19.0/19.0, gap 0.0); **CheXbert 47.0/49.0** (gap 2.0); **GREEN 53.5/41.5 (gap 12.0)**; **RadFact 80.0/56.0 (gap 24.0)**; FineRadScore 86.5/68.5 (gap 18.0); **CRIMSON 75.0/80.5 (gap 5.5)**.  (Size/cost: LLM-judge metrics cost money per evaluation and pin a model version.)
- **Found:** LLM judges are version-sensitive; the gap is measured on ReEvalMed, not on my test split.
- **Use:** report **CRIMSON** alongside GREEN, and quote the D/R gap — a model that scores 0.36 GREEN may be at 0.45 D / 0.33 R (see K1), which reads very differently in a safety discussion.

### 124. N4 What a deployed system actually achieves

- **Ref:** *Comparative evaluation of generative AI models for chest radiograph report generation in the emergency department*, **European Radiology**, 2026 (s00330-026-12648-8).
- **Architecture:** 478 ED patients, 1,434 replies, comparing several medical VLMs against radiologist-written reports on diagnostic quality (RADPEER), clinical acceptability, hallucination and language clarity.
- **Results:** AIRead **RADPEER 3b 5.3% (76/1434) vs radiologists 13.9% (200/1434)**, p<0.001; acceptability **84.5% vs 74.3%**; hallucination **0.3% vs 0.1%** (p=0.21). Other VLMs: disagreement 16.8–43.0%, acceptability 41.1–71.4%, hallucinations 5.4–17.4%. Language clarity higher than radiologists for three systems (82.9–88.4% vs 78.1%).  (Size/cost: single-centre, vendor system.)
- **Found:** one vendor, one centre, enriched case mix; 0.3% hallucination sits in tension with N1's 61.9–82.3%, so the two use different definitions and must not be quoted together without saying so.
- **Use:** the intro's real-world anchor, and a genuinely counter-intuitive result (a system with *fewer* major discrepancies than radiologists). Also the source of the "finding-level sensitivity varies substantially" claim that motivates per-finding conformal control.

### 125. N5 The evidence base is weak, and false negatives are slightly worse

- **Ref:** *Effectiveness, Safety, and Workflow Burden of LLM-Based Medical Report Generation: Systematic Review*, **JMIR**, 2026 (e97007).
- **Architecture:** 101 studies; outcomes = clinically significant error, omission, commission, reporting time, edit burden, expert acceptance, blinded preference; GRADE-informed certainty.
- **Results:** **no study at low risk of bias** (15 moderate, 72 high, 14 serious); CXR is the largest group (36 studies). Acceptance **70.5% (6047/8580) vs 73.3% (6288/8580)**; **false-negative findings 18.5% (1584/8580) vs 17.8% (1527/8580)**; AI equal or preferred in 233/300 (77.7%) and 170/303 (56.1%); brain MRI reading time 61→53 s; impression drafting *increased* editing time. Meta-analysis impossible.  (Size/cost: —)
- **Found:** heterogeneous outcomes; no pooled estimate exists.
- **Use:** the honest sentence the paper opens with — the field's reports are near parity with slightly **worse** false negatives, on evidence that is almost entirely at high risk of bias. That is the gap a calibrated, abstaining system is meant to close, and it is a stronger motivation than "reduce workload".

### 126. N6 CT-FineBench: benchmark choice reorders systems

- **Ref:** *CT-FineBench: A Diagnostic Fidelity Benchmark for Fine-Grained Evaluation of CT Report Generation*, ACL 2026 long, aclanthology 2026.acl-long.2038.
- **Architecture:** Fine-grained diagnostic-fidelity benchmark for CT reports, evaluated alongside BLEU-2, ROUGE-L, BERTScore, RadGraph, RaTEScore and GREEN.
- **Results:** enormous spread — e.g. on CT-RATE, RadFM 4.4 vs CT-RATE-pos 74.5 on CT-FineBench, while their BERTScore differs by only 9 points (80.6 vs 89.5).  (Size/cost: a labelled benchmark.)
- **Found:** CT; not directly comparable to CXR tables.
- **Use:** the citation for "aggregate metrics hide diagnostic failure" — the same argument that justifies per-finding conformal guarantees.

### 127. N7 RadCoT: structured prompting for error detection

- **Ref:** *RadCoT: a Radiological Chain-of-Thought framework for enhanced error detection in radiology reports*, **European Radiology Experimental**, 2026.
- **Architecture:** Six-step CoT for detecting report errors; 1,170 clinician-validated errors from 900 reports plus 300 controls, balanced across radiography, ultrasound, CT and MRI; seven LLMs.
- **Results:** structured prompting improves detection of interpretation and **section-consistency** errors across all seven models; open-source models approach commercial performance.  (Size/cost: local open models suffice — relevant if the audit must run on-premises.)
- **Found:** detection, not generation; no calibration.
- **Use:** the prompting baseline for the QA/audit agent, and evidence that section-consistency errors are a real error family (matching L6's 12.5%).

### 128. Y1 DiTPO: RL efficiency *and* token weighting, in this task

- **Ref:** Lu, Yuan, Cao, Chang, Wei, Wang, Xia, Zhang, Zhang, *Rethinking the Efficiency and Effectiveness of Reinforcement Learning for Radiology Report Generation*, arXiv **2603.04022**, 4 Mar 2026.
- **Architecture:** Revisits RL for RRG on two axes. (1) **Data**: data quality matters more than quantity, so it adds a **diagnostic-diversity sampling** strategy that reaches comparable performance with fewer samples. (2) **Optimisation**: most report tokens are template-like, and rare diagnostically critical tokens get drowned out, so **DiTPO** optimises a diagnostic F1 reward with rule- or gradient-based **per-token importance weights** instead of treating all tokens equally.
- **Results:** -  (Size/cost: one GPU class; sampling strategy is data-side, so it costs nothing at inference.)
- **Found:** abstract-only; "F1" here is a diagnostic-entity F1, not RadGraph F1, so it cannot be dropped into a ReXrank table without saying which F1 it is.
- **Use:** **the closest thing to a direct competitor on the efficiency axis**, which round 4 had assigned to DEPO/PAC (general-domain). Two consequences. (a) The **Q-rung and the data-budget claim must cite Y1**, not only J2–J4, because its 20%-of-data result is in this exact task. (b) Its **per-token weighting** is an alternative to CRRGN's sequence-level composite; it is a one-line change in the loss (weight the log-prob by token importance) and deserves an arm in R6, because CRRGN's findings/impression structure gives a better token-importance signal than F1 alone.

### 129. Y2 ESC-RL: evidence-aware rewards and self-correcting preferences

- **Ref:** Zhou, Liang, Yang, Chen, Wu, Yao, Wang, *Enhancing Reinforcement Learning for Radiology Report Generation with Evidence-aware Rewards and Self-correcting Preference Learning*, arXiv **2604.13598**, 15 Apr 2026.
- **Architecture:** Two components. **GEAR** (Group-wise Evidence-aware Alignment Reward) gives group-wise feedback that reinforces grounding for true positives, **recovers missed findings** for false negatives, and **suppresses unsupported content** for false positives. **SPL** (Self-correcting Preference Learning) builds a disease-aware preference set from multiple noisy observations and has an LLM synthesise refined reports, with no human annotation.
- **Results:** -  (Size/cost: unchanged inference cost — both components are training-time.)
- **Found:** abstract-only; SPL's LLM-synthesised preferences have no published contamination or reward-hacking audit.
- **Use:** **it competes with the reward, which is where CRRGN's second-strongest claim sits.** GEAR's three-way split (TP grounding / FN recovery / FP suppression) is a cleaner decomposition than CRRGN's single asymmetric finding-label term, and CRRGN should adopt it as a **reward variant** (§8.2) rather than pretend the asymmetry term is novel. What CRRGN keeps: the **firewall** (headline metrics never in the reward) and the **no-LLM-judge-in-reward** rule. SPL is the "no expert traces" alternative to CRRGN's rule-verifiable prescription reward, and it is also the hacking vector CRRGN refuses — cite both ways.

### 130. Y3 MARL-Rad: the multi-agent arm

- **Ref:** Baba, Kishikawa, Kodera, *Multi-Modal Multi-Agent Reinforcement Learning for Radiology Report Generation*, arXiv **2603.16876**, v1 17 Feb 2026, v2 8 May 2026.
- **Architecture:** Decomposes chest X-ray interpretation into **region-specific agents plus a global integrating agent** and trains the whole agentic system **on-policy** with clinically verifiable rewards — the argument being that hand-designed agentic workflows ("post-hoc agentization") are never optimised for their roles.
- **Results:** -  (Size/cost: several agents; cost grows with agent count, not reported per-agent.)
- **Found:** abstract-only; agent count and per-agent reward are not visible from the abstract, so the cost comparison must wait for the PDF.
- **Use:** CRRGN is a single writer plus two modules; this is the multi-agent alternative it must cite and can cheaply approximate. Three integrations: (a) **laterality consistency as a reported metric** — a cheap, specific check CRRGN currently lacks and that a laterality swap would fail; (b) **region-specific decomposition** as an optional ablation against the 14 finding queries (the pooling module already produces region-grounded tokens, so the writer could be conditioned per region without new data); (c) it is the precedent for training the **prescription agent's** tool calls on-policy rather than SFT-only.

### 131. Y4 MRG-R1: the named RL-RRG system to benchmark against

- **Ref:** Wang, Ye, Naseem, Kim, *MRG-R1: Reinforcement Learning for Clinically Aligned Medical Report Generation*, arXiv **2512.16145**, v1 18 Dec 2025, v2 27 Mar 2026.
- **Architecture:** Argues that token-level likelihood training rewards surface-form agreement and leaves clinical correctness unspecified, then introduces **semantic-driven RL (SRL)** with a **clinical, report-level reward** that reinforces semantic agreement on clinically relevant findings. This is the same objective mismatch that RL-ACRGNet and CRRGN target.
- **Results:** -  (Size/cost: not in the abstract.)
- **Found:** abstract-only; "clinically aligned" is defined by its own reward, and two systems with different clinical rewards cannot be compared on the same table without a held-out metric for both.
- **Use:** a **mandatory baseline row** and the cleanest statement of CRRGN's own motivation. It is also the paper that makes CRRGN's R3 rung ("firewalled clinical composite instead of r₁+r₂") look like a known idea rather than a new one — so R3's contribution must be narrowed to **the firewall and the multi-term normalisation (GDPO)**, which Y4 does not have.

### 132. Y5 BoxMed-RL: verifiable *spatial* rewards, not just textual

- **Ref:** Jing, Lee, Zhang, Zhou, Yuan, Gao, Zhu, Papanastasiou, Fang, Yang, *Reason Like a Radiologist: Chain-of-Thought and Reinforcement Learning for Verifiable Report Generation*, arXiv **2504.18453**, v1 25 Apr 2025, v2 2 Mar 2026.
- **Architecture:** Two phases on a large VLM. (1) **Pretraining:** medical concept learning with **CoT supervision** to internalise the radiologist's workflow, then **spatially verifiable RL** that aligns findings with **bounding boxes**. (2) **Downstream adapter:** weights frozen, a small adapter trained for fluency and clinical credibility.
- **Results:** -  (Size/cost: a large VLM plus an adapter; the box annotations are the hidden cost.)
- **Found:** abstract-only; the box annotation source and its inter-annotator agreement are the thing to check before adopting the reward.
- **Use:** the **strongest prior art for R1b** (the grounding auxiliary task) and a warning: CRRGN planned grounding as an *auxiliary supervised head*; Y5 makes grounding part of the **reward**, which is stronger and is the mechanism that produces the "verifiable" claim. Two integration choices: keep grounding as SFT (cheap, no boxes in the reward) or adopt box-verifiable reward on the subset of studies that have boxes. **Decision: SFT first, reward second, one arm only** — PadChest-GR's noisy boxes (U1) make a box reward usable without clean labels.

### 133. Y6 Why GRPO does not fix vision

- **Ref:** Zuo, Tong, Lu, Lu, *Beyond Language Optimization: Enhancing Visual Representations for Radiology Report Generation*, arXiv **2611.29783**, 22 Nov 2026.
- **Architecture:** Shows that **GRPO improves clinical accuracy of text but yields limited improvement in the visual representation for abnormality recognition**, i.e. the reward fixes the wording more than the seeing. Proposes a **selective regional visual distillation**: train a region-aware teacher with targeted supervision on hard anatomical regions; verify each teacher feature by **regional feature replacement** and keep only the ones that help the student; transfer them through a **Spatially Gated Residual Adapter (SGRA)** that minimises interference.
- **Results:** -  (Size/cost: a teacher plus an adapter; the verification loop costs ablation passes, not GPU-days.)
- **Found:** abstract-only; "limited improvement in visual representations" is measured how, on which split, is the number the paper turns on.
- **Use:** **the most dangerous paper in this round for the thesis.** CRRGN's central claim is that a clinical reward plus a calibrated gate beats a bigger model; Y6 says the reward mostly buys language. So CRRGN must add a **representation control**: measure region-level abnormality recognition (or RAD-DINO head AUC on `D_test`) **before and after RL**, and report it. If RL does not move it, say so and attribute the gains to language — that is a publishable, honest result, and it defuses the obvious reviewer objection. SRGA's *selective* distillation is also the cheapest route to fixing it without retraining the writer.

### 134. Y7 ConRad: calibrated confidence expression — the near-neighbour of §6

- **Ref:** Bani-Harouni, Pellegrini, Lüers, Kim, Baalmann, Wiestler, Braren, Navab, Keicher, *Calibrated Confidence Expression for Radiology Report Generation*, arXiv **2603.29492**, v1 31 Mar 2026, v2 22 Sep 2026.
- **Architecture:** Fine-tunes medical LVLMs with **GRPO** so they emit **calibrated verbalized confidence** alongside the report, at two granularities: one score per report, and **one per sentence/claim**. The reward is the **logarithmic scoring rule**, which penalises miscalibration and "guarantees optimal calibration under reward maximisation". Includes a clinical evaluation of whether the scores agree with clinicians' review priority.
- **Results:** -  (Size/cost: no inference overhead beyond a few extra tokens.)
- **Found:** abstract-only; "guarantees optimal calibration" holds under reward maximisation, which is exactly the assumption a finite-sample RL run does not satisfy.
- **Use:** **the paper that forces the §6 claim to be stated precisely.** CRRGN says "calibrated, not merely expressed". Y7 *is* the learned, in-loop calibration — so CRRGN cannot claim to be the first to train calibration. What Y7 does not provide: **distribution-free coverage, per-finding, or a worst-finding guarantee**. The claim narrows to, and becomes defensible as: *"verbalized confidence is calibrated on average; a conformal band is valid per finding and per study, and Y7's scores are the natural confidence channel to report inside those bands."* Integrate the **sentence-level confidence as an output**, evaluated for (a) calibration (ECE), and (b) consistency with the conformal band — a sentence inside a rule-out band must not carry high confidence in the opposite finding.

### 135. Y8 DualRead: separate capability from confidence, and a metric to prove it

- **Ref:** Xie, Hao, Liu, Gu, Zhang, *Separating Capability from Confidence: Grounded Dual-State Calibration for GRPO-Trained Medical Vision-Language Models*, arXiv **2609.06419**, 6 Sep 2026.
- **Architecture:** Shows that jointly optimising answer and verbalized confidence with GRPO can **interfere with answer learning and drive confidence to near-binary values**, and that verbalized confidence says nothing about *visual* support. **DualRead** freezes the GRPO actor and reads confidence from internal states at two moments — pre-answer solvability and post-answer assessment of the answer and its visual support. Introduces **CCG-AUC** (Counterfactual Confidence Grounding AUC): does confidence fall when a real-image substitution flips a correct answer to incorrect?
- **Results:** -  (Size/cost: a frozen actor plus a small read-out; the reward stays untouched.)
- **Found:** abstract-only; VQA, not free-text reports, so the counterfactual substitution has a clean correct/incorrect flip that a report does not.
- **Use:** two clean adoptions. (a) **Freeze the writer before fitting the confidence/band layer** — which CRRGN already does for the conformal gate, and Y8 is the citation that it is the right order, not just a validity convenience. (b) **Adopt CCG-AUC as a reported metric**: it is the only published metric that tests whether a confidence signal responds to *image evidence*, which is precisely the criticism in Y6 and Y9. It needs image swaps, which the cached-feature design makes cheap — swap the visual tokens, keep the text.

### 136. Y9 The audit that review-proofs the section

- **Ref:** Jingxin, *From Reward Signal to Visual Utility: A Controlled Audit of Medical VLM Post-Training*, arXiv **2609.31450**, 25 Sep 2026.
- **Architecture:** A controlled study on **Qwen2.5-VL-3B / PMC-VQA**: SFT with LoRA **restricted to the language model**, SFT with broader multimodal adaptation, answer-only GRPO, and a counterfactual evidence objective — all evaluated on 2,000 clean-test questions plus paired and sample-level analyses.
- **Results:** -  (Size/cost: one 3B model, one VQA benchmark — i.e. reproducible in a week.)
- **Found:** single model, single VQA benchmark, VQA not free-text generation; the numbers are a caution, not a law.
- **Use:** **the design constraint this round adds.** Three consequences. (a) Add **image-sensitivity and visual-benefit** measures to the evaluation (§10): swap images, count how often the report changes in the right way. Without it, a reviewer can say CRRGN's RL improved wording, and Y9 has already published that happening. (b) **Score along the generation path, not the canonical path** — never compute a reward or a metric from teacher-forced canonical options when the model is sampled; a mismatch between the two is a silent bug. (c) Its null result on GRPO's clean-test change is a reason to pre-register the **random-reward control** already planned in M3 and to report confidence intervals on every RL gain, not point estimates.

### 137. Y10 RadVLM + GRPO for reports *and* grounding

- **Ref:** Gundersen, Deperrois, Ruiperez-Campillo, Sutter, Vogt, Moor, Nooralahzadeh, Krauthammer, *Enhancing Radiology Report Generation and Visual Grounding using Reinforcement Learning*, arXiv **2512.10691**, 11 Dec 2025.
- **Architecture:** Large-scale CXR SFT to build an updated **RadVLM on Qwen3-VL**, a **cold-start SFT** stage to install basic thinking, then **GRPO with clinically grounded task-specific rewards for report generation *and* visual grounding**, with matched experiments on domain-specific vs general-domain backbones, with and without thinking.
- **Results:** -  (Size/cost: Qwen3-VL class; matched arms, so the ablation cost is doubled.)
- **Found:** abstract-only; "unified evaluation pipeline" is its own, so its SOTA cannot be placed in a ReXrank row.
- **Use:** (a) the **citation for thinking-off** — CRRGN §3 turns thinking mode off, and this is the experiment that says that is not a loss; (b) **RL on reports and grounding jointly**, which is the cheap version of R1b+Y5 and can be done without box supervision if grounding is measured, not rewarded; (c) the SFT-then-RL ordering matches CRRGN's S3→S5, on a modern backbone, at a comparable size — so it is also a **feasibility precedent** for the 2–4B regime.

### 138. Z1 R2Gen: the memory-driven transformer everything descends from

- **Ref:** Chen, Song, Chang, Wan, *Generating Radiology Reports via Memory-driven Transformer*, EMNLP 2020 · arXiv **2010.16056** · code `github.com/zhjohnchan/R2Gen`.
- **Architecture:** A CNN encoder plus a transformer decoder with a **relational memory** that carries cross-sample knowledge; the first strong end-to-end CXR reporter, and the paper that made IU-Xray/MIMIC "findings-only" evaluation standard.
- **Results:** -  (Size/cost: ResNet-101 + 3+3 layers; hours on one GPU.)
- **Found:** no clinical metrics in the original; the numbers above are second-hand and split-dependent.
- **Use:** the **first row of Table 1** and the origin of the "findings only" convention. Its relational memory is the ancestor of CRRGN's cross-view attention, and METransformer's later criticism of it (single-expert bottleneck) is the argument for the routed experts.

### 139. Z2 R2GenCMN: cross-modal memory

- **Ref:** Chen, Shen, Song, Wan, *Cross-modal Memory Networks for Radiology Report Generation*, ACL-IJCNLP 2021 · arXiv **2204.13258** · code `github.com/zhjohnchan/R2GenCMN`.
- **Architecture:** A **shared memory recording image–text alignment** so encoding and decoding both query the same aligned space; the canonical "align the modalities before you generate" baseline.
- **Results:** quoted in most 2021–2024 tables; not lifted here — read Z2's own table.  (Size/cost: R2Gen plus a memory bank.)
- **Found:** as Z1.
- **Use:** the ancestor of the **trained projector** between cached RAD-DINO tokens and the writer (memo §3), and the baseline whose idea CRRGN's attention pooling over finding queries generalises.

### 140. Z3 M2TR / progressive transformer: concepts first, then text

- **Ref:** Nooralahzadeh, Perez Gonzalez, Frauenfelder, Fujimoto, Krauthammer, *Progressive Transformer-Based Generation of Radiology Reports*, Findings of EMNLP 2021 · arXiv **2102.09777**.
- **Architecture:** Curriculum-style **two-stage** generation: image → global **concepts** → coherent report, each stage a transformer seq2seq. **Naming warning:** the RRG literature's "M2TR" row usually refers to this model (DenseNet-151, 6 encoder / 12 decoder layers), not to the deepfake-detection paper of the same acronym.
- **Results:** not lifted; read its own table.  (Size/cost: heavy for 2021; two-stage inference.)
- **Found:** the acronym collision is a real citation bug; check which M2TR a table means before copying its row.
- **Use:** the **conceptual ancestor of CRRGN's two-head design** — the 14 finding heads *are* the concept stage, and the writer conditions on them. Cite it when justifying findings-then-text over end-to-end generation.

### 141. Z4 KiUT: inject clinical knowledge into the visual side

- **Ref:** Huang et al., *KiUT: Knowledge-injected U-Transformer for Radiology Report Generation*, CVPR 2023 · arXiv **2306.11345**.
- **Architecture:** A U-shaped transformer with **knowledge injection**: clinical knowledge guides the localisation of visual tokens, so the decoder attends to disease-relevant regions rather than the whole image.
- **Results:** -  (Size/cost: mid-size; needs a knowledge source.)
- **Found:** second-hand numbers; knowledge-source construction is the hidden cost.
- **Use:** the prior art for **region-grounded visual tokens**, which CRRGN obtains from RAD-DINO patch tokens plus finding queries. KiUT is the row that shows the idea works without a frozen foundation encoder, and therefore the honest "ours is not the first regional model" sentence.

### 142. Z5 METransformer: the multi-expert idea before MoE

- **Ref:** Wang, Liu, Wang, Zhou, *METransformer: Radiology Report Generation by Transformer with Multiple Learnable Expert Tokens*, CVPR 2023 · arXiv **2304.02211** · code from the paper.
- **Architecture:** Introduces **multiple learnable "expert" tokens** in both encoder and decoder: each expert attends to different regions, and experts are aggregated for the report — "multi-specialist consultation" instead of a single expert.
- **Results:** -  (Size/cost: 3+3 layers; cheap.)
- **Found:** no clinical-reward or RL component; its numbers are pre-2024 baselines.
- **Use:** **the single most important baseline for the MoE ablation (R8).** It shows that "multiple experts" can be *tokens*, not parameters — so CRRGN's routed LoRA experts must be argued against a token-level alternative that costs nothing. If routed experts do not beat METransformer-style expert tokens, the honest conclusion is that the MoE story is a token story.

### 143. Z6 PPKED: posterior and prior knowledge, and why CRRGN has finding heads

- **Ref:** Liu, Wu, Ge, Fan, Zou, *Exploring and Distilling Posterior and Prior Knowledge for Radiology Report Generation*, CVPR 2021 · arXiv **2106.06963**.
- **Architecture:** Two modules — a **posterior explorer** that distils multi-label disease knowledge from the image, and a **prior explorer** that distils knowledge from a graph built out of the training reports — then both are distilled into the generator.
- **Results:** -  (Size/cost: ResNet-152 + 2 enc / 1 dec; the prior graph is the cost.)
- **Found:** second-hand numbers; the prior graph is dataset-specific and does not transfer.
- **Use:** **the direct ancestor of the 14 finding heads as an intermediate representation**, and the reason a reviewer will ask "how is this different from PPKED with a bigger encoder?" The answer must be: PPKED distils labels *into* the generator and supervises the text; CRRGN keeps the labels **outside** the generator as a decision layer with a calibrated error rate the text must respect.

### 144. Z7 AlignTransformer: hierarchical region–tag alignment

- **Ref:** You, Liu, Ge, Xie, Zhang, Wu, *AlignTransformer: Hierarchical Alignment of Visual Regions and Disease Tags for Medical Report Generation*, MICCAI 2021 · arXiv **2203.10095**.
- **Architecture:** **AHA** predicts disease tags then learns multi-grained visual features by hierarchically aligning regions to tags; **MGT** generates with those aligned features. Explicitly motivated by normal regions dominating the data.
- **Results:** not lifted; read its own table.  (Size/cost: ResNet-50 + 3+3.)
- **Found:** as Z1.
- **Use:** the prior art for **attention pooling with finding queries** (V3), and the source of the "normal-dominated data bias" argument that CRRGN answers with a conformal study-level bound instead of an architectural fix.

### 145. Z8 CoFE: counterfactual explanations, not "feature-level evidence"

- **Ref:** Li, Lin, Qiu, Liang, Chen, Elsaddik, Chang, *Contrastive Learning with Counterfactual Explanations for Radiology Report Generation* (**CoFE** = **Co**unter**F**actual **E**xplanations), ECCV 2024 · arXiv **2407.14474**.
- **Architecture:** Generates **counterfactual** image/report pairs, uses contrastive learning to separate factual from counterfactual representations, then fine-tunes an LLM with a **learnable prompt** carrying both, so the model cannot rely on spurious normal-region correlations.
- **Results:** -  (Size/cost: GPT-2-class LM decoder plus counterfactual generation.)
- **Found:** counterfactual synthesis quality is the whole method; its MIMIC numbers are second-hand.
- **Use:** **a correction to the earlier assumption.** The genealogy entry "CoFE" is often expanded as "Contrastive Feature-level Evidence fusion"; the paper is *Contrastive Learning with Counterfactual Explanations*. Cite it correctly, and note that its counterfactual construction is a **cheap data-side alternative to CRRGN's reward**: if flipping the image changes the report in the right way, that is CCG-AUC (Y8) measured as a training signal rather than as an audit. One arm could combine them.

### 146. Z9 X-REM: retrieval, the baseline CRRGN omits

- **Ref:** Jeong, Tian, Li, Hartung, Behzadi, Calle, Osayande, Pohlen, Adithan, Rajpurkar, *Multimodal Image-Text Matching Improves Retrieval-based Chest X-Ray Report Generation*, MIDL 2024 · arXiv **2303.17579**.
- **Architecture:** **Retrieval-based** reporting: an image–text matching score selects the closest training report, then it is adapted to the input. No free-text generation from scratch.
- **Results:** not lifted; read its own table (its retrieval metrics are the interesting ones).  (Size/cost: a retriever over the training set; cheapest possible system at inference if a good match exists.)
- **Found:** retrieval cannot say anything the training set does not contain, which is the argument for generation — but the claim must be measured, not asserted.
- **Use:** the **floor and the sanity check**: on MIMIC-CXR, a kNN over reports is a strong baseline, and any generative system that cannot beat retrieval on clinical metrics is not adding value. It is also the honest home of CRRGN's **prior/longitudinal branch (L1–L3)**: retrieval and priors are the same idea with different machinery, so CRRGN should present its prior branch against X-REM, not only against CXRMate-2.

### 147. Z10 RGRG: knowledge base plus multi-modal alignment

- **Ref:** Yang, Wu, Ge, Zhou, Xiao, *Radiology Report Generation with a Learned Knowledge Base and Multi-modal Alignment*, Medical Image Analysis 2023 (arXiv **2112.15011**, v2 2022).
- **Architecture:** A **learned knowledge base** distilled from reports without manual labour, plus **multi-modal alignment** in which the textual embedding guides the visual feature space.
- **Results:** -  (Size/cost: mid-size; knowledge-base construction offline.)
- **Found:** second-hand numbers; the "learned KB" is not interpretable.
- **Use:** the ancestor of **text-aligned visual features**, which CRRGN gets from RAD-DINO instead of a learned KB; and a reminder that CIDEr 0.495 on MIMIC is reachable without any RL — the reason CRRGN must not lead with NLG metrics.

### 148. R24 GRPO: the primary source

- **Ref:** Shao, Wang, Zhu, Xu, Song, Bi, Zhang, Zhang, Li, Wu, Guo (DeepSeek-AI), *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, arXiv **2402.03300**, v1 Feb 2024, v3 Apr 2024.
- **Architecture:** Introduces **Group Relative Policy Optimization**: sample G outputs per prompt, use the **group mean (and std) of rewards as the baseline**, drop the critic, and keep a PPO-style clipped ratio with an optional KL to a reference model, with the KL estimated by the unbiased k3 estimator.
- **Results:** DeepSeekMath-7B **51.7%** on MATH without tools or voting; self-consistency over 64 samples reaches **60.9%**.  (Size/cost: memory roughly halves versus PPO because there is no value network.)
- **Found:** maths, not reports; the group baseline is unbiased only under its sampling assumptions.
- **Use:** **R1 and R2's citation chain terminated here.** Every GRPO variant in §5 is a patch on this objective, and the paper's own ablation is the source of the "GRPO without KL can work" observation that CRRGN's β = 0 choice leans on.

### 149. R25 RLOO: leave-one-out, the baseline GRPO's baseline replaced

- **Ref:** Ahmadian, Cremer, Gallé, Fadaee, Kreutzer, Pietquin, Üstün, Hooker, *Back to Basics: Revisiting REINFORCE-style Optimization for Learning from Human Feedback in LLMs*, arXiv **2402.14740**, v1 Feb 2024.
- **Architecture:** Shows a **REINFORCE with leave-one-out baseline** over k samples per prompt — RLOO — is simpler than PPO and competitive or better on RLHF, removing the critic *and* the value-function machinery, with a token-level KL regulariser.
- **Results:** competitive with PPO at lower memory across TL;DR/Gemma-7B-scale experiments (see the paper's tables).  (Size/cost: k forward samples per prompt, no critic.)
- **Found:** RLHF preference rewards, not multi-term clinical rewards.
- **Use:** the **second baseline algorithm** for R2 (group RL vs actor–critic), and the theoretical reason the **mean-only baseline (Dr. GRPO)** is legitimate: the leave-one-out estimate is the unbiased form, the group mean is its biased-but-cheaper cousin. This is the citation that makes the R2 rung a comparison rather than an assertion.

### 150. R26 REINFORCE++: global normalisation, and why GRPO's local normalisation is biased

- **Ref:** Hu, Liu, Xu, Shen, *REINFORCE++: Stabilizing Critic-Free Policy Optimization with Global Advantage Normalization*, arXiv **2501.03262**, v1 Jan 2025 (v9 retitled *...with Global Normalization*).
- **Architecture:** Keeps the critic-free REINFORCE shape but replaces **prompt-level (local) advantage normalisation** with **batch-level global normalisation**, arguing local normalisation gives inaccurate advantages, overfits, and is a **biased estimator**; adds a token-level KL penalty for stability.
- **Results:** reported more stable than GRPO and RLOO across RLHF benchmarks at 7B (see its tables).  (Size/cost: no critic, no reference-model forward beyond the KL term.)
- **Found:** the bias claim is about sample-level normalisation under a particular estimator; verify before repeating it as fact.
- **Use:** **a real risk to CRRGN's GDPO design.** CRRGN normalises per reward term *within a group* (GDPO). R26 says group-local normalisation is biased. The two are not the same operation — GDPO normalises *terms*, R26 normalises *samples* — but a reviewer will ask, so §5 must state the distinction in one sentence and, ideally, ablate **local vs global** advantage normalisation once (cheap: one flag in the loss).

### 151. R27 VinePPO: credit assignment by re-sampling, and where CRRGN can afford it

- **Ref:** Kazemnejad, Aghajohari, Portelance, Sordoni, Reddy, Courville, Le Roux, *VinePPO: Refining Credit Assignment in RL Training of LLMs*, ICML 2025 · arXiv **2410.01679**.
- **Architecture:** Replaces a learned value network with **Monte-Carlo value estimates**: from intermediate states, resample continuations and average their returns, giving per-step advantages that a single trajectory cannot provide.
- **Results:** better credit assignment and higher sample efficiency than PPO/GRPO at matched compute on maths (see its tables); the cost is the extra rollouts.  (Size/cost: **k extra rollouts per step** — expensive for a 300-token report, cheap for a 3–6 step tool trajectory.)
- **Found:** variance from few continuations; the estimates are biased for long horizons.
- **Use:** **the right tool for the wrong stage.** Not affordable for the writer's long rollouts, but exactly right for the **prescription agent (P8)**, whose trajectories are a handful of tool calls: re-sampling from "the guideline has been retrieved" is a few forward passes, and it gives step-level credit for *which* tool call was wrong. This is the concrete answer to "how does the agent learn from one scalar reward".

### 152. R28 Kimi k1.5: long-CoT RL, and the lesson CRRGN takes from it

- **Ref:** Kimi Team, *Kimi k1.5: Scaling Reinforcement Learning with LLMs*, arXiv **2501.12599**, v1 Jan 2025, v4 Jun 2025.
- **Architecture:** A multimodal LLM trained with RL on long chain-of-thought, with **curriculum over context length**, **length penalties**, and a critic-free objective; reports that RL without a value network scales, and that "reflection" patterns emerge.
- **Results:** reported to match or exceed GPT-4o/Claude-3.5 on several reasoning benchmarks (see its tables); the paper's own framing is a training-practice report, not an ablation-per-claim study.  (Size/cost: large-scale; not a 24 GB recipe.)
- **Found:** pre-training-scale claims; its RL details are a practice report and were partly superseded by R16 (DeepSeek-V3.2) inside this log.
- **Use:** two lessons, one of them a refusal. (a) The **length penalty** inside the objective is the precedent for CRRGN's length term, and it is the same mechanism that keeps Y10's reports from inflating. (b) The **long-CoT recipe is deliberately not used**: Y10 finds thinking does not help CXR reporting and Y9 finds gains can be non-visual, so CRRGN's thinking-off choice is a decision with two citations behind it, not an omission.

