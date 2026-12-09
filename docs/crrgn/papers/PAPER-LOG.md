# Paper log: 149 entries for CRRGN

(77 from rounds 1–3, 47 from round 4, 25 from round 5. The earlier header said 68, which was a miscount;
the heading count is the authority.)

Every entry has the same fields — Ref, what it does, key numbers, size/cost, use in CRRGN, caveat —
so any two papers can be compared without re-reading them.

Rounds 1–3 prefixes: **V** vision, **W** report-generation systems, **S** supervised objectives and
hybrids, **R** RL algorithms, **D** decoders, **M** MoE and parameter-efficient routing, **C** conformal,
**P** prescription and agents.
Round-4 prefixes: **T** test-time compute and verifiers, **K** diffusion and non-autoregressive decoders,
**U** anatomy and grounding, **L** longitudinal / retrieval / agents, **J** the RL frontier,
**Q** efficiency, **N** evaluation.
Round-5 prefixes: **Y** direct competitors (2026 competitors doing this task), **Z** classical baselines
(the genealogy a main table must contain), **R24–R28** primary sources for the base RL algorithms.

**How to trust this.** Entries were assembled on 2026-12-08 from abstracts, arXiv HTML, publisher pages
and conference PDFs. A number is copied from the table or section named beside it. Anything marked
**UNVERIFIED** was not opened at its source — most of those come from the two earlier rounds in
`research/research_notes/`. Re-check a number before it enters the paper's own tables.

**Round-1/2 papers.** Where an entry is a round-1 note (A1–A9, B1–B9, C1–C9, F1–F9, G1–G9, H1–H9) it is
marked. Those notes are in `research/research_notes/`.

---

## V — Vision encoders

### V1 RAD-DINO: a chest X-ray-specific vision transformer
- **Ref:** Pérez-García et al., *Radiology: Artificial Intelligence* / Microsoft `microsoft/rad-dino`, 2024–2026 · MIT weights.
- **What it does:** DINOv2 self-supervised pretraining on ~800k chest X-rays; ViT-B/14, 86.6M parameters. Produces a CLS token and patch tokens.
- **Key numbers:** Frozen probe macro-AUROC **92.26** on adults vs **77.60** for a frozen ImageNet DenseNet-121; **79.19 vs 56.11** on children. A *fully fine-tuned* DenseNet-121 reaches only **88.35**.
- **Size / cost:** 86.6M frozen; 518 px input; 37×37 patch grid.
- **Use in CRRGN:** the encoder (memo §2). Replaces RL-ACRGNet's pooled ImageNet vector.
- **Caveat:** no text alignment, so it cannot serve a contrastive image–text loss on its own.

### V2 Pooling destroys small findings
- **Ref:** round-1 note E3 (RAD-DINO probing study).
- **What it does:** Compares CLS-token, global-average-pooled and lesion-box patch features for finding detection on RAD-DINO.
- **Key numbers:** Nodule AUC **0.836** from CLS vs **0.964** from patch tokens inside the lesion box. On a controlled-perturbation panel, CLS sits at chance (0.500–0.524).
- **Size / cost:** one frozen encoder pass.
- **Use in CRRGN:** the justification for keeping 32 visual tokens instead of one vector.
- **Caveat:** measured on classification AUC, not on downstream report quality.

### V3 Learned multi-depth pooling is the modern MultiFusionNet
- **Ref:** round-1 note E4.
- **What it does:** Attention-pools four depths of frozen RAD-DINO into finding queries, versus a linear head on CLS.
- **Key numbers:** ≈**0.864** mean AUROC vs ≈**0.816** for a linear head on CLS. Layer choice barely matters: blocks 9–12 ≈0.865, blocks 3/6/9/12 ≈0.864.
- **Size / cost:** small trainable pooling module over a cached grid.
- **Use in CRRGN:** the P1 phase; the direct successor to MultiFusionNet's FDSFM concat.
- **Caveat:** higher mean accuracy did not reliably shrink subgroup gaps, so subgroup audits are required.

### V4 Small chest X-ray-pretrained encoders
- **Ref:** round-1 note E6 (EVA-X family).
- **What it does:** Chest X-ray pretraining at 6M and 22M parameters.
- **Key numbers:** EVA-X-S (22M) beat a five-model ImageNet ensemble, **0.828 vs 0.814** macro-AUROC, with a tenth of the parameters and ≈**7.8×** less latency.
- **Size / cost:** 6M / 22M.
- **Use in CRRGN:** the fallback if a head on cached features underfits; also the "small models for trivial tasks" evidence.
- **Caveat:** classification only; no generative evidence.

---

## W — Report-generation systems

### W1 CARE-X
- **Ref:** ReXrank leaderboard entry, 2026 · SigLIP2-so400M + Phi-4-mini 3.8B.
- **What it does:** Auxiliary classifier heads plus RL on a ≈4.2B VLM.
- **Key numbers:** 1/RadCliQ-v1 **1.213**, GREEN **0.388**, RaTEScore 0.607, RadGraph 0.283, BLEU-2 0.267.
- **Size / cost:** ≈4.2B; weights not released.
- **Use in CRRGN:** the stretch target and the "heads plus RL beat raw scale" precedent.
- **Caveat:** closed weights; numbers are leaderboard-only.

### W2 REVA-PO: stabilising RL for chest X-ray report generation
- **Ref:** Li et al., arXiv **2607.10147** v2, Sep 2026 · code `LiGuo12/REVA_PO`.
- **What it does:** Two fixes to GRPO for RRG: **RER** (per-response KL weights driven by advantage and reference entropy) and **VAPR** (periodic reset of reference and current policy to the best validation checkpoint). Three-stage pipeline: warm-up, classifier-guided SFT, RL.
- **Key numbers:** CheXpert precision **0.569**, CheXpert F1 **0.506**, RadGraph F1 **0.246** on MIMIC-CXR; BLEU-4 +5.1% on MIMIC, +3.6% on IU-Xray; CheXpert F1 +4.5% and RadGraph F1 +12.8% over prior leaders. RadGraph 0.218 → 0.246 over STREAM.
- **Size / cost:** LoRA on 3B and 7B Qwen2.5-VL; two RTX 4090s.
- **Use in CRRGN:** the reference-discipline choice (resets, not an EMA KL anchor), and a like-for-like baseline because it uses the same datasets and metrics as RL-ACRGNet.
- **Caveat:** its BLEU-4 reward beat its RadGraph reward on CheXpert F1 (0.506 vs 0.480), so reward weights cannot be assumed.

### W3 UniRG-CXR: scaling medical imaging report generation with multimodal RL
- **Ref:** arXiv **2601.17151** v2, 2026.
- **What it does:** GRPO with composite rule-based, model-based and LLM-based rewards; conditions on image, indication and optional priors.
- **Key numbers:** 1/RadCliQ-v1 **1.18**, RadGraph 0.268, GREEN 0.36, RaTEScore 0.602, BLEU-2 0.259. SOTA across four datasets and two generation settings on the Feb 2026 ReXrank snapshot.
- **Size / cost:** 9B; open weights.
- **Use in CRRGN:** the strongest open baseline and the teacher for distillation (W2's own teacher is UniRG-CXR-8B).
- **Caveat:** trained on IU-Xray too, so its IU numbers are partly in-domain.

### W4 CXRG-SVLM: a parameter-efficient small VLM for multi-view CXR reporting
- **Ref:** *Scientific Reports*, Oct 2026.
- **What it does:** QLoRA-tuned small VLM, multi-view, findings section, rule-based entity evaluation.
- **Key numbers:** **1.99B** loaded parameters, **38.1M trainable (1.91%)**; IU-Xray ROUGE-L **0.3527**, METEOR **0.2744**; **5.27 s** per report on one GPU. Strongest F1 for normal descriptors; measurable agreement for effusion, pneumothorax and mediastinum.
- **Size / cost:** one GPU, one T4-class device.
- **Use in CRRGN:** proof that the 2B + LoRA regime is publishable at this venue level, and the latency benchmark.
- **Caveat:** its own evaluation is rule-based entity matching, not RadGraph or GREEN; the numbers are not comparable with ReXrank.

### W5 CXRMate-RRG24 / CXRMate-2
- **Ref:** ReXrank entry and round-1 notes A4/B5 · public weights.
- **What it does:** Small encoder–decoder (0.2B) with SCST and a RadGraph reward; CXRMate-2 is a 3B decoder on frozen RAD-DINO that conditions on the prior study.
- **Key numbers:** RRG24 1/RadCliQ-v1 **0.887**, RadGraph 0.22, GREEN 0.338, RaTEScore 0.521, BLEU-2 0.198. CXRMate-2: BLEU-4 0.245, ROUGE-L 0.421, RadGraph-XL 40.3, CheXbert 48.3, GREEN 46.6, RaTEScore 67.6.
- **Size / cost:** 0.2B and 3B.
- **Use in CRRGN:** the single most important comparison — it is RL-ACRGNet's family with a clinical reward, and it beats 7B models at 0.2B.
- **Caveat:** CXRMate-2 uses priors, so its numbers belong in a separate column.

### W6 MAIRA-2
- **Ref:** Microsoft, 2024–2026 · research licence.
- **What it does:** 7B medical VLM; grounding, frontal + lateral, prior and indication.
- **Key numbers:** On its own official test (2,461 findings reports): BLEU-4 **0.234**, METEOR 0.419, ROUGE-L 0.384, RadGraph F1 **0.346**, CheXbert micro-14 0.585 / macro-14 0.427. On ReXrank: 1/RadCliQ-v1 **0.694**, RadGraph 0.131, GREEN 0.224.
- **Size / cost:** 7B.
- **Use in CRRGN:** the "official test" reference and the demonstration that protocol changes rankings (paper 0.384 ROUGE-L vs ReXrank 0.694 1/RadCliQ).
- **Caveat:** the gap between its own numbers and its ReXrank numbers is the clearest evidence in the notes that protocols are not interchangeable.

### W7 CheXOne-R1
- **Ref:** ReXrank entry, 2026 · open weights, Qwen2.5-VL-3B, already GRPO-trained.
- **What it does:** GRPO-tuned 3B chest X-ray reporter.
- **Key numbers:** 1/RadCliQ-v1 **1.023** (best open at ≤3B), RadGraph 0.234, GREEN 0.314, RaTEScore 0.519, **CRIMSON 0.080**, BLEU-2 0.215.
- **Size / cost:** ≈3B; open weights.
- **Use in CRRGN:** the starting checkpoint that skips most SFT, and the cautionary case for single-metric ranking (fifth on 1/RadCliQ, worst-but-two on CRIMSON).
- **Caveat:** CRIMSON 0.080 shows a model can rank well on a composite and badly on clinical errors.

### W8 MedGemma: an open VLM for diverse medical applications
- **Ref:** *Nature Medicine*, Oct 2026 (MedGemma evaluation).
- **What it does:** Systematic evaluation of MedGemma against general and medical models across tasks, including a compute-normalised comparison.
- **Key numbers:** "medically specialized models such as MedGemma exhibited a distinct performance-efficiency advantage"; **a 500-fold difference in computational cost** between MedGemma 4B and the most expensive comparator, at competitive accuracy on medical vision tasks. Reports were equal or better than the original in **68% of normal** vs **49% of abnormal** studies.
- **Size / cost:** 4B and larger.
- **Use in CRRGN:** the "normal is easy" evidence behind the triage gate, and the cost argument.
- **Caveat:** the 68/49 figure is a study-level statistic on one dataset, not a guarantee.

### W9 CheXalign: preference fine-tuning without human feedback
- **Ref:** ACL 2025 long papers, `2025.acl-long.1342`.
- **What it does:** Automated preference-pair generation for chest X-ray VLMs; offline DPO and KTO.
- **Key numbers:** SOTA on MIMIC-CXR at the time; KTO moved GREEN 0.249 → 0.328 on CheXagent with **no alignment tax on six other chest X-ray tasks**. Under a GREEN-only objective reports ran **2.51×** longer than the reference; with length control, **1.23×**.
- **Size / cost:** CheXagent (8B) and CheXagent-2.
- **Use in CRRGN:** the length-hacking evidence and the "offline preference stage with no reward model" alternative.
- **Caveat:** offline DPO cannot optimise a metric the pairs were not built from.

### W10 CLARIFID: impression-centric RL with detailed findings
- **Ref:** *Expert Systems with Applications*, Mar 2026, S0957417425042484.
- **What it does:** Section-aware pretraining (Findings → Impression), then **PPO with the CheXbert F1 of the Impression as the reward**, controlled decoding that completes Findings first, and a ViT multi-view encoder. Inference uses next-token forcing plus report-level re-ranking.
- **Key numbers:** "state-of-the-art clinical efficacy on MIMIC-CXR" (the abstract gives no digits in the excerpt read).
- **Size / cost:** not stated in the excerpt.
- **Use in CRRGN:** the strongest argument that the **Impression** deserves its own reward term, and a PPO baseline against our group RL.
- **Caveat:** an Impression-only CheXbert reward is exactly the over-reporting risk OraPO showed (precision 0.24 vs recall 0.83); report precision and recall separately.

### W11 GRAIL: grounded visual alignment for medical VLMs
- **Ref:** Findings of EMNLP 2026, `2026.findings-emnlp.536`.
- **What it does:** Uses a frozen expert's anatomical/label priors to **rank candidate reports by image consistency**, combined with textual and clinical rewards. LoRA r=16, α=32 on the decoder's self-attention and MLP.
- **Key numbers:** Covered-label F1 **55.8 → 57.2**; uncovered-label F1 **42.1 → 42.4**, i.e. no degradation outside the expert's label space (−0.3 drop).
- **Size / cost:** LoRA on a medical VLM; 80 GB A100; batch 8, 3 epochs.
- **Use in CRRGN:** the template for a *reranker* that does not narrow the output space, and its coverage metric for "does the reward bias the label space?"
- **Caveat:** the expert's label space is CheXpert's top-5, which is narrower than our 14.

### W12 UR²-MLLM: uncertainty-aware revisit reasoning
- **Ref:** Findings of EMNLP 2026, `2026.findings-emnlp.696`.
- **What it does:** Three stages — uncertainty-aware perception, grounded multimodal reasoning, clinically faithful generation via RL — plus a data pipeline of uncertainty-aware reasoning trajectories.
- **Key numbers:** not extracted from the excerpt.
- **Size / cost:** not stated in the excerpt.
- **Use in CRRGN:** the closest precedent for making *uncertainty* a first-class training signal rather than a post-hoc gate; a direct competitor to our claim that conformal bands belong inside training.
- **Caveat:** no numbers captured; read the tables before citing.

### W13 DobicVLM: GRPO with programmatic clinical rewards
- **Ref:** arXiv **2607.18988**, 2026.
- **What it does:** SFT on MedGemma-4B then GRPO with rule-based rewards: structural verification, an anatomical checklist, semantic similarity and length constraints — no neural reward model.
- **Key numbers:** Trained on **1,000** image–report pairs from a private dataset; blinded expert review on **69** held-out cases; best impression accuracy **27.2%** and medical terminology **86.5%**, beating Gemini 2.5 Flash and the MedGemma-4B baseline on most criteria, with minor losses in completeness and referrals.
- **Size / cost:** 4B; 1,000 pairs.
- **Use in CRRGN:** the best evidence that **rule-based rewards suffice** at small data scale, and a precedent for "referrals" as a scored output — directly relevant to the prescription module.
- **Caveat:** private data, 69 cases, no public split. Not reproducible; cite as a design precedent only.

### W14 CURV: coherent uncertainty-aware reasoning for X-ray reports
- **Ref:** NeurIPS 2025.
- **What it does:** Uncertainty modelling + a structured reasoning module + a **coherence-driven RL** strategy, so the report expresses diagnostic confidence.
- **Key numbers:** qualitative claims of superior interpretability and clinically accurate reports; no digits in the excerpt.
- **Use in CRRGN:** the "confidence in text" prior art; our difference is that confidence is *calibrated with a guarantee*, not merely expressed.
- **Caveat:** coherence-driven RL is not formal risk control.

### W15 Phrase-grounded APO
- **Ref:** CVPR 2026.
- **What it does:** Phrase-grounded automatic preference optimisation for chest X-ray report generation, evaluated across several generators (RGRG, XrayGPT, GPT4-inhouse, R2GenGPT, CV2DisGPT2) and datasets (MIMIC-CXR, CheXpert, VinDr, Chest ImaGenome Gold).
- **Key numbers:** Improvements of **8–42%** across evaluation measures on the main datasets and **13.5–78.29%** (mean 39.98%) on Chest ImaGenome Gold.
- **Size / cost:** applies to any generator; the APO stage is model-agnostic.
- **Use in CRRGN:** evidence that preference optimisation transfers across generators, which supports applying our reward to both the 0.8B and the 2B writer.
- **Caveat:** gains are metric-specific and the baselines are weaker than 2026 leaders.

---

## S — Supervised objectives and SFT/RL hybrids

### S1 EditGRPO
- **Ref:** Zhang et al., IJCNLP-AACL 2025 · arXiv **2509.22812** · `taokz/EditGRPO`.
- **What it does:** Mixed-policy GRPO. Inside each group, interleave the model's own rollouts with minimally edited copies (sentences conflicting with the reference deleted or replaced, similarity-matched), then recompute log-probs and advantages. Built on Dr. GRPO with an unweighted sum of clinical metrics as reward.
- **Key numbers:** Qwen2.5-VL-3B, MIMIC-CXR, average over 7 clinical metrics: SFT (ep3) **0.4401**; GRPO without SFT **0.1735**; SFT+GRPO **0.4228**; SFT+Dr. GRPO **0.4528**; **SFT+EditGRPO 0.4716**; paragraph-level edits 0.4380. RadGraph F1 slightly *lower* (0.2841 vs 0.2959). OOD: IU-Xray 0.4348 vs 0.4160; PadChest-GR **0.2595** vs 0.1926.
- **Size / cost:** 3B; 4×A100 80 GB, ~5 days for 1,000 steps; LR 1e-6; rollout batch 32.
- **Use in CRRGN:** the default RL stage shape (memo §5). It is the only paper that fixes the exact failure our writer will have — groups collapsing to "no finding".
- **Caveat:** LoRA not stated; no forgetting measurement; RadGraph F1 regresses, so report it separately.

### S2 ASFT: anchored supervised fine-tuning
- **Ref:** Zhu et al., ICLR 2026 · arXiv **2509.23753** · `zhuchichi56/ASFT`.
- **What it does:** Reads DFT as reward-weighted regression; keeps DFT's token-probability weights and adds a light KL to the reference model. LoRA variant is the recommended one.
- **Key numbers:** LLaMA-2-7B on medical data: base 31.38, SFT 33.44, DFT **25.97**, iw-SFT 33.04, **ASFT 42.03**, GRPO 32.53, DAPO 42.25, SFT→DAPO 40.24, **ASFT→DAPO 44.10**. Cost: ASFT-LoRA 0.594 h / 40.70 GB vs SFT 0.524 h / 38.96 GB; DAPO 21.6 h / 488 GB.
- **Size / cost:** ≈1.13× time and +4% memory over SFT with LoRA (7B reference).
- **Use in CRRGN:** the writer's SFT loss (memo §4).
- **Caveat:** medical multiple-choice QA on a 2023 text model, not long reports or VLMs. The KL weight is not recorded.

### S3 EAFT: entropy-adaptive fine-tuning
- **Ref:** Diao et al., 2026 · arXiv **2601.02151** · `PRIS-CV/EAFT`.
- **What it does:** Traces SFT forgetting to "confident conflicts" — labels on tokens where the model is confident and wrong — and scales each token's loss by the normalised entropy of its prediction.
- **Key numbers:** Qwen3-4B-Thinking on medical data: medical average SFT 73.6 vs EAFT 73.7; general average SFT **81.3 (−4.8)** vs EAFT **84.5 (−1.6)**. Qwen3-4B-Instruct on tool calls: BFCL v3 61.4 vs 60.8; general average **74.8 (−6.3)** vs **77.5 (−3.6)**.
- **Size / cost:** free — entropy comes from the same logits, no extra model or pass.
- **Use in CRRGN:** always-on gate on the SFT loss, for both writer and agent (memo §4, §8).
- **Caveat:** improves retention, not target accuracy. Text only; effect on a later RL stage untested.

### S4 SDFT: self-distillation enables continual learning
- **Ref:** Shenfeld et al., 2026 · arXiv **2601.19897** · in TRL as `trl.experimental.sdft.SDFTTrainer`.
- **What it does:** On-policy learning from demonstrations. The student generates from the plain prompt; the same model with the demonstration in context is the teacher on those tokens. RL's on-policy data with SFT's dense signal, no reward function.
- **Key numbers:** Qwen2.5-7B-Instruct, new-task accuracy / six-benchmark average — medical: SFT 35.5/60.2, DFT 36.2/64.0, **SDFT 40.2/65.4**, base 30.1/65.5; tool use: SFT 63.2/56.0, **SDFT 70.6/65.4**. With answer-only supervision on Olmo-3-7B-Think: base 31.2, SFT 23.5, **SDFT 43.7**.
- **Size / cost:** ≈2.5× FLOPs and 4× wall-clock vs SFT.
- **Use in CRRGN:** the prescription agent's SFT, which has few expert trajectories and must keep general tool skills. Also an ablation for the writer.
- **Caveat:** needs the model to use an in-context demonstration well; untested on VLMs and report generation.

### S5 Beyond log-likelihood: probability-based SFT objectives
- **Ref:** Li et al., ICML 2026 · arXiv **2510.00526**.
- **What it does:** Compares NLL against −p-family objectives across 8 backbones, 27 benchmarks and 7 domains, and shows the winner depends on the model's prior for the target data, measured as the mean predicted probability of training tokens before fine-tuning.
- **Key numbers:** Mean predicted token probability — maths (strong) 0.76–0.81, medical (intermediate) 0.50–0.59, puzzles (weak) 0.01–0.07. Medical accuracy NLL vs −p: Qwen2.5-1.5B 35.13 vs 35.02; LLaMA-3.1-8B 47.23 vs 45.89. Model-weak puzzles, exact match: NLL 35.20 vs **−p 0.00**.
- **Size / cost:** same as SFT.
- **Use in CRRGN:** the decision rule for which SFT loss to use (memo §4).
- **Caveat:** text only, medical tasks are QA; for a VLM the prior also depends on projector alignment.

### S6 SFT or RL for tool-calling agents
- **Ref:** Laskar et al., REALM @ EMNLP 2026 · arXiv **2609.17848**.
- **What it does:** Controlled comparison of LoRA SFT, GRPO and SFT→GRPO on six Qwen3 models (0.6B–32B), three function-calling datasets and their mix, in-distribution and cross-dataset.
- **Key numbers:** LoRA SFT best in-distribution in **15 of 18** settings; GRPO wins **29 of 54** cross-dataset settings by under one point on average; SFT→GRPO "rarely strongest". Qwen3-4B on xLAM: SFT 88.0, GRPO 83.3, SFT→GRPO 84.2 (zero-shot 76.6). Qwen3-0.6B: 85.6 / 79.2 / 81.1 (zero-shot 66.0).
- **Size / cost:** LoRA from 0.6B to 32B on one 8×H200 node.
- **Use in CRRGN:** the prescription agent's training order — SFT is the main stage, GRPO is the test (memo §7).
- **Caveat:** SFT→GRPO split the data in half, handicapping it; tasks are generic function calling, not clinical advice.

### S7 GRASP: group-adaptive hybrid RL-SFT
- **Ref:** Dong et al., 2026 · arXiv **2610.34561** · `sea-comet/GRASP-MedVQA`.
- **What it does:** Applies RL and SFT to the same rollouts every update: a GSPO-style RL branch on the model's own reasoning, plus an SFT branch on the gold short answer weighted by group accuracy, so all-correct and all-wrong groups still teach.
- **Key numbers:** Qwen3-VL-8B LoRA, exact match (in-domain / OOD open / OOD all): zero-shot 51.9/15.9/25.6; SFT 62.5/22.9/21.2; GSPO 60.4/22.8/28.0; staged SFT→GSPO 63.9/23.0/27.0; HPT switch 68.7/24.2/29.8; **GRASP 71.9/25.5/28.6**. On Gemma 3-4B, leads staged controls by 5.2–7.5 in-domain and 4.8–7.8 OOD.
- **Size / cost:** rank-32 LoRA on attention+MLP of vision encoder and LM = 102.7M trainable (1.17%); 4×A100 80 GB, 20 h (81 GPU-hours).
- **Use in CRRGN:** the cheaper alternative to EditGRPO — add an NLL term on the reference weighted by (1 − group mean reward).
- **Caveat:** short-answer VQA, not long reports; with a continuous reward the group-accuracy weight must be redefined.

### S8 DFT: generalisation of SFT from an RL perspective
- **Ref:** Wu et al., ICLR 2026 · arXiv **2508.05629** · in TRL as `SFTConfig(loss_type="dft")`.
- **What it does:** Shows the SFT gradient is a policy gradient with an implicit reward inversely proportional to the model's probability of expert actions, then multiplies each token's NLL by that probability (stop-grad) — a one-line change.
- **Key numbers:** Average@16 over five maths benchmarks: Qwen2.5-Math-1.5B base 15.92, SFT 18.01, **DFT 31.58**; with LoRA SFT 16.87 vs **DFT 32.90**. Qwen2.5-VL-3B: MathVerse 35.66 vs 37.54. **On medical QA: 25.97, below both base (31.38) and SFT (33.44)**.
- **Size / cost:** same as SFT (0.521 vs 0.524 h; 38.90 vs 38.96 GB on LLaMA-2-7B).
- **Use in CRRGN:** the weight function inside ASFT; never used alone on medical text.
- **Caveat:** collapses on model-weak tasks (−p exact match 0.00); its gains live where the model already has the knowledge.

### S9 On-policy distillation and teacher choice
- **Ref:** round-1 notes F7/F8.
- **What it does:** The student writes its own outputs and a teacher scores every token — RL's on-policy data with SFT's dense signal; F8 isolates the teacher's role in what the student retains.
- **Key numbers:** **74.4%** on AIME'24 for **1,800** GPU-hours vs 67.6% for **17,920** with RL. Students of an RL-trained teacher keep OOD skills (relative OOD-change **0.131** vs **1.998** with a base teacher).
- **Size / cost:** one teacher forward pass per student token.
- **Use in CRRGN:** distilling the 4B writer into the 0.8B one, and the rule "distil from the RL teacher, never an SFT-only one".
- **Caveat:** plain OPD collapses into repetition on report distillation (see W2's teacher in S-entry AdaOPD, round-2 note I3), so the weighted variant is required.

---

## R — RL algorithms

### R1 GRPO
- **Ref:** Shao et al. (DeepSeekMath), 2024 · round-1 note C1.
- **What it does:** Group Relative Policy Optimization: sample G outputs per prompt, use the group mean (and originally std) reward as the baseline, no critic.
- **Key numbers:** Removes "another model of comparable size as the policy model" from memory. Under the same reward, matches or beats SCST (GREEN **41.7** vs 41.5 with LoRA).
- **Size / cost:** one policy in memory.
- **Use in CRRGN:** the base algorithm.
- **Caveat:** the 2024 loss has known length and difficulty biases, superseded by R2–R4.

### R2 DAPO and Dr. GRPO
- **Ref:** round-1 notes C2 (DAPO), C3 (Dr. GRPO).
- **What it does:** DAPO — token-level loss averaging plus **clip-higher** (ε_low 0.2, ε_high 0.28). Dr. GRPO — drop the length and std normalisations, keep only the mean baseline.
- **Key numbers:** DAPO's fixes take a 32B model from **30 to 50** on AIME. TRL labels GRPO's std normalisation "not recommended".
- **Size / cost:** one policy.
- **Use in CRRGN:** `loss_type="dr_grpo"` or `"dapo"` with `epsilon_high=0.28`.
- **Caveat:** no VLM-with-long-text evidence; both were tuned on maths.

### R3 GDPO
- **Ref:** Liu et al., PMLR **v306**, 2026 (also round-1 note C4).
- **What it does:** Shows that applying GRPO's normalisation to distinct multi-reward combinations **collapses them into identical advantage values**, destroying training-signal resolution and sometimes causing early failure. GDPO decouples per-reward normalisation before summing.
- **Key numbers:** Consistently beats GRPO on tool calling, maths reasoning and coding reasoning, on both correctness and constraint-adherence metrics.
- **Size / cost:** free — it is a change to the advantage computation.
- **Use in CRRGN:** required, because the reward has 5–6 terms (memo §5).
- **Caveat:** evidence is text-only; report-like rewards untested.

### R4 CISPO and the ScaleRL study
- **Ref:** round-1 note C5; MiniMax ScaleRL, ~400,000 GPU-hours.
- **What it does:** CISPO clips importance weights so every token keeps a gradient. ScaleRL compares recipes at scale and recommends CISPO, FP32 logits at the LM head, and zero-variance filtering.
- **Key numbers:** 400k GPU-hours of comparison; GSPO diverged in their runs and the MoE run did not recover.
- **Size / cost:** cluster-scale study; the recommendations are cheap.
- **Use in CRRGN:** the robustness check and three free settings (FP32 logits, zero-variance filtering, CISPO).
- **Caveat:** its scale is 100× ours, so only the cheap recommendations transfer.

### R5 GSPO and SAPO
- **Ref:** round-1 note C6; Qwen's SAPO note for Qwen3-VL.
- **What it does:** GSPO — one sequence-level probability ratio per report, claimed to stabilise MoE RL. SAPO — a soft gate instead of a hard clip.
- **Key numbers:** GSPO's MoE stability claim is contested by R4, which saw it diverge.
- **Size / cost:** one policy.
- **Use in CRRGN:** ablation only, with the MoE arms.
- **Caveat:** if we use it, report the divergence check, not just the final score.

### R6 VAPO
- **Ref:** round-1 "checked, not kept" list.
- **What it does:** A modern value-based PPO variant with a critic.
- **Key numbers:** SPIRE reports VAPO retaining an advantage on Qwen2.5-7B AIME-2024 (60.4 vs 58.6) at the cost of a separate critic.
- **Size / cost:** a critic of comparable size — the thing group RL removed.
- **Use in CRRGN:** cluster-tier upper bound only.
- **Caveat:** irrelevant on 24 GB.

### R7 C-GRPO
- **Ref:** NeurIPS 2026, round-1 note C-list.
- **What it does:** Conformal stopping rules for adaptive rollout budgets, with a finite-sample guarantee — the only paper found that puts conformal machinery inside RL.
- **Key numbers:** not extracted.
- **Size / cost:** free at inference.
- **Use in CRRGN:** prior art for "conformal inside the loop", and a cheaper alternative for rollout budgeting than a fixed G.
- **Caveat:** it controls the *stopping* decision, not the output's correctness.

### R8 G²RPO
- **Ref:** Rad et al., PMLR **v306**, 2026.
- **What it does:** Formalises GRPO as a dynamical flow on the probability simplex and shows it induces a collision field over correct modes, pushing towards a winner-take-all vertex. Adds an advantage bonus **inverse to each mode's probability** to keep under-represented correct modes alive.
- **Key numbers:** 7B and 14B on maths, AIME 2024/2025 — GRPO loses up to **57%** of active correct modes; G²RPO raises correct-mode coverage by **172–205%**, reduces single-mode concentration, prevents late-stage entropy crash, and improves pass@1 by **+1.4 to +7.9** points over GRPO.
- **Size / cost:** free advantage change.
- **Use in CRRGN:** the diversity guard, with the CheXbert label vector as the mode (memo §5, techniques/RL-2026 §2).
- **Caveat:** "mode" is defined for maths answers; our instantiation (findings combination) is an untested adaptation.

### R9 GTPO and GRPO-S
- **Ref:** Tan et al., PMLR **v306**, 2026.
- **What it does:** Dynamic entropy weighting — distribute reward across tokens (GTPO) or sequences (GRPO-S) in proportion to policy entropy, giving token-specific advantages.
- **Key numbers:** New SOTA on AIME and MATH-500, beating prior entropy-guided baselines.
- **Size / cost:** small change to the advantage computation.
- **Use in CRRGN:** a variant of the G²RPO idea; try one, not both.
- **Caveat:** entropy-weighted rewards interact with the length guard.

### R10 MRPO
- **Ref:** Han et al., PMLR **v306**, 2026.
- **What it does:** Enforces an **L1** constraint on policy updates instead of a KL: tolerant of low-probability actions, strictly suppressing small probability perturbations, with sparse updates and a TRPO-style monotonic improvement bound.
- **Key numbers:** Doubles GRPO's gains in preference alignment; beats DAPO on mathematical reasoning; beats DPO offline using only binary rewards.
- **Size / cost:** one policy.
- **Use in CRRGN:** interesting for the offline preference stage; not the main loop.
- **Caveat:** no vision or generation evidence.

### R11 SDPO
- **Ref:** Hübotter et al., PMLR **v306**, 2026 ("Reinforcement Learning via Self-Distillation").
- **What it does:** Treats the current model **conditioned on tokenised feedback** as a self-teacher and distils its feedback-informed next-token predictions back into the policy, converting feedback into a dense signal with no external teacher or reward model. Also works in scalar-only RLVR by using successful rollouts as implicit feedback for failures.
- **Key numbers:** Improves sample efficiency and final accuracy over strong RLVR baselines on scientific reasoning, tool use and LiveCodeBench v6.
- **Size / cost:** one extra conditioned forward pass per rollout.
- **Use in CRRGN:** the natural fit for the writer, whose "feedback" is the reference report; it is the principled version of EditGRPO.
- **Caveat:** needs feedback text; the mechanism overlaps with R12 and S4 — pick one.

### R12 SC-GRPO
- **Ref:** Findings of EMNLP 2026, `2026.findings-emnlp.1766`.
- **What it does:** Conditions the model on its own **verified** trajectories, measures the per-token KL between the original and conditioned distributions, and uses that KL as a **multiplicative weight on GRPO gradients**. Proves that distilling from such a self-teacher gives infeasible weighted-average solutions when several verified trajectories exist — which is why the KL is used as a weight, not as a distillation target.
- **Key numbers:** **+8.1%** over GRPO and **+5.9%** over DAPO across five benchmarks (maths, code, agentic), with stronger OOD; beats OPD.
- **Size / cost:** one extra forward pass per group.
- **Use in CRRGN:** credit assignment when a group contains several good reports with different wording — exactly our case.
- **Caveat:** needs a verified trajectory, i.e. a reliable reward; with a noisy reward the "verified" set is wrong.

### R13 JANUSPO
- **Ref:** AACL 2026 long papers (`2026.aacl-long.200`).
- **What it does:** Drop-in GRPO modification with **asymmetric PPO clipping** (ε⁺ < ε⁻, tolerating larger downward than upward updates), an **asymmetric KL schedule** (β_pos < β_neg) that doubles as a free entropy regulator, and a **turn-weighted terminal-reward decomposition** generalising single-turn CoT to multi-turn rollouts.
- **Key numbers:** Qwen2.5-3B-Instruct / GSM8K: 74.8% → **84.3 ± 0.2** across 14 ablations; 7B: 85.3% → **93.6** with no hyper-parameter retuning. Reduces to GRPO exactly when n = 1.
- **Size / cost:** one policy; no extra memory.
- **Use in CRRGN:** the prescription agent, whose rollouts are multi-turn tool calls (memo §7).
- **Caveat:** single-turn text evidence only; no VLM test.

### R14 SPIRE
- **Ref:** EMNLP 2026 main (`2026.emnlp-main.1613`).
- **What it does:** Unifies partial rollouts, replay and asynchrony with **segment-wise prefix importance sampling** and a variance-aware Rényi-2 clip per segment; one code change (replace the per-token PPO clip), plus a 5-line online variance update.
- **Key numbers:** Best in **13 of 15** method-controlled cells at 1.5B and 7B. Llama-3.1-8B: **+4.9** on MATH-500 and **+5.2** on AIME-2024 over GRPO; gains largest where the off-policy fraction is largest. 6.8k GPU-hours on 8×H100.
- **Size / cost:** 1.5B and 7B; production rollout infra unchanged.
- **Use in CRRGN:** required if rollouts are replayed or come from a separate vLLM process — the normal setup on one GPU.
- **Caveat:** the clip is tuned for long CoTs; report length differs.

### R15 OWPO
- **Ref:** Yang et al., PMLR **v306**, 2026.
- **What it does:** Decouples optimisation **direction** (set by the verifier) from **magnitude** (set by the reference policy): accelerates alignment where the policy lags the reference, locks gains where it leads. Iterative reference updates create a "ratchet effect".
- **Key numbers:** Beats DAPO, OPD and MOPD; breaks the "fixed prior" bottleneck without an external reference model.
- **Size / cost:** one policy, no reference kept.
- **Use in CRRGN:** strong candidate for the second RL stage (after a learned-judge term is added).
- **Caveat:** brand-new, text-only, no replication yet.

### R16 DeepSeek-V3.2
- **Ref:** DeepSeek-AI technical report · arXiv **2512.02556** · MIT weights, no RL code.
- **What it does:** Four GRPO fixes — unbiased KL (K3 × `π_θ/π_old`), off-policy sequence masking, **Keep Routing** (replay inference-engine expert choices), **Keep Sampling Mask** (apply the rollout's top-p/top-k mask to `π_θ`). Notes that for maths a weak or absent KL penalty can be better.
- **Key numbers:** Post-training budget >10% of pretraining cost; >1,800 agentic environments, 85,000 prompts. No ablation numbers for the four fixes.
- **Size / cost:** ≈685B — only the recipe transfers.
- **Use in CRRGN:** the sampling mask and staleness masking by default; Keep Routing for the MoE arms (memo §5).
- **Caveat:** descriptive, from a 685B MoE at long context; on a dense 4B with one on-policy update per batch, masking may do nothing. Not checked whether TRL/verl/vLLM can return sampling masks and routing indices.

### R17 DeepSeek-R1
- **Ref:** DeepSeek-AI, *Nature* **645**, 633–638, 2025 · arXiv **2501.12948**.
- **What it does:** R1-Zero with GRPO and only rule-based accuracy + format rewards, no SFT; then R1 with SFT and two RL stages. The v2/Nature version adds hyper-parameters, cost, a reward-hacking case and a language-consistency ablation.
- **Key numbers:** R1-Zero LR 3e-6, KL 0.001, 16 samples/question, 32k→64k length. Cost 147K H800 GPU-hours total (R1-Zero 101K). **Reward hacking:** with a helpful reward model, reward rises while CodeForces falls (Suppl. B.5). Distilled 32B beats Qwen2.5-32B-Zero on all benchmarks.
- **Size / cost:** ≈684B; 64×8 H800.
- **Use in CRRGN:** three design rules — rule-based main reward plus an independent hacking monitor; expect any style term to cost accuracy; **distil before RL** (memo §5, §8).
- **Caveat:** ε = 10 and 64k lengths are not settings for short LoRA reports.

### R18 SFT forgets more than RL
- **Ref:** round-1 note F3.
- **What it does:** Compares forgetting after SFT and after GRPO at similar target gains.
- **Key numbers:** Llama-3.1-8B IFEval **−27.8** (SFT) vs **−3.4** (GRPO); Qwen-2.5-7B MMLU −14.6 vs −0.2. Regenerating SFT data each epoch shows mild-to-no forgetting. Protection comes from **on-policy data**, not the KL term.
- **Size / cost:** text models.
- **Use in CRRGN:** the retention strategy's foundation (memo §8).
- **Caveat:** no report-generation measurement.

### R19 CFA: a continual-learning defence that holds
- **Ref:** round-1 note F4.
- **What it does:** A Gauss–Newton generalisation of EWC applied during RL; measured with worst-k held-out drop.
- **Key numbers:** GRPO on medical VQA cut one held-out benchmark of a 2B VLM by **67.4%** (−36.0% with KL) while the suite average stayed flat; CFA held it to **−0.3%**. Across nine domain×scale cells CFA kept the worst drop between 0.1% and 9.1%, where every baseline lost ≥36% somewhere. Costs ≈**11%** extra time per step.
- **Size / cost:** +11% step time.
- **Use in CRRGN:** the retention intervention when any held-out drop exceeds ~10%.
- **Caveat:** unreplicated preprint; the 10% threshold is note F's inference.

### R20 Forward KL predicts forgetting
- **Ref:** round-1 note F2.
- **What it does:** Label-free monitor — forward KL between the tuned and base policy on the new task's inputs.
- **Key numbers:** R² **0.96** on a toy task, **0.71** for LLMs.
- **Size / cost:** free under LoRA (adapter off = the base).
- **Use in CRRGN:** the per-step forgetting monitor.
- **Caveat:** weaker for LLMs than the toy task; a monitor, not a guarantee.

### R21 StepRS-GRPO
- **Ref:** arXiv **2610.00661** v2, Oct 2026.
- **What it does:** For diffusion LLMs, varies the risk coefficient of the group-advantage transformation across denoising states; for binary rewards this is a prompt- and state-dependent rescaling of centred advantages.
- **Key numbers:** Improves pass@1 and pass@k coverage over centred GRPO while increasing answer diversity, across several dLLM backbones.
- **Size / cost:** same trainer.
- **Use in CRRGN:** no. Logged because "risk-sensitive group advantage" may become relevant if the writer moves to a diffusion decoder.
- **Caveat:** diffusion LMs only.

### R22 DeepSeek-V4
- **Ref:** arXiv **2606.19348**, 2026 · MIT weights, no training code.
- **What it does:** Post-training: per-domain specialists (SFT then GRPO), a **generative rubric judge where "the actor network natively functions as the GRM"**, and multi-teacher **on-policy distillation** to merge specialists, minimising `Σ_i w_i · KL(π_θ ‖ π_E_i)` on student trajectories.
- **Key numbers:** V4-Pro 1.6T total / 49B active; V4-Flash 284B / 13B; >32T pretraining tokens; at 1M context, 27% of V3.2's per-token FLOPs and 10% of its KV cache.
- **Size / cost:** not reproducible here; only the recipe.
- **Use in CRRGN:** the 0.8B distillation recipe and LoRA-specialist merging (memo §8, techniques/RL-2026).
- **Caveat:** a model that judges its own output can collude with itself — keep a frozen judge for monitoring.

### R23 DeepSeek-V4.1-Flash
- **Ref:** arXiv **2609.19969**, Sep 2026 · MIT weights.
- **What it does:** Multimodal MoE (552B, 16B active decoding) with cross-layer KV reuse and an FP4 cache; images pass a **3×3 pixel-unshuffle** that folds each neighbourhood into channels before the projector. Documents two async-RL problems: **length bias** (short rollouts finish first and dominate early batches) and **stale tokens** (fix: bound the off-policy ratio and mask stale tokens).
- **Key numbers:** Global KV cache 890 bytes/token, ≈1/4 of V4-Flash; 45T multimodal pretraining tokens.
- **Size / cost:** 552B backbone.
- **Use in CRRGN:** the pixel-unshuffle (9× fewer visual tokens, no new parameters — techniques/SMALL-MOE §4) and, if rollouts are asynchronous, keep them synchronous or drop early short returns.
- **Caveat:** infrastructure description, no ablations; a 9× token cut on chest X-ray is untested.

---

## D — Decoders

### D1 Qwen3.5 family
- **Ref:** model cards, 2026 · Apache-2.0 · no technical report.
- **What it does:** Hybrid decoder mixing **Gated DeltaNet** (constant-size recurrent state) with gated full-attention layers. Sizes 0.8B / 2B / 4B / 9B dense plus a 35B-A3B MoE. Qwen3.6-35B-A3B: 35.95B total, 3B active, 256 experts (8 routed + 1 shared).
- **Key numbers:** The 4B card reports MMMU 77.6, SLAKE 76.1, MedXpertQA-MM 42.9 — above Qwen3-VL-30B-A3B (68.8 on SLAKE). **Self-reported.**
- **Size / cost:** 4.66B dense for the 4B; 2.27B for the 2B.
- **Use in CRRGN:** the main writer.
- **Caveat:** no technical report; LoRA and RL tooling for Gated DeltaNet layers was not verified; feeding external visual embeddings into it is untested.

### D2 MedGemma 2 family
- **Ref:** model cards, Dec 2026.
- **What it does:** Medical VLMs on Gemma 4: a 4B (E4B) and a 26B MoE with 3.8B active.
- **Key numbers:** The 26B MoE beats its 4B on CheXpert macro-F1, **51.2 vs 48.8**; reports equal-or-better than the original in **68% normal / 49% abnormal**.
- **Size / cost:** 8.0B stored / 4.5B effective (E4B); 25.2B / 3.8B (26B-A4B); gated.
- **Use in CRRGN:** the escalation writer, and the E4B as a decoder ablation.
- **Caveat:** days old at the time of research; no report-generation metric on its card.

### D3 Gemma 4 E4B
- **Ref:** model release, 2026 · Apache-2.0.
- **What it does:** The open route to the MedGemma 2 architecture.
- **Key numbers:** MIMIC top-5 macro-F1 **74.2** vs **86.3** for MedGemma 2 4B — i.e. general weights lose 12 points to medical tuning on chest X-ray classification.
- **Size / cost:** ≈8B stored / 4.5B effective.
- **Use in CRRGN:** the "general model is not a substitute for a tuned one" control.
- **Caveat:** classification, not generation.

---

## M — MoE and parameter-efficient routing

### M1 DeepSeekMoE
- **Ref:** round-1 note D6.
- **What it does:** Fine-grained routed experts plus a **shared expert** that is always on, with loss-free load balancing.
- **Key numbers:** DeepSeekMoE 16B matches LLaMA2 7B at about **40%** of the compute.
- **Size / cost:** 16B / ~2.8B active.
- **Use in CRRGN:** the design pattern for the routed-LoRA ablation (frozen base as shared expert).
- **Caveat:** pretraining-time design; we borrow the routing pattern only.

### M2 MedLiT
- **Ref:** *Redefining lightweight vision models for healthcare AI*, PMC13267714, May 2026.
- **What it does:** Streamlined MoE with SwiGLU FFNs, grouped-query attention and depth-wise scaling; masked-autoencoding pretraining on ImageNet + MedMNIST, then fine-tuning on 12 MedMNIST 2D subsets.
- **Key numbers:** MedLiT-seed best AUC on 4 subsets and second-best on 2, beating models with **10–20×** more parameters; MedLiT-nano matches or beats ResNet-18 and AutoML baselines. Increasing **embedding size** helped more than increasing **expert count**.
- **Size / cost:** on the order of **2M parameters**.
- **Use in CRRGN:** the "small models for trivial tasks" evidence and the embedding-vs-experts lesson.
- **Caveat:** MedMNIST-scale classification; multi-label performance is a stated limitation.

### M3 MoE-style adapters (LoRAMoE, MixLoRA, HydraLoRA, MoLE)
- **Ref:** round-1 notes D-list and F-list.
- **What it does:** Route between several LoRA adapters instead of adding experts to the backbone.
- **Key numbers:** LoRAMoE kept world knowledge as SFT data grew; CoPre-MoE used shared-and-private experts for continual instruction tuning. **No RL evidence, and no VLM report-generation test.**
- **Size / cost:** k adapters of rank r.
- **Use in CRRGN:** the design space for the ablation; M6 supersedes it with an actual retention number.
- **Caveat:** SFT-era retention evidence only.

### M4 MoPET
- **Ref:** arXiv **2607.29462**, Aug 2026.
- **What it does:** Mixture of **parameter-efficient fine-tuned experts** — a learned router sends each input through a subset of a heterogeneous pool of LoRA and BOFT experts, with a dynamic minimum-size sampler and per-dataset heads for scale imbalance and disjoint label spaces. No modality labels at routing time.
- **Key numbers:** Across 12 medical datasets, PEFT beat full end-to-end updates; the mixture beat isolated per-domain adapters on four heterogeneous datasets; auxiliary datasets acted as a performance booster.
- **Size / cost:** adapter-sized, so 24 GB-friendly.
- **Use in CRRGN:** evidence that a learned router over PEFT experts is trainable at our budget.
- **Caveat:** classification only; no generation, no RL.

### M5 MoE-ViE
- **Ref:** ECCV 2026.
- **What it does:** Fine-grained MoE vision encoder with kernel optimisation and magnitude-aware loss-free load balancing.
- **Key numbers:** Largest model comparable to a SOTA dense encoder **1.7× larger** while running at **76% of its latency**; beats dense and prior MoE encoders at all scales.
- **Size / cost:** encoder-scale.
- **Use in CRRGN:** the only clean evidence that MoE buys efficiency at matched quality in vision.
- **Caveat:** natural images/video, not radiographs; pretraining-time architecture.

### M6 MedQwen / Sparse Spectral LoRA
- **Ref:** CVPR 2026.
- **What it does:** Initialises each routed expert from **non-overlapping SVD segments** of the pretrained weight, with residual compensation and scaling for stable expert specialisation and consistent routing under distribution shift.
- **Key numbers:** Across **23 medical datasets** (VQA, report generation, radiology classification, hallucination mitigation): approaches full fine-tuning on zero-shot classification with **339× fewer trainable parameters**; reduces sequential forgetting to **~5%** where strong baselines degrade by **>20–50%**.
- **Size / cost:** LoRA-scale.
- **Use in CRRGN:** the retention mechanism for claim C4 and hypothesis H8 (memo §3, §8).
- **Caveat:** the forgetting metric is classification-focused; report-generation retention is not separately reported.

### M7 Generalist vs specialist medical VLMs
- **Ref:** arXiv **2506.17337** v4, Mar 2026 · `ubc-tea/MedVLMBench`.
- **What it does:** First systematic paired comparison of generalist and specialist medical VLMs across imaging domains, in- and out-of-distribution.
- **Key numbers:** Specialists better off-the-shelf in-distribution, but "lightweight fine-tuning enabled generalist VLMs to match or exceed specialist performance across most ID tasks", with **stronger OOD generalisation**; specialists often degraded on transfer.
- **Size / cost:** benchmark study.
- **Use in CRRGN:** the justification for tuning a generalist Qwen3.5 rather than starting from a specialist.
- **Caveat:** benchmark coverage, not report generation.

---

## C — Conformal prediction

### C1 Conformal Alignment
- **Ref:** round-1 note G1.
- **What it does:** Conformal **selection**: an alignment predictor trained on design data, a threshold set on calibration data, certifying which generated outputs to trust with FDR control.
- **Key numbers:** Certifies generated MIMIC-CXR reports with realised FDR tight at target; "hundreds of reference data suffice". In the scoping review (C8): EFDR **0.234** at target 0.2 with power **0.604** on MIMIC-CXR.
- **Size / cost:** CPU once features are cached.
- **Use in CRRGN:** layer 3, the report gate (memo §6.1).
- **Caveat:** the definition of "aligned" decides what the guarantee means — see C8's ρ finding.

### C2 Cost-aware conformal deferral
- **Ref:** Kwon & Kim, *Scientific Reports* **16**, 10016, Feb 2026.
- **What it does:** Selective prediction for clinical triage: calibrated probabilities, split CP, a **Mondrian variant for group-conditional coverage**, an importance-weighted variant for shift, and a **single deferral threshold chosen to minimise expected clinical cost** on held-out calibration data.
- **Key numbers:** Early sepsis prediction — error on retained cases reduced by **49.6%** in-distribution and **46.7%** out-of-distribution; 8,401 accesses, 25 citations.
- **Size / cost:** CPU.
- **Use in CRRGN:** the escalation policy's operating point (memo §6.4), replacing a flat α with a cost matrix.
- **Caveat:** single-label binary outcome, not 14 co-occurring findings.

### C3 ConfGuide
- **Ref:** arXiv **2604.14980** v2, 2026.
- **What it does:** Finetuning-free pipeline: an ML model produces multi-label pathology predictions, **CRC selects a prediction set with a capped false-negative rate**, then a VLM generates arguments **for and against** each alternative decision, grounded in the risk-controlled set, for a physician to decide.
- **Key numbers:** Preliminary evaluation on multi-label chest X-ray pathology classification; the paper frames its contribution as the pipeline and the argument structure, not a metric win.
- **Size / cost:** inference only, no training.
- **Use in CRRGN:** the bridge between the report gate's prediction set and the prescription module's option list (memo §6.4, §7).
- **Caveat:** preliminary; the guidance quality is not quantitatively benchmarked in the excerpt read.

### C4 CAP: conformalized abstention policy
- **Ref:** Tayebati et al., PMLR **v304**, Apr 2026.
- **What it does:** Integrates CP with **deep RL** to learn a **per-instance** conformal risk level: the policy chooses point prediction, set prediction or full abstention, driven by downstream utility. Introduces **Policy-Calibrated Coverage** so the learned policy's empirical coverage reliably estimates true expected performance.
- **Key numbers:** Holds **90%** target coverage; hallucination-detection AUROC **+22.2%**; uncertainty-guided selective-generation AUARC **+21.2%**; calibration error reduced **>70%**; extends to free-form generation by learning an optimal risk level **per sub-claim**.
- **Size / cost:** one RL policy on top of a frozen model.
- **Use in CRRGN:** the closest prior art for "conformal inside RL". Our difference: per-finding guarantees from the worst-finding law, not one per-instance risk level (memo §6.4).
- **Caveat:** the guarantee is conditional on the learned α — hence their Policy-Calibrated Coverage; any adaptation of our own must report it.

### C5 StratCP
- **Ref:** Moon, Jin, Saleh, Gusev, Zitnik, medRxiv, Oct 2026 (DOI 10.64898/2026.02.23.26346927).
- **What it does:** Stratified conformal prediction that decides, **per patient**, whether a foundation-model prediction may directly guide care or the patient should be deferred, controlling FDR at a user-set level. Builds on conformal selection plus **selection-conditional conformal prediction**, and returns prediction sets **with coverage conditional on deferral**.
- **Key numbers:** Applied to retinal imaging, H&E whole-slide histopathology and longitudinal data (no single headline metric in the excerpt).
- **Size / cost:** CPU post-hoc.
- **Use in CRRGN:** the two-arm design of the triage gate, and the deferral-conditional coverage metric that our paper must report (memo §6.4, techniques/CONFORMAL §5).
- **Caveat:** preprint; single-label disease status per patient, not multi-label findings.

### C6 SCoRE: selective conformal risk control
- **Ref:** arXiv **2603.24704**, 2026.
- **What it does:** Selective CP with **e-values**, for **any** user-defined, bounded, continuously-valued risk, with two kinds of guarantee on the risk among the cases the system trusts; handles covariate shift with doubly robust calibration.
- **Key numbers:** General risk control framework; graded asymmetric risks supported.
- **Size / cost:** CPU.
- **Use in CRRGN:** the report gate when "acceptable" is graded and asymmetric (memo §6.4), and the second-hospital calibration.
- **Caveat:** needs a risk function the clinician agrees with; that is a study of its own.

### C7 IntroConformal
- **Ref:** EMNLP 2026 main (`2026.emnlp-main.2585`).
- **What it does:** Training-free conformal **factuality** control for large VLMs using introspective signals — **layer-wise semantic stability** and a **verification probability** — with CRC on response-level non-factual risk, no external verifier.
- **Key numbers:** `S_prob` discriminates factual from non-factual better than CLIP-based verification and generation-time confidence, giving **lower abstention at valid coverage**.
- **Size / cost:** one forward pass.
- **Use in CRRGN:** free features for the alignment predictor; a model-internal signal to compare against report-text-vs-band conflict (memo §6.4).
- **Caveat:** response-level, not finding-level.

### C8 Uncertainty-aware LLMs: a scoping review of conformal methods
- **Ref:** *Philosophical Transactions of the Royal Society A*, **384**(2327), 20260061, Aug 2026.
- **What it does:** Surveys conformalised selection methods for LLMs, tabulates FDR-controlling methods, and works through selection, deferral and abstention with an example.
- **Key numbers:** Conformal Alignment **EFDR 0.214** (mean over 2 LLMs × 2 datasets) and **0.234 on MIMIC-CXR**, power 0.890 / 0.604; COIN-CP EFDR **0.224**, power 0.844.
- **Size / cost:** survey.
- **Use in CRRGN:** the reference table for choosing a selection method, and the source of the like-for-like FDR numbers.
- **Caveat:** a review; the underlying numbers come from the primary papers.

---

## P — Prescription, decisions and agents

### P1 RadAgent
- **Ref:** arXiv **2604.15231** (v2), 2026.
- **What it does:** A **14B language agent** trained with **GRPO** to orchestrate ten chest-CT tools. It first calls a 3D VLM (CT-Chat) for a draft, then traverses a clinician-reviewed checklist item by item, verifying and refining until evidence suffices.
- **Key numbers:** Large accuracy gains over CT-Chat on internal and external benchmarks, significantly more robust under adversarial conditions; reaches **37.0%** on a faithfulness metric (unnormalised).
- **Size / cost:** 14B agent plus tool models.
- **Use in CRRGN:** the blueprint for "call the report generator first, then verify with other tools" (memo §7).
- **Caveat:** chest CT, 14B, needs a cluster; our version must run at ≤4B.

### P2 ACTOR
- **Ref:** EMNLP 2026 main (`2026.emnlp-main.2402`).
- **What it does:** Agentic CT reasoning where every intermediate state is a human-readable image matching PACS operations; builds **ActiveCTR-Bench** (7 tasks, 7,112 vision-verified items), synthesises **108K** multi-turn trajectories, and trains a **7B** model with SFT + GRPO.
- **Key numbers:** **73.2%** closed-ended accuracy, **44.2** LLM-J. Tool images provide task-critical evidence; RL increases measurement intensity. A radiologist collaboration study found **+11.0 LLM-J** and **−33% reading time**.
- **Size / cost:** 7B; 108K synthesised trajectories.
- **Use in CRRGN:** evidence that synthesised trajectories plus GRPO yield measurable workflow gains (reading time), which is the kind of outcome metric a prescription module needs.
- **Caveat:** CT, not radiography; the reading-time result is from a small study protocol.

### P3 LA-CDM: language agents for clinical decision making
- **Ref:** ICLR 2026.
- **What it does:** Two agents sharing LLM weights — a **hypothesis agent** trained by SFT for accurate hypotheses and by RL for uncertainty awareness, and a **decision agent** trained by RL for decision-making. Proves that an optimal policy under their reward design produces **perfectly calibrated confidence expressions**.
- **Key numbers:** Theoretical calibration result plus empirical clinical decision-making results (numbers not extracted).
- **Size / cost:** shared weights, two objectives.
- **Use in CRRGN:** the only paper found that **learns** calibrated confidence language rather than post-hoc calibrating it — the strongest precedent for the prescription module's abstention wording.
- **Caveat:** no numbers captured; read the tables.

### P4 MMedAgent-RL
- **Ref:** ICLR 2026.
- **What it does:** RL framework for multi-agent medical collaboration that mimics a clinical **triage-and-referral** system: GP → specialist(s) → GP, with **curriculum RL** (easy → medium → hard) and entropy regulation, training a primary model to handle noisy or conflicting specialist input.
- **Key numbers:** Strong performance across multiple medical VQA datasets; format and accuracy rewards (0/0.5 and 0/1).
- **Size / cost:** multi-agent; sizes not extracted.
- **Use in CRRGN:** the curriculum and the triage→referral structure, which is the prescription module's workflow in miniature.
- **Caveat:** VQA, not generation; "specialists" are simulated agents, not clinicians.

### P5 GPT-4o for automated follow-up determination
- **Ref:** *Scientific Reports*, Apr 2026 (`s41598-026-40317-9`).
- **What it does:** Zero-shot prompting of GPT-4o on radiology request forms to specify **the exact timeframe and imaging modality** for follow-up, against a reference standard, over 100 test cases across four subspecialties.
- **Key numbers:** 100-case test set; prompt refined over 10 development cycles on 4 cases with 5 repeats each for consistency.
- **Size / cost:** API inference.
- **Use in CRRGN:** the evaluation template for the prescription task (exact modality + timeframe), and the non-RL baseline.
- **Caveat:** the excerpt read does not give accuracy; read the results table before citing.

### P6 Guideline retrieval over ACR Appropriateness Criteria
- **Ref:** round-1 note H7.
- **What it does:** A fine-tuned ColBERT-style retriever over ACR Appropriateness Criteria, retrieve-then-select.
- **Key numbers:** recall@10 **93.9%**, exact-match clause selection **81%**.
- **Size / cost:** a small retriever.
- **Use in CRRGN:** the `lookup_guideline` tool; the 81% selection ceiling is why the module must abstain rather than guess.
- **Caveat:** US guideline corpus; other health systems need their own.

### P7 FDA CDS guidance, January 2026
- **Ref:** US FDA guidance on clinical decision support software, Jan 2026 · round-1 note H2.
- **What it does:** Sets the criteria under which clinician-facing advice software is **not** a medical device. Software that **analyses a medical image** fails the first criterion "whatever it outputs"; the non-device examples start from a radiologist's findings.
- **Key numbers:** not applicable — a regulatory document, not an experiment.
- **Size / cost:** not applicable.
- **Use in CRRGN:** the reason the prescription module's input is the **signed report text**, and the reason the paper must not call the full pipeline "non-device CDS" (memo §7).
- **Caveat:** US-only and non-binding; EU MDR Rule 11 classification is UNVERIFIED.

### P8 Follow-up recommendation detection
- **Ref:** round-1 note H5.
- **What it does:** Attention BiLSTM and GPT-4 baselines for detecting whether an impression contains a follow-up recommendation.
- **Key numbers:** BiLSTM **F1 0.979** on impressions; GPT-4 **0.969** on 2,000 MIMIC-CXR reports.
- **Size / cost:** tiny (BiLSTM) to API.
- **Use in CRRGN:** the "detect" sub-task of the prescription module, and its cheapest baseline.
- **Caveat:** retrieval of the labels is unconfirmed.

---

## Also checked, one line each

| ID | Paper | Why not kept |
|---|---|---|
| X1 | LUFFY (NeurIPS 2025) | Mixed-policy GRPO with off-policy traces; maths, needs a much stronger teacher. EditGRPO (S1) is its report-generation descendant |
| X2 | CHORD | SFT-as-auxiliary-loss inside RL; tested and beaten by AdaOPD (0.913 vs 0.931) on report distillation |
| X3 | HPT | Unified policy-gradient view; tested in GRASP as "HPT switch" (68.7 in-domain, but best OOD-all at 29.8) |
| X4 | SRFT | Single-stage SFT+RL with entropy weights; maths with long traces only |
| X5 | UFT | Unifies SFT and RFT with a sample-complexity proof; no numbers extracted |
| X6 | Prefix-RFT | RL from demonstration prefixes; maths only |
| X7 | PSFT | PPO-style clipped SFT; text maths only. Fallback for ASFT (S2) |
| X8 | TailSFT | Drops already-fitted sequences; 7B maths/code only |
| X9 | Quagmires in SFT–RL post-training | High SFT scores do not predict post-RL gains; used for checkpoint selection |
| X10 | The Synergy Dilemma of long-CoT SFT and RL | Two-stage, interleaved and merging all fail to add both benefits; a warning against assuming hybrids are additive |
| X11 | s1 / LIMO | ~1k curated examples elicit reasoning a 32B model already has; curation lesson only |
| X12 | Critique fine-tuning | Needs GPT-4o critiques; judge design out of scope |
| X13 | RAFT / rejection-sampling FT | Competitive with GRPO; the cheap baseline, equivalent to iterative SFT |
| X14 | Online iterative self-alignment for RRG (ACL 2025) | Self-generated data + multi-objective preference optimisation; covered by S1 and W15 |
| X15 | MInTRL / CBPO | Sparse judge interventions / one regression loss; no numbers extracted |
| X16 | DeepSeek-OCR and OCR 2 | Text-to-vision compression; reading order has no chest X-ray analogue. R23's pixel-unshuffle is simpler |
| X17 | DeepSeek mHC, Engram, NSA/DSA/CSA | Pretraining-time modules; cannot be added through LoRA |
| X18 | DeepSeek DSpark | Serving-speed only; drafters target Qwen3 |
| X19 | DeepSeek-Prover-V2 | Formal proofs |
| X20 | Janus-Pro | Unified understanding+generation; not report generation |
| X21 | AMFT | The arXiv comment says the authors withdrew it during a misconduct investigation. **Do not cite** |
| X22 | CLM / SCOPE-Gen (conformal sets of whole reports) | On MIMIC-CXR, CLM needed 9.59–9.91 of 10 candidates for 0.70 coverage and failed to calibrate in 45–52% of random splits |
| X23 | CONRep | The closest applied two-level system, but reports group differences rather than a controlled error rate |
| X24 | MoERad | The only MoE on ReXrank: 0.726, below a 0.2B dense model. The negative evidence behind H8 |
| X25 | Interp-Q | Gives a rare-class knob; used as a baseline for our clustered bands |

---

## Round 4 (2026-12-08): the seven axes the first three rounds missed

Added after the first draft was written, in response to "is the research done?". It was not.
New prefixes: **T** test-time compute and verifiers, **K** diffusion and non-autoregressive
decoders, **U** anatomy and grounding, **L** longitudinal, retrieval and agents,
**J** the RL frontier beyond GRPO variants, **Q** efficiency, **N** evaluation.

Total across all rounds: **115 logged entries**.

### T — Test-time compute and verifiers

### T1 SDR: set-distance rewards make the reward permutation-invariant
- **Ref:** *SDR: Set-Distance Rewards for Radiology Report Generation*, arXiv 2606.00440, 2026.
- **What it does:** Splits each report into sentences, embeds them with a frozen sentence transformer, and uses **set-to-set distance** between generated and reference embedding sets as a continuous, permutation-invariant GRPO reward. Two datasets; Qwen3-VL-2B/4B and Gemma3-4B.
- **Key numbers:** vs SFT and vs exact-match GRPO, average **relative** gains of **+6.80% BERTScore, +7.82% RadGraph F1, +4.45% CheXbert F1**. The same distance does test-time best-of-N: **+16.4% BERTScore** over random selection on their models and on Mistral-Small, Gemini-2.5-Flash-Lite and GPT-4o-mini. Used as a streaming signal, pruning low-scoring candidates mid-generation cuts generated tokens by **>50%** with quality preserved.
- **Size / cost:** no extra parameters; one frozen embedder; two forward passes per comparison.
- **Use in CRRGN:** this is the paper behind round-1 note A7, now with an ID and numbers. It **replaces the token-F1 term** in the reward with a set distance, and supplies mid-generation pruning as the cheap form of test-time scaling (memo §5, §10).
- **Caveat:** distances to a bank of training reports reward *typicality* as well as correctness; a report can be close to the reference set and wrong in the same way the corpus is wrong.

### T2 CCS: clinical consensus beats text-similarity for best-of-N
- **Ref:** *CCS: Clinical Consensus Selection for Radiology Report Generation*, arXiv 2605.30131, 2026.
- **What it does:** Decoder-agnostic inference-time selection. Samples a rollout pool, scores every candidate by its **mean consensus with the rest of the pool** under a radiology-adapted multimodal embedder (Qwen3-VL-Embed), and returns the winner.
- **Key numbers:** beats single-path decoding and generic best-of-N across **three datasets** and several radiology MLLMs, with the clearest gains on **clinical** metrics. The image-grounded utility is shown to be a selection axis **distinct from textual consensus**.
- **Size / cost:** N generations per study plus N² embedding comparisons (or N against a summary); no training.
- **Use in CRRGN:** the inference-time selector for the study gate's "confident" branch (memo §6.3). No trained verifier needed.
- **Caveat:** consensus is not correctness — a pool that is confidently wrong agrees with itself. Report selection accuracy against an oracle top-1.

### T3 Transition-aware best-of-N: longitudinal selection with no training
- **Ref:** *Transition-Aware best-of-N sampling for Longitudinal Chest X-ray Reports*, arXiv 2606.28393, 2026.
- **What it does:** First training-free longitudinal best-of-N. Each report becomes an unordered sentence set; each (prior, current) pair is reduced to a **directional vector** via four set-to-set distances (mean-shift, novelty residual, directed-Hausdorff anchor, cost-weighted optimal transport); candidates are scored by cosine distance to a cached bank of ground-truth transition vectors (min or kNN).
- **Key numbers:** beats random selection across the board on a multi-visit AP/PA cohort, three prompts, three generators; **largest relative gains on the Impression section** — the section where change is stated.
- **Size / cost:** no training; a cached bank of transition vectors.
- **Use in CRRGN:** the selection rule whenever a prior exists. Pairs with the prior-aware arm (memo §2, L1).
- **Caveat:** multi-visit AP/PA cohort; the transition bank is MIMIC-specific.

### T4 The oracle best-of-N ceiling
- **Ref:** *Best-of-N Verification for Radiology Report Generation*, MSc/FA thesis, University of Stuttgart, 12 Aug 2026.
- **What it does:** Quantifies the **oracle** best-of-N upper bound on LLaVA-Rad candidate pools using CheXbert clinical efficacy and RadEval, then builds a verifier mapping N candidates to one report.
- **Key numbers:** the thesis's stated premise is that best-of-N quality is bounded by the **verifier, not the generator**; oracle ceiling computed per pool size.
- **Size / cost:** a fixed candidate pool, freely subsampleable to any N.
- **Use in CRRGN:** the number to quote when justifying verifier work rather than more decoding. Also the cheapest possible baseline to report.
- **Caveat:** a thesis, not peer-reviewed; LLaVA-Rad pools only.

### T5 FlexiVe / Solve-Detect-Verify: a small verifier is enough
- **Ref:** *Solve-Detect-Verify: Inference-Time Scaling with Flexible Generative Verifier*, ACL 2026 long, aclanthology 2026.acl-long.2190.
- **What it does:** Trains a generative verifier that flexibly judges partial solutions; at inference, a likelihood probe detects when a solution is complete (curbing overthinking) and the verifier gives targeted correction.
- **Key numbers:** new open-source SOTA on **ProcessBench**, beating GenPRM-32B with **~2.3× fewer TFLOPS and 15× less training data**. Full pipeline reaches **83.3% on AIME 2024** with significantly fewer tokens.
- **Size / cost:** small verifier, cheap inference.
- **Use in CRRGN:** justifies a **≤1B verifier** for the reward firewall and for test-time selection (memo §5, §6.3).
- **Caveat:** maths; the "completeness probe" has no direct report analogue.

### T6 SMK-RRG: self-critique as a no-training baseline
- **Ref:** Allaberdiev et al., *Radiology Report Generation via Self-Critical Multisource Knowledge Reasoning with LLMs*, **IET Software**, 2026.
- **What it does:** Self-critical thought prompting: multi-stage candidate generation → LLM self-critique → CheXbert-guided clinical selection, with structured clinical knowledge and pathology-aware visual evidence in the prompt.
- **Key numbers:** reported improvements in accuracy, interpretability and clinical consistency over baselines on public CXR benchmarks.
- **Size / cost:** several LLM calls per study.
- **Use in CRRGN:** the prompt-only baseline that any RL improvement must beat (memo §10 ablation ladder).
- **Caveat:** no gradient; cost per study is high; numbers are not on ReXrank splits.

### K — Diffusion and non-autoregressive decoders

### K1 DRRG: a discrete diffusion decoder beats autoregressive ones while smaller
- **Ref:** *DRRG: A Discrete Diffusion Framework for Radiology Report Generation*, arXiv 2608.24105, 2026.
- **What it does:** Formulates RRG as iterative **masked-token denoising** with a diffusion LLM; adds a clinical-entities-aware complementary mask (better supervision coverage of clinically important tokens) and a concept-conditioning module injecting image-derived concepts.
- **Key numbers:** MIMIC-CXR **BLEU-4 0.210, CheXpert-F1 0.549, RadGraph-F1 0.281, GREEN 0.360, RaTEScore 0.604** — beating compared methods on most metrics **despite a substantially smaller LLM decoder**. Also run on CheXpert Plus.
- **Size / cost:** many denoising steps unless distilled; smaller decoder than AR baselines.
- **Use in CRRGN:** the strongest evidence that **decoder family, not parameter count, is the lever**. Add as an arm of the R4 decoder ablation (memo §3, §9).
- **Caveat:** green 0.360 while Green is precision-degenerate (see N3); RL on discrete diffusion LMs is very young (round-2 note: StepRS-GRPO is diffusion-only and untested here).

### K2 ECHO: one-step block diffusion, 8× faster
- **Ref:** *ECHO: Efficient Chest X-ray Report Generation with One-step Block Diffusion*, arXiv 2604.09450, ECCV 2026; code `github.com/midea-ai/ECHO`.
- **What it does:** Converts a pretrained autoregressive model into a **one-step-per-block** decoder. *Direct Conditional Distillation* builds non-factorized supervision from on-policy teacher trajectories to beat the mean-field bias of token-factorized denoisers; *Response-Asymmetric Diffusion* cuts training FLOPs.
- **Key numbers:** **RaTE +64.33%, SemScore +60.58%**, up to **8× inference speedup** (390% in the paper's own phrasing) with negligible clinical-accuracy loss; **training FLOPs −72.3%** (~3.61× faster training). Bilingual EN/ZH.
- **Size / cost:** one decoding step per block; fused block KV cache.
- **Use in CRRGN:** the latency answer if the conformal loop makes N-sample inference expensive — one-step blocks make a 4-sample pool affordable (memo §3, §9).
- **Caveat:** the headline gains are on RaTE/SemScore, not GREEN; a +64% single-group claim needs replication.

### K3 SEDRRG: discrete diffusion with evidence gating
- **Ref:** *Structured evidence-guided discrete diffusion for image-conditioned radiology report generation*, **Scientific Reports**, 2026 (s41598-026-60948-2).
- **What it does:** Full-sequence denoising conditioned on Swin-V2 global + patch evidence, with **denoising-time global-local gating** and multi-factor structured supervision (medical token/phrase cues, image-text alignment, section organisation).
- **Key numbers:** motivated by two failures it targets — AR error propagation of early entity/negation/anatomy errors, and language-prior reliance under weak visual evidence.
- **Size / cost:** iterative denoising.
- **Use in CRRGN:** shows the *same* failure modes RL fights (early-token lock-in, language prior) can be attacked at the decoder; useful in related work.
- **Caveat:** limited baselines; no public comparison on ReXrank.

### K4 DiffusionGemma-26B: any-order infill is the drafting affordance
- **Ref:** *Discrete Diffusion Language Models for Interactive Radiology Report Drafting*, arXiv 2607.01436, 2026.
- **What it does:** Adapts a **mixture-of-experts diffusion LM** (DiffusionGemma-26B, 3.8B active) with LoRA and compares it to its same-size AR sibling (Gemma-4-26B) under an identical recipe on medical VQA.
- **Key numbers:** diffusion matches or exceeds AR on **all** benchmarks (SLAKE 0.700→**0.863** fine-tuned vs AR 0.817; VQA-RAD 0.649 vs 0.649; VQA-Med 0.666 vs 0.631); decoding **3.5–4.4× faster**; the fine-tuned 3.8B-active model is competitive with frontier VLMs.
- **Size / cost:** 26B total / 3.8B active — an MoE diffusion model.
- **Use in CRRGN:** the technical basis for the **interactive drafting** mode of the report tool: fill or rewrite one region/section without regenerating the report (memo §7). Also a datapoint that MoE + diffusion coexist.
- **Caveat:** VQA, not RRG; scored by an LLM judge (Claude Sonnet 4.6), so verbosity effects are only partly controlled.

### K5 RoentMod: synthetic edits as a shortcut test
- **Ref:** *RoentMod: a synthetic chest X-ray modification model to identify and correct image interpretation model shortcuts*, **npj Digital Medicine**, 2026 (s41746-026-02497-6).
- **What it does:** Text-guided CXR editing (Stable Diffusion image encoder + CLIP text encoder + RoentGen denoising U-Net) that changes a named attribute while preserving patient identity; used to test whether interpretation models rely on off-target pathology as a shortcut, and whether training on edited images removes it.
- **Key numbers:** identifies genuine off-target shortcuts and improves interpretation performance when edited images are added to training.
- **Size / cost:** an image-to-image diffusion model; runs offline.
- **Use in CRRGN:** the **shortcut stress test** for the encoder: perturb an off-target region and require the report to be unchanged. Cheaper and more targeted than a subgroup audit alone.
- **Caveat:** image-space synthetic edits can introduce their own artefacts; validate edits with a radiologist subset.

### U — Anatomy and grounding

### U1 Grounding genuinely helps, and noisy grounding still helps
- **Ref:** *Does Grounding Improve Radiology Report Generation? An Empirical Study on PadChest-GR*, PMLR v315, 2026.
- **What it does:** ViT encoder + GPT-2 decoder + lightweight bridge; grounding introduced through **bounding boxes of anatomical regions and pathologies**; also defines a region-to-text task.
- **Key numbers:** grounding substantially improves BLEU, ROUGE-L, CIDEr, BERTScore, **CheXbert F1 and RadGraph F1**; the full-image-plus-grounding-mask configuration is strongest across all six; partial or **noisy grounding yields consistent benefits**.
- **Size / cost:** box annotations at training time only; PadChest-GR is 4,555 studies (7,037 positive and 3,422 negative finding sentences, each positive sentence linked to reviewed boxes).
- **Use in CRRGN:** the cheapest quality lever I had omitted — grounding as an **auxiliary task** during SFT (memo §4), and the reason the notation should keep "absence" sentences, not just positive findings.
- **Caveat:** PadChest-GR is Spanish/English and small; GPT-2 decoder, so the gains may not transfer to a 2–4B writer.

### U2 CURE: curriculum over grounded tasks cuts hallucination with no extra data
- **Ref:** Messina et al., *CURE: Curriculum-guided Multi-task Training for Reliable Anatomy Grounded Report Generation*, **CVPR 2026**.
- **What it does:** Error-aware curriculum learning over three tasks — phrase grounding, grounded report generation, anatomy-grounded report generation — dynamically resampling toward harder examples.
- **Key numbers:** **+0.35 IoU** grounding accuracy, **+0.192 CXRFEScore**, **−18.6% hallucination**, with **no additional data**. Code and weights released.
- **Size / cost:** curriculum bookkeeping only.
- **Use in CRRGN:** the *training schedule* for the SFT phase: order grounded tasks by model performance rather than hand-tuning a mixture (memo §4). Also a second, independent hallucination-reduction mechanism to compare against a reward term.
- **Caveat:** CXRFEScore is not a standard metric; the −18.6% is on their own hallucination definition.

### U3 AnatomiX: anatomy first, then language
- **Ref:** *AnatomiX, an Anatomy-Aware Grounded Multimodal LLM for Chest X-Ray Interpretation*, arXiv 2601.03191, 2026.
- **What it does:** Two-stage: identify anatomical structures and extract their features, then hand those to an LLM for phrase grounding, report generation, VQA and image understanding; multitask across VinDr-Instruct, MS-CXR, an anatomy-grounding set and MIMIC-CXR.
- **Key numbers:** argues existing grounding fails to establish *true anatomical correspondence*; evaluated on grounded diagnosis, grounded captioning, anatomy grounding and full report generation.
- **Size / cost:** an MLLM plus an anatomy detection stage.
- **Use in CRRGN:** supports making anatomy an explicit intermediate rather than an attention side-effect (memo §2).
- **Caveat:** no RL; parameter count and ReXrank numbers not established from the excerpt.

### U4 H²-MRG: co-occurrence as a structured prior, not just a grouping
- **Ref:** *H²-MRG: Hierarchical Heterogeneous Graph-Based Medical Report Generation with Fine-Grained Disease-Specific Modeling*, EMNLP 2026 findings, aclanthology 2026.findings-emnlp.2374.
- **What it does:** A heterogeneous graph over anatomical and disease nodes with an **H²-GAT** modelling spatial, diagnostic and co-occurrence relations; anatomy-level contrastive sampling to fix CLIP-style false negatives at patch-sentence level.
- **Key numbers:** SOTA on both NLG and CE metrics on MIMIC-CXR and IU-Xray.
- **Size / cost:** requires an anatomy detector.
- **Use in CRRGN:** the graph view of the clustered conformal bands — finding co-occurrence is a *model*, and its false-negative problem (a true pair never sampled as negative) is the same problem the contrastive loss has.
- **Caveat:** depends on an external anatomy detector; the graph must be rebuilt per dataset.

### U5 MMRad-22K: which evidence format actually helps
- **Ref:** *MMRad-22K: A Structured Multimodal Evidence Dataset for Chest X-ray Report Generation*, EMNLP 2026 findings, aclangthology 2026.findings-emnlp.1618.
- **What it does:** 22K studies with intermediate evidence; a **pilot oracle-trace analysis** giving the model the same region as (1) an image crop, (2) a textual observation, (3) text + bbox coordinates, (4) both text and crop.
- **Key numbers:** the point is the *comparison* of formats — intermediate supervision helps, but which format is not interchangeable.
- **Size / cost:** a dataset plus four conditioning modes.
- **Use in CRRGN:** settles a design question I left open (memo §4): feed text+bbox rather than designing a new module, and cite this instead of guessing.
- **Caveat:** pilot-scale oracle analysis; "oracle trace" is not available at inference.

### U6 RadSCR: verify regions, not tokens
- **Ref:** Yan et al., *Learning Self-Critiquing Mechanisms for Region-Guided Chest X-ray Report Generation*, **ICLR 2026**.
- **What it does:** Constructs visual proposals for hypothesised abnormalities, **self-critiques** them so that a finding is only reported if it can be grounded, then retrieves to generate.
- **Key numbers:** outperforms SOTA RRG methods on clinical accuracy and on localisation reliability.
- **Size / cost:** relies on trained detectors/proposers (TDIL, HAAL, Swin+MLP).
- **Use in CRRGN:** the region-level alternative to the token-level reward firewall: a finding enters the report only after passing a region check. This is a *structural* guarantee where my conformal gate is statistical.
- **Caveat:** cascading detector errors; no conformal coverage claim.

### U7 TRACE: change detection only emerges when temporal and grounding are learned together
- **Ref:** *TRACE: Temporal Radiology with Anatomical Change Explanation for Grounded X-Ray Report Generation*, Springer LNCS, 2026; code `github.com/UTSA-VIRLab/TRACE`.
- **What it does:** First model to jointly do temporal comparison, change classification (worsened/improved/stable) and spatial localisation for each finding, given prior + current.
- **Key numbers:** **>90% grounding accuracy**; ablation finds an emergent effect — change detection arises **only** when temporal comparison and grounding are trained jointly; neither alone enables meaningful change detection.
- **Size / cost:** prior + current pairs; box supervision.
- **Use in CRRGN:** the strongest argument to pair the prior branch with grounding rather than adding either alone (memo §2), and a warning that a change head trained without boxes may be inert.
- **Caveat:** conference chapter with a small cohort; "emergent" is from one ablation.

### L — Longitudinal, retrieval and agents

### L1 CXRMate-2: the closest published competitor
- **Ref:** *CXRMate-2: Structured Multimodal Temporal Embeddings and Tractable Reinforcement Learning for Clinically Acceptable Chest X-ray Radiology Report Generation*, arXiv 2604.18967, 2026.
- **What it does:** Structured multimodal temporal embeddings plus high-resolution visual feature compression so that GRPO becomes **tractable** on visual + textual + temporal context; reward is semantic alignment with the radiologist report.
- **Key numbers:** on MIMIC-CXR, **+11.2% GREEN and +24.4% RadGraph-XL** vs MedGemma 1.5 (4B); significant gains on MIMIC-CXR, CheXpert Plus and ReXgradient; **blinded, randomised qualitative retrospective evaluation against radiologist reporting**.
- **Size / cost:** a small model (the CXRMate line is ~0.2B) with priors and a compressed visual stream.
- **Use in CRRGN:** **the paper CRRGN must be positioned against.** It already combines small model + priors + GRPO, which is three quarters of my story. What remains genuinely mine: the conformal gate with a stated error budget, the reward firewall, and the ablation that isolates each. The memo's related-work section must say this plainly, and §10's ladder must benchmark against it.
- **Caveat:** its reward is semantic alignment only — no calibrated error rate, no abstention; the radiologist evaluation is qualitative.

### L2 CPVB-RG: an 82M decoder competing with 7–8B
- **Ref:** *CPVB-RG: Cross-Prior Visual Bridging for Prior-Aware Chest X-Ray Report Generation*, arXiv 2610.28289, 2026.
- **What it does:** Cross-Prior Visual Bridge with *Progression-Guided Focus Attention* (contrast progression-difference attention against shared-spatial attention) plus two cross-attention units connecting longitudinal evidence to clinical semantics.
- **Key numbers (F1RadGraph / VLScore):** CPVB-RG **0.2847 / 0.6692** at **82M** decoder params vs PriorRG 0.2757/0.6110 (82M), CheXagent 0.2530/0.6724 (2.7B), UniRG-CXR 0.3040/0.6747 (8B), MAIRA-2 0.2647/0.6508 (7B).
- **Size / cost:** 82M decoder.
- **Use in CRRGN:** the size argument for a prior-aware small model — it matches 7B models on RadGraph at ~1% of the parameters. Supports the paper's "smaller" claim with an external datapoint.
- **Caveat:** 82M is the *decoder*, not the total; RadGraph-favouring architectures look better on RadGraph.

### L3 STRIVE: ordered progression states, and task interference
- **Ref:** *STRIVE: Multi-Agent Structured Temporal Reasoning with Integrated Verification for Longitudinal Radiology Report Generation*, arXiv 2608.24237, 2026.
- **What it does:** Decomposes longitudinal reporting into specialised agents (diagnosis, attribute estimation, temporal comparison, language generation) with integrated verification; models progression as **ordered states** so a missed change and a direction reversal are not scored equally.
- **Key numbers:** argues joint implicit modelling causes task interference and destroys evidence traceability; ordering-aware labels fix the "missed change = reversal" error.
- **Size / cost:** multi-agent; several model calls per study.
- **Use in CRRGN:** two design changes — **ordered** change labels (worse/stable/better as an ordinal, not a binary) and explicit task decomposition to prevent interference in the shared encoder (memo §2, §7).
- **Caveat:** multi-agent cost; no conformal or calibrated component.

### L4 STAR3: retrieval conditioned on indication and interval change
- **Ref:** *Spatio-Temporal and Clinical Conditioning for Fine-Grained Radiology Report Retrieval*, arXiv 2607.02024, 2026.
- **What it does:** Object detector identifies anatomical regions; retrieves relevant report sentences conditioned on **current clinical indication and the change between prior and current**.
- **Key numbers:** outperforms current retrieval-based methods on retrieval, NLP and clinical metrics on MIMIC-CXR.
- **Size / cost:** detector + retriever; no decoder training.
- **Use in CRRGN:** the retrieval baseline that must be in the ladder — if retrieval alone matches generation, the RL is not paying for itself.
- **Caveat:** MIMIC only.

### L5 RAG in radiology: 45 studies, no guarantees
- **Ref:** *Retrieval-Augmented Generation in Radiology: A Scoping Review of Architectures, Imaging Applications, and Directions for Equitable Deployment*, **J Imaging Informatics in Medicine**, 2026.
- **What it does:** Systematic search (PubMed, Embase, Scopus, IEEE Xplore, arXiv) → 45 RAG studies in radiology; RAG most commonly applied to **report generation and QA**; dense retrieval predominates.
- **Key numbers:** 45 studies; no study provides a coverage or error-rate guarantee — the review's own gap statement.
- **Size / cost:** —
- **Use in CRRGN:** the citation for "RAG is the standard hallucination mitigation" and for the gap the conformal gate fills.
- **Caveat:** scoping review, no pooled effects.

### L6 Agentic QA: a real deployment number
- **Ref:** *Multi-agent AI system for radiology report structuring and quality assurance with independent radiologist evaluation*, **Frontiers in Radiology**, 2026; plus *A Multimodal Multi-agent Framework for Radiology Report Generation*, Springer, 2026.
- **What it does:** Locally deployed multi-agent system structuring reports into anatomical sections and flagging Findings↔Impression mismatches, gender–anatomy conflicts and undocumented critical findings; 638 CT reports from 15 radiologists.
- **Key numbers:** 22,270 sentences structured; **90 reports (14.1%) flagged**, mostly section mismatches (12.5%); on a 45-report enriched subset both radiologists agreed **31 (69%) correctly restructured**, 3 (7%) incorrect, 11 (24%) disagreed.
- **Size / cost:** regex + local LLMs; runs on-premises.
- **Use in CRRGN:** the deployment-side evidence that **section-consistency checking catches ~12% of reports** — an argument for the audit trail the paper proposes (memo §11), and an inter-rater-agreement number to expect.
- **Caveat:** CT, and agreement of 69% is a warning about how noisy "report quality" labels are.

### J — The RL frontier beyond GRPO variants

### J1 RS-GRPO: risk-seeking exploration, and the risk-averse mirror
- **Ref:** *Risk-Sensitive RL for Alleviating Exploration Collapse*, **ICLR 2026**.
- **What it does:** Replaces the mean-reward advantage with an objective interpolating between **mean and maximum** reward — a drop-in change to the advantage computation.
- **Key numbers:** improves **pass@k** on six maths benchmarks across five–six LLMs while maintaining or improving pass@1. The paper's motivating figure: from a sharply peaked policy concentrated on suboptimal rewards, standard RL **collapses further** and fails to reach the optimum; risk-sensitive RL converges.
- **Size / cost:** a few lines of code; no extra model.
- **Use in CRRGN:** **directly targets the collapse-to-normal-report failure mode** that GRPO's own mean produces on a reward where 68% of reports are normal. And the interpolator run toward the **minimum (or a CVaR tail)** is a risk-*averse* variant: optimise the worst reward term instead of the average, which is what clinical safety wants. Two-sided risk control on reward aggregation, cheap to implement, not done in RRG.
- **Caveat:** maths only; pass@k has no direct report analogue — use distinct-finding coverage at k samples as the surrogate.

### J2 DEPO: 20% of the data matches the full set
- **Ref:** Tang et al., *Towards High Data Efficiency in Reinforcement Learning with Verifiable Reward*, **ICLR 2026**.
- **What it does:** Data-Efficient Policy Optimization — coordinated **offline and online data selection** for RLVR.
- **Key numbers:** using only **20% of the data**, DEPO matches full-dataset training; beats Random and LearnAlign at every sampling ratio.
- **Size / cost:** selection overhead only.
- **Use in CRRGN:** the budget saver for a 24 GB single-GPU plan: spend compute on a selected subset per round rather than a full epoch (memo §5, §12 M3–M4).
- **Caveat:** the selection signal is built for a binary verifiable reward; it must be rebuilt for a 7-term composite (use per-term variance, not correctness).

### J3 MRACL: curriculum for multi-objective RL
- **Ref:** *MRACL: Multi-Reward Space Guided Adaptive Curriculum Reinforcement Learning for LLMs*, **AAAI 2026**.
- **What it does:** Builds a multi-dimensional reward space by offline inference to profile each sample, then prioritises samples by capability distance, optimisation direction and historical evolution; algorithm-agnostic; the reward space is re-estimated each iteration.
- **Key numbers:** **1.62× faster convergence** than the best curriculum method and **2.55× faster** than non-curriculum; better win rate and rule-based score.
- **Size / cost:** an offline profiling pass plus per-iteration scoring.
- **Use in CRRGN:** exactly the multi-objective setting of the 7-term reward — sample by *which reward dimension* the model is failing, not by overall score (memo §5).
- **Caveat:** alignment tasks; profiling cost grows with sample count.

### J4 PAC: allocating rollouts between report RL and prescription RL
- **Ref:** *PAC: Progress-Augmented Advantage Curriculum for Multi-Task Reinforcement Learning of LLMs*, EMNLP 2026 main, aclanthology 2026.emnlp-main.1127.
- **What it does:** Task-level curriculum combining *advantage-derived learnability* with *recent reward gains*, allocated by a Bayesian Thompson-sampling controller during GRPO.
- **Key numbers:** matching validation scores with **fewer rollout steps**, and higher final averages than random and advantage-only curricula, in both multi-level and multi-domain settings. Key insight: update magnitude alone misallocates budget to tasks with large but **ineffective** updates.
- **Size / cost:** per-task reward tracking.
- **Use in CRRGN:** the controller for splitting a fixed rollout budget across report generation, prescription and consistency sub-tasks (memo §5, §7).
- **Caveat:** needs several tasks to be worth it; two tasks may be too few.

### J5 HiPER: hierarchical plan-execute for the agent
- **Ref:** *HiPER: Hierarchical Plan–Execute RL for Multi-Turn LLM Agents*, PMLR v306, 2026.
- **What it does:** Jointly models high-level subgoal planning and low-level execution with **Hierarchical Advantage Estimation** (two-timescale policy gradient) and explicit subgoal-switch decisions.
- **Key numbers:** reduces variance relative to flat advantage estimation and improves long-horizon, sparse-reward learning on agent benchmarks.
- **Size / cost:** one backbone, two advantage scales.
- **Use in CRRGN:** the prescription agent's structure — subgoals are *identify finding → retrieve clause → choose option → state interval or abstain*, and the sparse reward is the rule checker at the end (memo §7).
- **Caveat:** agent benchmarks, not radiology; subgoal labelling is manual.

### J6 STEP-HRL: offline, step-level RL for expensive rollouts
- **Ref:** *Hierarchical Reinforcement Learning with Augmented Step-Level Transitions for LLM Agents*, ACL 2026 long, aclanthology 2026.acl-long.318.
- **What it does:** Behaviour cloning on demonstrations, then **step-level offline RL**, with a local progress module so the policy conditions on single-step transitions rather than full history; high/low-level policies share a backbone with separate value networks.
- **Key numbers:** improves performance and generalisation on ScienceWorld and ALFWorld.
- **Size / cost:** parameter-efficient two-stage pipeline.
- **Use in CRRGN:** offline RL for the prescription module, where each rollout may need a clinician to score it — learn from logged decisions instead (memo §7).
- **Caveat:** needs demonstrations; offline RL is prone to distribution shift on unseen findings.

### J7 TOOL-CURE: screen out dirty samples instead of trusting them
- **Ref:** *TOOL-CURE: Tool Selection via Curriculum-Enhanced RL with Sample Screening for LLMs*, **WSDM 2026**.
- **What it does:** Proficiency-Scaled Curriculum (easy→hard) plus **Online Policy Guarding via Sample Screening**, which continuously assesses rollout quality and masks dirty samples before they produce gradients.
- **Key numbers:** addresses GRPO's instability from conflicting reward signals and learning from weak signals.
- **Size / cost:** a screening pass per batch.
- **Use in CRRGN:** the mechanism for the **reward-noise** problem: when CheXbert and the report disagree, or the labeler is unreliable on a finding, mask the sample rather than let it push the policy (memo §5 firewall).
- **Caveat:** tool selection; the "dirty" definition is task-specific.

### J8 Two maps of the field
- **Ref:** *A Survey of Reinforcement Learning for LLMs under Data Scarcity*, ACL 2026 long, aclangthology 2026.acl-long.1045; *Modularized Reinforcement Learning on LLMs: From MDP Creation to Exploration and Learning*, arXiv 2606.21943, 2026.
- **What they do:** Taxonomy of data pruning (offline/online/fine-grained), curriculum (data sampling, starting state, reward signal) and exploration; the second maps MDP construction → exploration → learning.
- **Key numbers:** curriculum table (E2H, Re-Schedule, DARS, R³, MARGE, FR3E, DELTA-Code, SRL) with the mechanism of each.
- **Size / cost:** —
- **Use in CRRGN:** cite instead of re-deriving; pick one curriculum mechanism (J3 or J4) and one starting-state trick, not five.
- **Caveat:** surveys; the RL-for-RRG slot is nearly empty in both, which is itself the gap this paper fills.

### J9 RadHiera: severity-aware, section-hierarchical reward
- **Ref:** *RadHiera: Semantic Hierarchical Reinforcement Learning for Medical Report Generation*, arXiv 2511.10065.
- **What it does:** Base reward = linguistic quality + medical factuality; then a **severity-aware Impression reward** weighting errors on critical conditions (e.g. pneumothorax) above lexical deviations; then **cross-section consistency** via expert-model label sets with **subset constraints** and hallucination penalties.
- **Key numbers:** improves diagnostic accuracy and inter-section consistency on three public CXR benchmarks; transfers to ultrasound.
- **Size / cost:** a frozen classifier for labels; no extra parameters in the writer.
- **Use in CRRGN:** two upgrades to my reward table — **severity weights** per finding (I weight all findings equally) and **Findings ⊂ Impression as a set constraint** rather than a soft consistency term (memo §5).
- **Caveat:** severity weights are hand-set and unaudited; "critical" differs by guideline.

### J10 Self-consistent RL: narrative↔conclusion agreement as a reward
- **Ref:** *Aligning Findings with Diagnosis: A Self-Consistent Reinforcement Learning Framework for Trustworthy Radiology Reporting*, arXiv 2601.03321, 2026.
- **What it does:** Five-term composite reward; the core term is a "Self-Check" **Clinical F1 Score** between the CheXbert labels of the generated narrative and of the generated conclusion, enforcing internal consistency.
- **Key numbers:** motivated by SFT failing to bind text to visual evidence and by existing RL being either too costly or too weakly exploring; reports improved clinical accuracy and format compliance.
- **Size / cost:** one extra labeler pass per rollout.
- **Use in CRRGN:** independent evidence that findings↔impression consistency is *trainable*, and a direct baseline for my consistency term. Note it is a **label-level** check (CheXbert), so it inherits the labeler's blind spots.
- **Caveat:** the weighting across the five terms is ad hoc; no conformal calibration of the consistency claim.

### J11 Precision-recall control at inference
- **Ref:** *Precision Recall Controllable Radiology Report Generation via Hybrid Natural Language and Clinical Reward Learning*, arXiv 2606.21447, 2026.
- **What it does:** A continuous control parameter that adjusts the precision/recall balance **at inference time**, without retraining or changing the decoding strategy; the clinical reward supervises presence and absence of findings.
- **Key numbers:** one trained model serves multiple operating points; reports improved clinical efficacy over language-only optimisation.
- **Size / cost:** one scalar input.
- **Use in CRRGN:** **replaces the MPO preference-vector idea** from round 2. A deployment needs a knob, not a retrain — and it composes with the conformal threshold (the knob sets the target, the gate certifies it) (memo §5, §6).
- **Caveat:** P/R control is not a guarantee; the realised error still needs calibration.

### Q — Efficiency

### Q1 MedPruner: under 5% of visual tokens, no loss
- **Ref:** *MedPruner: Training-Free Hierarchical Token Pruning for Efficient 3D Medical Image Understanding in VLMs*, arXiv 2603.11625, 2026.
- **What it does:** Two stages — inter-slice anchor-based filtering, then dynamic information-nucleus selection by cumulative attention.
- **Key numbers:** **MedGemma-1.5 keeps or exceeds its original performance with <5% of visual tokens**, across three 3D benchmarks and three medical VLMs.
- **Size / cost:** training-free, model-agnostic.
- **Use in CRRGN:** cut the visual-token bill *before* adding parameters (memo §2). The paper's cost argument should lead with this, not with MoE.
- **Caveat:** 3D volumes have far more redundancy than one CXR; expect smaller savings in 2D.

### Q2 MedSTP: 38% faster prefill at 10% retention
- **Ref:** *MedSTP: Preserving Subspace and Transition Evidence for Medical VQA Token Pruning*, arXiv 2610.22751, 2026.
- **What it does:** Estimates each token's spectral support in principal-component space, keeps the compact subspace, and adds a bounded token-grid transition prior to protect boundary/texture tokens.
- **Key numbers:** at **10% retention**, prefill latency **34.58 → 21.43 ms (38.0%, 1.61×)**; peak incremental GPU memory **84.06 → 42.43 MiB (−49.5%)**; end-to-end **80.09 → 74.70 ms**.
- **Size / cost:** training-free.
- **Use in CRRGN:** the concrete numbers for the efficiency claim, and the warning that prefill savings do not translate 1:1 to end-to-end latency.
- **Caveat:** VQA; the end-to-end gain is only 6.7%.

### Q3 RLSelector: RL that optimises cost, not text
- **Ref:** *RLSelector: Downstream-aligned discrete visual token selection for efficient large VLMs*, **Knowledge-Based Systems**, 2026.
- **What it does:** A one-step fixed-budget discrete selection policy (lightweight scorer + hard Gumbel-Top-k) optimised by a policy-gradient surrogate with the model's own **autoregressive loss as feedback**; deterministic top-k at inference.
- **Key numbers:** at the most aggressive compression, **+4.5 and +5.4 percentage points** average normalised performance over the strongest baselines (LLaVA-1.5-7B, Qwen2.5-VL-7B), and **−48.3% time-to-first-token**.
- **Size / cost:** a small scorer; backbone frozen.
- **Use in CRRGN:** a **second, orthogonal use of the RL machinery** — the same policy-gradient tool that fixes the report can pay for itself by cutting tokens. A genuinely novel framing for the paper's efficiency section.
- **Caveat:** general domain; the selector must be retrained if the backbone changes.

### Q4 Adaptive token-reduction vs early-exit
- **Ref:** *Adaptive Inference for Medical Vision Transformers: Token Reduction or Early Exit?*, PMLR v315, 2026.
- **What it does:** Profiles spatial redundancy (Jensen–Shannon divergence) and intermediate confidence, then a lightweight predictor chooses reduction or exit per input.
- **Key numbers:** **71.4% average FLOPs reduction at 0.1pp accuracy loss**, beating either strategy alone (EE-only 55.9%, TR-only 57.7%); on PathMNIST +1.3pp accuracy at 77.2% less compute.
- **Size / cost:** one small predictor.
- **Use in CRRGN:** a per-study inference router — most normal studies need less compute, which is exactly the distribution of the task.
- **Caveat:** classification, not generation.

### Q5 VisionTrim / MedARC: text-guided merging
- **Ref:** *VisionTrim: Unified Vision Token Compression*, **ICLR 2026**; *MedARC: Training-Free Adaptive Redundancy Compression of Visual Tokens for 3D Medical VLMs*, arXiv 2607.26554, 2026.
- **What it does:** VisionTrim pairs dominant-token selection with **text-guided** complement merging; MedARC fuses encoder self-attention, token–text similarity and deviation from the volume feature centre, then *merges* rather than discards.
- **Key numbers:** both preserve or improve diagnostic performance while cutting token overhead; MedARC's multi-cue cost is outweighed by the token savings.
- **Size / cost:** training-free.
- **Use in CRRGN:** the text-guided idea matters here — the *query* (or the finding being generated) should decide which regions survive, which is a natural companion to region-grounded generation (U1).
- **Caveat:** marginal savings on 2D CXR.

### N — Evaluation, and the hallucination reality check

### N1 HalluCXR: normal radiographs attract the worst hallucinations
- **Ref:** *HalluCXR: Benchmarking and Mitigating Hallucinations in Medical Vision-Language Models for Chest Radiograph Interpretation*, arXiv 2605.20469, 2026.
- **What it does:** 856 stratified MIMIC-CXR radiographs × 3 query types × 6 architecturally diverse VLMs = **15,408 evaluations**; an **eight-category hallucination taxonomy with clinical severity ratings**; two-layer detection validated against 250 human annotations.
- **Key numbers:** auto-detection **F1 0.959**, LLM judge **F1 0.907**. **61.9–82.3% of outputs contain hallucinations**, with clinically dangerous errors in **up to 80.2%**. Three patterns: (1) **normal radiographs paradoxically attract the most severe hallucinations**; (2) common findings are systematically **over-fabricated** while rare findings are **under-detected**; (3) **response length alone predicts hallucination risk, AUC up to 0.908**.
- **Size / cost:** a benchmark plus a detector.
- **Use in CRRGN:** **this is the paper that changes the evaluation plan**, in three ways. (a) Report **per-severity** hallucination, not only GREEN — GREEN is aggregate and precision-degenerate (N3). (b) **Length is a confound**: my length cap is now a *reported covariate*, and every headline metric must be reported at matched length, because a model can buy GREEN with verbosity. (c) The **normal cohort is the highest-risk stratum**, so the conformal study gate must be audited on normals specifically — the opposite of the usual "we only checked abnormals" audit.
- **Caveat:** benchmark, 6 models, MIMIC only; "hallucination" is defined by the taxonomy, not by outcome.

### N2 RadEval: the metric harness
- **Ref:** Xu et al., *RadEval: A framework for radiology text evaluation*, EMNLP 2025 system demonstrations, aclanthology 2025.emnlp-demos.40; `github.com/jbdel/RadEval`.
- **What it does:** One open framework over BLEU/ROUGE, BERTScore, **F1CheXbert, F1RadGraph, RaTEScore, SRR-BERT, TemporalEntityF1** and the LLM judge **GREEN**; released RadEvalModernBERT weights.
- **Key numbers:** consolidates the metric zoo behind one interface and one install.
- **Size / cost:** local; needs the labelers.
- **Use in CRRGN:** the M0 harness, so every table is regenerable from a script (memo §9).
- **Caveat:** a wrapper, not a new metric; version drift in the labelers changes numbers.

### N3 GREEN is precision-degenerate; CRIMSON is balanced
- **Ref:** *Beyond Scalar Scores: Exploring LLM-based Metrics for Clinical Significance Evaluation in Radiology Reports*, EMNLP 2026 findings, aclanthology 2026.findings-emnlp.1788; ReEvalMed benchmark.
- **What it does:** Decomposes nine metrics into **detection (D)** and **reasoning (R)** accuracy and their maximin gap.
- **Key numbers:** NLP metrics are symmetric (BLEU 19.0/19.0, gap 0.0); **CheXbert 47.0/49.0** (gap 2.0); **GREEN 53.5/41.5 (gap 12.0)**; **RadFact 80.0/56.0 (gap 24.0)**; FineRadScore 86.5/68.5 (gap 18.0); **CRIMSON 75.0/80.5 (gap 5.5)**.
- **Size / cost:** LLM-judge metrics cost money per evaluation and pin a model version.
- **Use in CRRGN:** report **CRIMSON** alongside GREEN, and quote the D/R gap — a model that scores 0.36 GREEN may be at 0.45 D / 0.33 R (see K1), which reads very differently in a safety discussion.
- **Caveat:** LLM judges are version-sensitive; the gap is measured on ReEvalMed, not on my test split.

### N4 What a deployed system actually achieves
- **Ref:** *Comparative evaluation of generative AI models for chest radiograph report generation in the emergency department*, **European Radiology**, 2026 (s00330-026-12648-8).
- **What it does:** 478 ED patients, 1,434 replies, comparing several medical VLMs against radiologist-written reports on diagnostic quality (RADPEER), clinical acceptability, hallucination and language clarity.
- **Key numbers:** AIRead **RADPEER 3b 5.3% (76/1434) vs radiologists 13.9% (200/1434)**, p<0.001; acceptability **84.5% vs 74.3%**; hallucination **0.3% vs 0.1%** (p=0.21). Other VLMs: disagreement 16.8–43.0%, acceptability 41.1–71.4%, hallucinations 5.4–17.4%. Language clarity higher than radiologists for three systems (82.9–88.4% vs 78.1%).
- **Size / cost:** single-centre, vendor system.
- **Use in CRRGN:** the intro's real-world anchor, and a genuinely counter-intuitive result (a system with *fewer* major discrepancies than radiologists). Also the source of the "finding-level sensitivity varies substantially" claim that motivates per-finding conformal control.
- **Caveat:** one vendor, one centre, enriched case mix; 0.3% hallucination sits in tension with N1's 61.9–82.3%, so the two use different definitions and must not be quoted together without saying so.

### N5 The evidence base is weak, and false negatives are slightly worse
- **Ref:** *Effectiveness, Safety, and Workflow Burden of LLM-Based Medical Report Generation: Systematic Review*, **JMIR**, 2026 (e97007).
- **What it does:** 101 studies; outcomes = clinically significant error, omission, commission, reporting time, edit burden, expert acceptance, blinded preference; GRADE-informed certainty.
- **Key numbers:** **no study at low risk of bias** (15 moderate, 72 high, 14 serious); CXR is the largest group (36 studies). Acceptance **70.5% (6047/8580) vs 73.3% (6288/8580)**; **false-negative findings 18.5% (1584/8580) vs 17.8% (1527/8580)**; AI equal or preferred in 233/300 (77.7%) and 170/303 (56.1%); brain MRI reading time 61→53 s; impression drafting *increased* editing time. Meta-analysis impossible.
- **Size / cost:** —
- **Use in CRRGN:** the honest sentence the paper opens with — the field's reports are near parity with slightly **worse** false negatives, on evidence that is almost entirely at high risk of bias. That is the gap a calibrated, abstaining system is meant to close, and it is a stronger motivation than "reduce workload".
- **Caveat:** heterogeneous outcomes; no pooled estimate exists.

### N6 CT-FineBench: benchmark choice reorders systems
- **Ref:** *CT-FineBench: A Diagnostic Fidelity Benchmark for Fine-Grained Evaluation of CT Report Generation*, ACL 2026 long, aclanthology 2026.acl-long.2038.
- **What it does:** Fine-grained diagnostic-fidelity benchmark for CT reports, evaluated alongside BLEU-2, ROUGE-L, BERTScore, RadGraph, RaTEScore and GREEN.
- **Key numbers:** enormous spread — e.g. on CT-RATE, RadFM 4.4 vs CT-RATE-pos 74.5 on CT-FineBench, while their BERTScore differs by only 9 points (80.6 vs 89.5).
- **Size / cost:** a labelled benchmark.
- **Use in CRRGN:** the citation for "aggregate metrics hide diagnostic failure" — the same argument that justifies per-finding conformal guarantees.
- **Caveat:** CT; not directly comparable to CXR tables.

### N7 RadCoT: structured prompting for error detection
- **Ref:** *RadCoT: a Radiological Chain-of-Thought framework for enhanced error detection in radiology reports*, **European Radiology Experimental**, 2026.
- **What it does:** Six-step CoT for detecting report errors; 1,170 clinician-validated errors from 900 reports plus 300 controls, balanced across radiography, ultrasound, CT and MRI; seven LLMs.
- **Key numbers:** structured prompting improves detection of interpretation and **section-consistency** errors across all seven models; open-source models approach commercial performance.
- **Size / cost:** local open models suffice — relevant if the audit must run on-premises.
- **Use in CRRGN:** the prompting baseline for the QA/audit agent, and evidence that section-consistency errors are a real error family (matching L6's 12.5%).
- **Caveat:** detection, not generation; no calibration.

---

### What round 4 changed, in one place

| # | Change | Driven by |
|---|---|---|
| 1 | **Diffusion decoder arm added** to the R4 ablation; ECHO's one-step blocks make an N-sample pool affordable | K1, K2, K4 |
| 2 | **Grounding becomes an auxiliary SFT task**, with a curriculum, and absence sentences retained | U1, U2, U5 |
| 3 | **Priors promoted** from a labelled column to a first-class branch; ordered change labels; must benchmark CXRMate-2 | L1, L2, L3, U7 |
| 4 | **Risk control on reward aggregation**: risk-seeking to escape normal-collapse, risk-averse (CVaR) for the safety tail | J1 |
| 5 | **Data-efficient RL**: selected subsets per round, multi-objective curriculum, task-budget allocation | J2, J3, J4 |
| 6 | **Severity-weighted, section-hierarchical reward** with Findings ⊂ Impression as a set constraint | J9, J10 |
| 7 | **Precision/recall knob at inference** replaces the preference-vector idea | J11 |
| 8 | **Evaluation rewritten**: per-severity hallucination, length-matched reporting, normal-cohort audit, CRIMSON + D/R gap | N1, N3 |
| 9 | **Cost story leads with token pruning**, not MoE | Q1, Q2, Q3 |
| 10 | **Inference-time selection** specified: consensus or set-distance, no trained verifier required | T1, T2, T3, T5 |
---

# Round 5 (2026-12-08) — competitors, baselines, primary sources

Round 4 fixed the axes. This round fixes **coverage of the literature the reviewers will already know**: ten
2026 systems that do what CRRGN does, ten classical report-generation baselines that a report-generation
main table is expected to contain, and the five primary sources of the RL algorithms that rounds 1–4 cited
second-hand.

**How these were checked.** Every identifier below was opened at `arxiv.org/abs/<id>` (or the ACL Anthology
page) on 2026-12-08 and the title string matched before the entry was written. Competitor abstracts were
read from the abs page; entries marked **abstract-only** have had no number lifted from a table, and say so
instead of guessing. Nothing here is quoted from a survey's summary of the paper.

New prefixes:

- **Y** — direct competitors, 2026: another group doing RL on chest X-ray reporting.
- **Z** — classical baselines, 2018–2024: the genealogy a report-generation table is judged against.
- **R24–R28** — primary sources for the base RL algorithms. These continue the **R** sequence rather than
  starting a new prefix, because they belong to the same group as R1–R23 and a reader looking for GRPO's
  citation will look under R.

Heading count after this round: **149 entries** (77 rounds 1–3, 47 round 4, 25 round 5).

---

## Y — direct competitors (10 entries)

Each of these is a group doing what this paper does. Every one either threatens a claim, supplies a
component, or is a table row. None is "related work" in the dismissive sense.

### Y1 DiTPO: RL efficiency *and* token weighting, in this task
- **Ref:** Lu, Yuan, Cao, Chang, Wei, Wang, Xia, Zhang, Zhang, *Rethinking the Efficiency and Effectiveness of Reinforcement Learning for Radiology Report Generation*, arXiv **2603.04022**, 4 Mar 2026.
- **What it does:** Revisits RL for RRG on two axes. (1) **Data**: data quality matters more than quantity, so it adds a **diagnostic-diversity sampling** strategy that reaches comparable performance with fewer samples. (2) **Optimisation**: most report tokens are template-like, and rare diagnostically critical tokens get drowned out, so **DiTPO** optimises a diagnostic F1 reward with rule- or gradient-based **per-token importance weights** instead of treating all tokens equally.
- **Key numbers (abstract):** SOTA on MIMIC-CXR, IU-Xray and CheXpert Plus "with substantially fewer training samples"; on MIMIC-CXR **F1 0.516 using only 20% of the RL training samples**. Table-level numbers not extracted.
- **Size / cost:** one GPU class; sampling strategy is data-side, so it costs nothing at inference.
- **Use in CRRGN:** **the closest thing to a direct competitor on the efficiency axis**, which round 4 had assigned to DEPO/PAC (general-domain). Two consequences. (a) The **Q-rung and the data-budget claim must cite Y1**, not only J2–J4, because its 20%-of-data result is in this exact task. (b) Its **per-token weighting** is an alternative to CRRGN's sequence-level composite; it is a one-line change in the loss (weight the log-prob by token importance) and deserves an arm in R6, because CRRGN's findings/impression structure gives a better token-importance signal than F1 alone.
- **Caveat:** abstract-only; "F1" here is a diagnostic-entity F1, not RadGraph F1, so it cannot be dropped into a ReXrank table without saying which F1 it is.

### Y2 ESC-RL: evidence-aware rewards and self-correcting preferences
- **Ref:** Zhou, Liang, Yang, Chen, Wu, Yao, Wang, *Enhancing Reinforcement Learning for Radiology Report Generation with Evidence-aware Rewards and Self-correcting Preference Learning*, arXiv **2604.13598**, 15 Apr 2026.
- **What it does:** Two components. **GEAR** (Group-wise Evidence-aware Alignment Reward) gives group-wise feedback that reinforces grounding for true positives, **recovers missed findings** for false negatives, and **suppresses unsupported content** for false positives. **SPL** (Self-correcting Preference Learning) builds a disease-aware preference set from multiple noisy observations and has an LLM synthesise refined reports, with no human annotation.
- **Key numbers (abstract):** "consistent gains and state-of-the-art performance" on two public chest X-ray datasets. No number lifted.
- **Size / cost:** unchanged inference cost — both components are training-time.
- **Use in CRRGN:** **it competes with the reward, which is where CRRGN's second-strongest claim sits.** GEAR's three-way split (TP grounding / FN recovery / FP suppression) is a cleaner decomposition than CRRGN's single asymmetric finding-label term, and CRRGN should adopt it as a **reward variant** (§8.2) rather than pretend the asymmetry term is novel. What CRRGN keeps: the **firewall** (headline metrics never in the reward) and the **no-LLM-judge-in-reward** rule. SPL is the "no expert traces" alternative to CRRGN's rule-verifiable prescription reward, and it is also the hacking vector CRRGN refuses — cite both ways.
- **Caveat:** abstract-only; SPL's LLM-synthesised preferences have no published contamination or reward-hacking audit.

### Y3 MARL-Rad: the multi-agent arm
- **Ref:** Baba, Kishikawa, Kodera, *Multi-Modal Multi-Agent Reinforcement Learning for Radiology Report Generation*, arXiv **2603.16876**, v1 17 Feb 2026, v2 8 May 2026.
- **What it does:** Decomposes chest X-ray interpretation into **region-specific agents plus a global integrating agent** and trains the whole agentic system **on-policy** with clinically verifiable rewards — the argument being that hand-designed agentic workflows ("post-hoc agentization") are never optimised for their roles.
- **Key numbers (abstract):** improves RadGraph, CheXbert and GREEN to SOTA clinical efficacy on MIMIC-CXR and IU X-ray; **improves laterality consistency**; a blinded clinician evaluation finds reports "clinically comparable to ground truth".
- **Size / cost:** several agents; cost grows with agent count, not reported per-agent.
- **Use in CRRGN:** CRRGN is a single writer plus two modules; this is the multi-agent alternative it must cite and can cheaply approximate. Three integrations: (a) **laterality consistency as a reported metric** — a cheap, specific check CRRGN currently lacks and that a laterality swap would fail; (b) **region-specific decomposition** as an optional ablation against the 14 finding queries (the pooling module already produces region-grounded tokens, so the writer could be conditioned per region without new data); (c) it is the precedent for training the **prescription agent's** tool calls on-policy rather than SFT-only.
- **Caveat:** abstract-only; agent count and per-agent reward are not visible from the abstract, so the cost comparison must wait for the PDF.

### Y4 MRG-R1: the named RL-RRG system to benchmark against
- **Ref:** Wang, Ye, Naseem, Kim, *MRG-R1: Reinforcement Learning for Clinically Aligned Medical Report Generation*, arXiv **2512.16145**, v1 18 Dec 2025, v2 27 Mar 2026.
- **What it does:** Argues that token-level likelihood training rewards surface-form agreement and leaves clinical correctness unspecified, then introduces **semantic-driven RL (SRL)** with a **clinical, report-level reward** that reinforces semantic agreement on clinically relevant findings. This is the same objective mismatch that RL-ACRGNet and CRRGN target.
- **Key numbers (abstract):** improves accuracy and coverage of clinically relevant findings; SOTA clinical efficacy on IU X-Ray and MIMIC-CXR. No number lifted.
- **Size / cost:** not in the abstract.
- **Use in CRRGN:** a **mandatory baseline row** and the cleanest statement of CRRGN's own motivation. It is also the paper that makes CRRGN's R3 rung ("firewalled clinical composite instead of r₁+r₂") look like a known idea rather than a new one — so R3's contribution must be narrowed to **the firewall and the multi-term normalisation (GDPO)**, which Y4 does not have.
- **Caveat:** abstract-only; "clinically aligned" is defined by its own reward, and two systems with different clinical rewards cannot be compared on the same table without a held-out metric for both.

### Y5 BoxMed-RL: verifiable *spatial* rewards, not just textual
- **Ref:** Jing, Lee, Zhang, Zhou, Yuan, Gao, Zhu, Papanastasiou, Fang, Yang, *Reason Like a Radiologist: Chain-of-Thought and Reinforcement Learning for Verifiable Report Generation*, arXiv **2504.18453**, v1 25 Apr 2025, v2 2 Mar 2026.
- **What it does:** Two phases on a large VLM. (1) **Pretraining:** medical concept learning with **CoT supervision** to internalise the radiologist's workflow, then **spatially verifiable RL** that aligns findings with **bounding boxes**. (2) **Downstream adapter:** weights frozen, a small adapter trained for fluency and clinical credibility.
- **Key numbers (abstract):** average **+7%** on both METEOR and ROUGE-L over SOTA; average **+5%** on LLM-based metrics.
- **Size / cost:** a large VLM plus an adapter; the box annotations are the hidden cost.
- **Use in CRRGN:** the **strongest prior art for R1b** (the grounding auxiliary task) and a warning: CRRGN planned grounding as an *auxiliary supervised head*; Y5 makes grounding part of the **reward**, which is stronger and is the mechanism that produces the "verifiable" claim. Two integration choices: keep grounding as SFT (cheap, no boxes in the reward) or adopt box-verifiable reward on the subset of studies that have boxes. **Decision: SFT first, reward second, one arm only** — PadChest-GR's noisy boxes (U1) make a box reward usable without clean labels.
- **Caveat:** abstract-only; the box annotation source and its inter-annotator agreement are the thing to check before adopting the reward.

### Y6 Why GRPO does not fix vision
- **Ref:** Zuo, Tong, Lu, Lu, *Beyond Language Optimization: Enhancing Visual Representations for Radiology Report Generation*, arXiv **2611.29783**, 22 Nov 2026.
- **What it does:** Shows that **GRPO improves clinical accuracy of text but yields limited improvement in the visual representation for abnormality recognition**, i.e. the reward fixes the wording more than the seeing. Proposes a **selective regional visual distillation**: train a region-aware teacher with targeted supervision on hard anatomical regions; verify each teacher feature by **regional feature replacement** and keep only the ones that help the student; transfer them through a **Spatially Gated Residual Adapter (SGRA)** that minimises interference.
- **Key numbers (abstract):** improved clinical report accuracy and region-level abnormality recognition across MLLM backbones on MIMIC-CXR and IU-Xray, "while largely preserving performance on non-target findings". No number lifted.
- **Size / cost:** a teacher plus an adapter; the verification loop costs ablation passes, not GPU-days.
- **Use in CRRGN:** **the most dangerous paper in this round for the thesis.** CRRGN's central claim is that a clinical reward plus a calibrated gate beats a bigger model; Y6 says the reward mostly buys language. So CRRGN must add a **representation control**: measure region-level abnormality recognition (or RAD-DINO head AUC on `D_test`) **before and after RL**, and report it. If RL does not move it, say so and attribute the gains to language — that is a publishable, honest result, and it defuses the obvious reviewer objection. SRGA's *selective* distillation is also the cheapest route to fixing it without retraining the writer.
- **Caveat:** abstract-only; "limited improvement in visual representations" is measured how, on which split, is the number the paper turns on.

### Y7 ConRad: calibrated confidence expression — the near-neighbour of §6
- **Ref:** Bani-Harouni, Pellegrini, Lüers, Kim, Baalmann, Wiestler, Braren, Navab, Keicher, *Calibrated Confidence Expression for Radiology Report Generation*, arXiv **2603.29492**, v1 31 Mar 2026, v2 22 Sep 2026.
- **What it does:** Fine-tunes medical LVLMs with **GRPO** so they emit **calibrated verbalized confidence** alongside the report, at two granularities: one score per report, and **one per sentence/claim**. The reward is the **logarithmic scoring rule**, which penalises miscalibration and "guarantees optimal calibration under reward maximisation". Includes a clinical evaluation of whether the scores agree with clinicians' review priority.
- **Key numbers (abstract):** "substantially improves calibration and outperforms competing methods"; report-level scores well aligned with clinician judgement. No calibration-error number lifted.
- **Size / cost:** no inference overhead beyond a few extra tokens.
- **Use in CRRGN:** **the paper that forces the §6 claim to be stated precisely.** CRRGN says "calibrated, not merely expressed". Y7 *is* the learned, in-loop calibration — so CRRGN cannot claim to be the first to train calibration. What Y7 does not provide: **distribution-free coverage, per-finding, or a worst-finding guarantee**. The claim narrows to, and becomes defensible as: *"verbalized confidence is calibrated on average; a conformal band is valid per finding and per study, and Y7's scores are the natural confidence channel to report inside those bands."* Integrate the **sentence-level confidence as an output**, evaluated for (a) calibration (ECE), and (b) consistency with the conformal band — a sentence inside a rule-out band must not carry high confidence in the opposite finding.
- **Caveat:** abstract-only; "guarantees optimal calibration" holds under reward maximisation, which is exactly the assumption a finite-sample RL run does not satisfy.

### Y8 DualRead: separate capability from confidence, and a metric to prove it
- **Ref:** Xie, Hao, Liu, Gu, Zhang, *Separating Capability from Confidence: Grounded Dual-State Calibration for GRPO-Trained Medical Vision-Language Models*, arXiv **2609.06419**, 6 Sep 2026.
- **What it does:** Shows that jointly optimising answer and verbalized confidence with GRPO can **interfere with answer learning and drive confidence to near-binary values**, and that verbalized confidence says nothing about *visual* support. **DualRead** freezes the GRPO actor and reads confidence from internal states at two moments — pre-answer solvability and post-answer assessment of the answer and its visual support. Introduces **CCG-AUC** (Counterfactual Confidence Grounding AUC): does confidence fall when a real-image substitution flips a correct answer to incorrect?
- **Key numbers (abstract):** improves correctness discrimination and calibration over verbalized confidence while preserving answer accuracy, across two VLM backbones and in/out-of-distribution medical VQA.
- **Size / cost:** a frozen actor plus a small read-out; the reward stays untouched.
- **Use in CRRGN:** two clean adoptions. (a) **Freeze the writer before fitting the confidence/band layer** — which CRRGN already does for the conformal gate, and Y8 is the citation that it is the right order, not just a validity convenience. (b) **Adopt CCG-AUC as a reported metric**: it is the only published metric that tests whether a confidence signal responds to *image evidence*, which is precisely the criticism in Y6 and Y9. It needs image swaps, which the cached-feature design makes cheap — swap the visual tokens, keep the text.
- **Caveat:** abstract-only; VQA, not free-text reports, so the counterfactual substitution has a clean correct/incorrect flip that a report does not.

### Y9 The audit that review-proofs the section
- **Ref:** Jingxin, *From Reward Signal to Visual Utility: A Controlled Audit of Medical VLM Post-Training*, arXiv **2609.31450**, 25 Sep 2026.
- **What it does:** A controlled study on **Qwen2.5-VL-3B / PMC-VQA**: SFT with LoRA **restricted to the language model**, SFT with broader multimodal adaptation, answer-only GRPO, and a counterfactual evidence objective — all evaluated on 2,000 clean-test questions plus paired and sample-level analyses.
- **Key numbers (abstract):** language-model LoRA SFT changes correct-image accuracy by **+1.10 pp** (95% paired-bootstrap CI **−0.85 to +3.05**), while **visual-benefit events fall 2.40 pp** and **image sensitivity falls 5.60 pp**; **155** visual-benefit events acquired, **203** lost. Broader adaptation gives *lower* correct-image accuracy than language-model LoRA SFT. Standard GRPO produces mixed-reward groups with an uncertain clean-test change. A generation audit finds **canonical option scores can follow a different token path from the generated answer**; the evidence objective improves on train but its gain over GRPO is inconsistent at matched training dose.
- **Size / cost:** one 3B model, one VQA benchmark — i.e. reproducible in a week.
- **Use in CRRGN:** **the design constraint this round adds.** Three consequences. (a) Add **image-sensitivity and visual-benefit** measures to the evaluation (§10): swap images, count how often the report changes in the right way. Without it, a reviewer can say CRRGN's RL improved wording, and Y9 has already published that happening. (b) **Score along the generation path, not the canonical path** — never compute a reward or a metric from teacher-forced canonical options when the model is sampled; a mismatch between the two is a silent bug. (c) Its null result on GRPO's clean-test change is a reason to pre-register the **random-reward control** already planned in M3 and to report confidence intervals on every RL gain, not point estimates.
- **Caveat:** single model, single VQA benchmark, VQA not free-text generation; the numbers are a caution, not a law.

### Y10 RadVLM + GRPO for reports *and* grounding
- **Ref:** Gundersen, Deperrois, Ruiperez-Campillo, Sutter, Vogt, Moor, Nooralahzadeh, Krauthammer, *Enhancing Radiology Report Generation and Visual Grounding using Reinforcement Learning*, arXiv **2512.10691**, 11 Dec 2025.
- **What it does:** Large-scale CXR SFT to build an updated **RadVLM on Qwen3-VL**, a **cold-start SFT** stage to install basic thinking, then **GRPO with clinically grounded task-specific rewards for report generation *and* visual grounding**, with matched experiments on domain-specific vs general-domain backbones, with and without thinking.
- **Key numbers (abstract):** strong SFT is essential for base performance, **RL adds gains on both tasks**, and **explicit thinking does not further improve results**; the RL-optimised RadVLM reaches SOTA on both tasks under a unified evaluation pipeline.
- **Size / cost:** Qwen3-VL class; matched arms, so the ablation cost is doubled.
- **Use in CRRGN:** (a) the **citation for thinking-off** — CRRGN §3 turns thinking mode off, and this is the experiment that says that is not a loss; (b) **RL on reports and grounding jointly**, which is the cheap version of R1b+Y5 and can be done without box supervision if grounding is measured, not rewarded; (c) the SFT-then-RL ordering matches CRRGN's S3→S5, on a modern backbone, at a comparable size — so it is also a **feasibility precedent** for the 2–4B regime.
- **Caveat:** abstract-only; "unified evaluation pipeline" is its own, so its SOTA cannot be placed in a ReXrank row.

---

## Z — classical baselines (10 entries)

A report-generation paper's main table is expected to contain these. They are not competitors — they are
**the genealogy**, and their absence is a desk-reject risk independent of the paper's quality.

**Protocol warning, binding for every row below.** These models report on the **IU-Xray / MIMIC-CXR
"standard" splits**, not on ReXrank, and their numbers are frequently copied between papers. A number
quoted here is quoted **as tabulated by a third paper**, with that paper named. Re-run them on CRRGN's
split, or do not put them in the same column as a ReXrank number.

### Z1 R2Gen: the memory-driven transformer everything descends from
- **Ref:** Chen, Song, Chang, Wan, *Generating Radiology Reports via Memory-driven Transformer*, EMNLP 2020 · arXiv **2010.16056** · code `github.com/zhjohnchan/R2Gen`.
- **What it does:** A CNN encoder plus a transformer decoder with a **relational memory** that carries cross-sample knowledge; the first strong end-to-end CXR reporter, and the paper that made IU-Xray/MIMIC "findings-only" evaluation standard.
- **Key numbers (as tabulated in CoFE, ECCV 2024, Table 1):** IU-Xray CIDEr **0.398**, BLEU-4 **0.165**, ROUGE-L **0.371**, METEOR **0.187**; MIMIC-CXR CIDEr **0.253**, BLEU-4 **0.103**, ROUGE-L **0.277**, METEOR **0.142**.
- **Size / cost:** ResNet-101 + 3+3 layers; hours on one GPU.
- **Use in CRRGN:** the **first row of Table 1** and the origin of the "findings only" convention. Its relational memory is the ancestor of CRRGN's cross-view attention, and METransformer's later criticism of it (single-expert bottleneck) is the argument for the routed experts.
- **Caveat:** no clinical metrics in the original; the numbers above are second-hand and split-dependent.

### Z2 R2GenCMN: cross-modal memory
- **Ref:** Chen, Shen, Song, Wan, *Cross-modal Memory Networks for Radiology Report Generation*, ACL-IJCNLP 2021 · arXiv **2204.13258** · code `github.com/zhjohnchan/R2GenCMN`.
- **What it does:** A **shared memory recording image–text alignment** so encoding and decoding both query the same aligned space; the canonical "align the modalities before you generate" baseline.
- **Key numbers:** quoted in most 2021–2024 tables; not lifted here — read Z2's own table.
- **Size / cost:** R2Gen plus a memory bank.
- **Use in CRRGN:** the ancestor of the **trained projector** between cached RAD-DINO tokens and the writer (memo §3), and the baseline whose idea CRRGN's attention pooling over finding queries generalises.
- **Caveat:** as Z1.

### Z3 M2TR / progressive transformer: concepts first, then text
- **Ref:** Nooralahzadeh, Perez Gonzalez, Frauenfelder, Fujimoto, Krauthammer, *Progressive Transformer-Based Generation of Radiology Reports*, Findings of EMNLP 2021 · arXiv **2102.09777**.
- **What it does:** Curriculum-style **two-stage** generation: image → global **concepts** → coherent report, each stage a transformer seq2seq. **Naming warning:** the RRG literature's "M2TR" row usually refers to this model (DenseNet-151, 6 encoder / 12 decoder layers), not to the deepfake-detection paper of the same acronym.
- **Key numbers:** not lifted; read its own table.
- **Size / cost:** heavy for 2021; two-stage inference.
- **Use in CRRGN:** the **conceptual ancestor of CRRGN's two-head design** — the 14 finding heads *are* the concept stage, and the writer conditions on them. Cite it when justifying findings-then-text over end-to-end generation.
- **Caveat:** the acronym collision is a real citation bug; check which M2TR a table means before copying its row.

### Z4 KiUT: inject clinical knowledge into the visual side
- **Ref:** Huang et al., *KiUT: Knowledge-injected U-Transformer for Radiology Report Generation*, CVPR 2023 · arXiv **2306.11345**.
- **What it does:** A U-shaped transformer with **knowledge injection**: clinical knowledge guides the localisation of visual tokens, so the decoder attends to disease-relevant regions rather than the whole image.
- **Key numbers (as tabulated in MLRG, arXiv 2502.20056, Table 2, MIMIC-CXR, single image):** BLEU-4 **0.113**, ROUGE-L **0.285**, RadGraph-F1 **0.321**. Second-hand.
- **Size / cost:** mid-size; needs a knowledge source.
- **Use in CRRGN:** the prior art for **region-grounded visual tokens**, which CRRGN obtains from RAD-DINO patch tokens plus finding queries. KiUT is the row that shows the idea works without a frozen foundation encoder, and therefore the honest "ours is not the first regional model" sentence.
- **Caveat:** second-hand numbers; knowledge-source construction is the hidden cost.

### Z5 METransformer: the multi-expert idea before MoE
- **Ref:** Wang, Liu, Wang, Zhou, *METransformer: Radiology Report Generation by Transformer with Multiple Learnable Expert Tokens*, CVPR 2023 · arXiv **2304.02211** · code from the paper.
- **What it does:** Introduces **multiple learnable "expert" tokens** in both encoder and decoder: each expert attends to different regions, and experts are aggregated for the report — "multi-specialist consultation" instead of a single expert.
- **Key numbers (as tabulated in MLRG, Table 2, MIMIC-CXR, single image):** BLEU-4 **0.124**, ROUGE-L **0.291**, RadGraph-F1 **0.311**. Second-hand. Its own IU-Xray table: BLEU-4 **0.172**, CIDEr **0.435**, from METransformer's Table 1.
- **Size / cost:** 3+3 layers; cheap.
- **Use in CRRGN:** **the single most important baseline for the MoE ablation (R8).** It shows that "multiple experts" can be *tokens*, not parameters — so CRRGN's routed LoRA experts must be argued against a token-level alternative that costs nothing. If routed experts do not beat METransformer-style expert tokens, the honest conclusion is that the MoE story is a token story.
- **Caveat:** no clinical-reward or RL component; its numbers are pre-2024 baselines.

### Z6 PPKED: posterior and prior knowledge, and why CRRGN has finding heads
- **Ref:** Liu, Wu, Ge, Fan, Zou, *Exploring and Distilling Posterior and Prior Knowledge for Radiology Report Generation*, CVPR 2021 · arXiv **2106.06963**.
- **What it does:** Two modules — a **posterior explorer** that distils multi-label disease knowledge from the image, and a **prior explorer** that distils knowledge from a graph built out of the training reports — then both are distilled into the generator.
- **Key numbers (as tabulated in CoFE, Table 1):** IU-Xray CIDEr **0.351**, BLEU-4 **0.168**, ROUGE-L **0.376**, METEOR **0.190**; MIMIC-CXR CIDEr **0.237**, BLEU-4 **0.106**, ROUGE-L **0.284**, METEOR **0.149**. Second-hand.
- **Size / cost:** ResNet-152 + 2 enc / 1 dec; the prior graph is the cost.
- **Use in CRRGN:** **the direct ancestor of the 14 finding heads as an intermediate representation**, and the reason a reviewer will ask "how is this different from PPKED with a bigger encoder?" The answer must be: PPKED distils labels *into* the generator and supervises the text; CRRGN keeps the labels **outside** the generator as a decision layer with a calibrated error rate the text must respect.
- **Caveat:** second-hand numbers; the prior graph is dataset-specific and does not transfer.

### Z7 AlignTransformer: hierarchical region–tag alignment
- **Ref:** You, Liu, Ge, Xie, Zhang, Wu, *AlignTransformer: Hierarchical Alignment of Visual Regions and Disease Tags for Medical Report Generation*, MICCAI 2021 · arXiv **2203.10095**.
- **What it does:** **AHA** predicts disease tags then learns multi-grained visual features by hierarchically aligning regions to tags; **MGT** generates with those aligned features. Explicitly motivated by normal regions dominating the data.
- **Key numbers:** not lifted; read its own table.
- **Size / cost:** ResNet-50 + 3+3.
- **Use in CRRGN:** the prior art for **attention pooling with finding queries** (V3), and the source of the "normal-dominated data bias" argument that CRRGN answers with a conformal study-level bound instead of an architectural fix.
- **Caveat:** as Z1.

### Z8 CoFE: counterfactual explanations, not "feature-level evidence"
- **Ref:** Li, Lin, Qiu, Liang, Chen, Elsaddik, Chang, *Contrastive Learning with Counterfactual Explanations for Radiology Report Generation* (**CoFE** = **Co**unter**F**actual **E**xplanations), ECCV 2024 · arXiv **2407.14474**.
- **What it does:** Generates **counterfactual** image/report pairs, uses contrastive learning to separate factual from counterfactual representations, then fine-tunes an LLM with a **learnable prompt** carrying both, so the model cannot rely on spurious normal-region correlations.
- **Key numbers (its own Table 1, IU-Xray):** CIDEr **0.731**, BLEU-4 **0.175**, ROUGE-L **0.438**. On MIMIC-CXR, as tabulated in MLRG Table 2: BLEU-4 **0.125**, ROUGE-L **0.304**, RadGraph-F1 **0.405**.
- **Size / cost:** GPT-2-class LM decoder plus counterfactual generation.
- **Use in CRRGN:** **a correction to the earlier assumption.** The genealogy entry "CoFE" is often expanded as "Contrastive Feature-level Evidence fusion"; the paper is *Contrastive Learning with Counterfactual Explanations*. Cite it correctly, and note that its counterfactual construction is a **cheap data-side alternative to CRRGN's reward**: if flipping the image changes the report in the right way, that is CCG-AUC (Y8) measured as a training signal rather than as an audit. One arm could combine them.
- **Caveat:** counterfactual synthesis quality is the whole method; its MIMIC numbers are second-hand.

### Z9 X-REM: retrieval, the baseline CRRGN omits
- **Ref:** Jeong, Tian, Li, Hartung, Behzadi, Calle, Osayande, Pohlen, Adithan, Rajpurkar, *Multimodal Image-Text Matching Improves Retrieval-based Chest X-Ray Report Generation*, MIDL 2024 · arXiv **2303.17579**.
- **What it does:** **Retrieval-based** reporting: an image–text matching score selects the closest training report, then it is adapted to the input. No free-text generation from scratch.
- **Key numbers:** not lifted; read its own table (its retrieval metrics are the interesting ones).
- **Size / cost:** a retriever over the training set; cheapest possible system at inference if a good match exists.
- **Use in CRRGN:** the **floor and the sanity check**: on MIMIC-CXR, a kNN over reports is a strong baseline, and any generative system that cannot beat retrieval on clinical metrics is not adding value. It is also the honest home of CRRGN's **prior/longitudinal branch (L1–L3)**: retrieval and priors are the same idea with different machinery, so CRRGN should present its prior branch against X-REM, not only against CXRMate-2.
- **Caveat:** retrieval cannot say anything the training set does not contain, which is the argument for generation — but the claim must be measured, not asserted.

### Z10 RGRG: knowledge base plus multi-modal alignment
- **Ref:** Yang, Wu, Ge, Zhou, Xiao, *Radiology Report Generation with a Learned Knowledge Base and Multi-modal Alignment*, Medical Image Analysis 2023 (arXiv **2112.15011**, v2 2022).
- **What it does:** A **learned knowledge base** distilled from reports without manual labour, plus **multi-modal alignment** in which the textual embedding guides the visual feature space.
- **Key numbers (as tabulated in CoFE, Table 1, MIMIC-CXR):** CIDEr **0.495**, BLEU-4 **0.126**, ROUGE-L **0.264**, METEOR **0.168**. Second-hand.
- **Size / cost:** mid-size; knowledge-base construction offline.
- **Use in CRRGN:** the ancestor of **text-aligned visual features**, which CRRGN gets from RAD-DINO instead of a learned KB; and a reminder that CIDEr 0.495 on MIMIC is reachable without any RL — the reason CRRGN must not lead with NLG metrics.
- **Caveat:** second-hand numbers; the "learned KB" is not interpretable.

---

## R24–R28 — primary sources for the base algorithms

Rounds 1–4 cited these through a note ("round-1 note C1") or through a descendant paper. That is not a
citation a reviewer can check, and GRPO's own paper is not optional in a paper whose method is GRPO.

### R24 GRPO: the primary source
- **Ref:** Shao, Wang, Zhu, Xu, Song, Bi, Zhang, Zhang, Li, Wu, Guo (DeepSeek-AI), *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, arXiv **2402.03300**, v1 Feb 2024, v3 Apr 2024.
- **What it does:** Introduces **Group Relative Policy Optimization**: sample G outputs per prompt, use the **group mean (and std) of rewards as the baseline**, drop the critic, and keep a PPO-style clipped ratio with an optional KL to a reference model, with the KL estimated by the unbiased k3 estimator.
- **Key numbers:** DeepSeekMath-7B **51.7%** on MATH without tools or voting; self-consistency over 64 samples reaches **60.9%**.
- **Size / cost:** memory roughly halves versus PPO because there is no value network.
- **Use in CRRGN:** **R1 and R2's citation chain terminated here.** Every GRPO variant in §5 is a patch on this objective, and the paper's own ablation is the source of the "GRPO without KL can work" observation that CRRGN's β = 0 choice leans on.
- **Caveat:** maths, not reports; the group baseline is unbiased only under its sampling assumptions.

### R25 RLOO: leave-one-out, the baseline GRPO's baseline replaced
- **Ref:** Ahmadian, Cremer, Gallé, Fadaee, Kreutzer, Pietquin, Üstün, Hooker, *Back to Basics: Revisiting REINFORCE-style Optimization for Learning from Human Feedback in LLMs*, arXiv **2402.14740**, v1 Feb 2024.
- **What it does:** Shows a **REINFORCE with leave-one-out baseline** over k samples per prompt — RLOO — is simpler than PPO and competitive or better on RLHF, removing the critic *and* the value-function machinery, with a token-level KL regulariser.
- **Key numbers:** competitive with PPO at lower memory across TL;DR/Gemma-7B-scale experiments (see the paper's tables).
- **Size / cost:** k forward samples per prompt, no critic.
- **Use in CRRGN:** the **second baseline algorithm** for R2 (group RL vs actor–critic), and the theoretical reason the **mean-only baseline (Dr. GRPO)** is legitimate: the leave-one-out estimate is the unbiased form, the group mean is its biased-but-cheaper cousin. This is the citation that makes the R2 rung a comparison rather than an assertion.
- **Caveat:** RLHF preference rewards, not multi-term clinical rewards.

### R26 REINFORCE++: global normalisation, and why GRPO's local normalisation is biased
- **Ref:** Hu, Liu, Xu, Shen, *REINFORCE++: Stabilizing Critic-Free Policy Optimization with Global Advantage Normalization*, arXiv **2501.03262**, v1 Jan 2025 (v9 retitled *...with Global Normalization*).
- **What it does:** Keeps the critic-free REINFORCE shape but replaces **prompt-level (local) advantage normalisation** with **batch-level global normalisation**, arguing local normalisation gives inaccurate advantages, overfits, and is a **biased estimator**; adds a token-level KL penalty for stability.
- **Key numbers:** reported more stable than GRPO and RLOO across RLHF benchmarks at 7B (see its tables).
- **Size / cost:** no critic, no reference-model forward beyond the KL term.
- **Use in CRRGN:** **a real risk to CRRGN's GDPO design.** CRRGN normalises per reward term *within a group* (GDPO). R26 says group-local normalisation is biased. The two are not the same operation — GDPO normalises *terms*, R26 normalises *samples* — but a reviewer will ask, so §5 must state the distinction in one sentence and, ideally, ablate **local vs global** advantage normalisation once (cheap: one flag in the loss).
- **Caveat:** the bias claim is about sample-level normalisation under a particular estimator; verify before repeating it as fact.

### R27 VinePPO: credit assignment by re-sampling, and where CRRGN can afford it
- **Ref:** Kazemnejad, Aghajohari, Portelance, Sordoni, Reddy, Courville, Le Roux, *VinePPO: Refining Credit Assignment in RL Training of LLMs*, ICML 2025 · arXiv **2410.01679**.
- **What it does:** Replaces a learned value network with **Monte-Carlo value estimates**: from intermediate states, resample continuations and average their returns, giving per-step advantages that a single trajectory cannot provide.
- **Key numbers:** better credit assignment and higher sample efficiency than PPO/GRPO at matched compute on maths (see its tables); the cost is the extra rollouts.
- **Size / cost:** **k extra rollouts per step** — expensive for a 300-token report, cheap for a 3–6 step tool trajectory.
- **Use in CRRGN:** **the right tool for the wrong stage.** Not affordable for the writer's long rollouts, but exactly right for the **prescription agent (P8)**, whose trajectories are a handful of tool calls: re-sampling from "the guideline has been retrieved" is a few forward passes, and it gives step-level credit for *which* tool call was wrong. This is the concrete answer to "how does the agent learn from one scalar reward".
- **Caveat:** variance from few continuations; the estimates are biased for long horizons.

### R28 Kimi k1.5: long-CoT RL, and the lesson CRRGN takes from it
- **Ref:** Kimi Team, *Kimi k1.5: Scaling Reinforcement Learning with LLMs*, arXiv **2501.12599**, v1 Jan 2025, v4 Jun 2025.
- **What it does:** A multimodal LLM trained with RL on long chain-of-thought, with **curriculum over context length**, **length penalties**, and a critic-free objective; reports that RL without a value network scales, and that "reflection" patterns emerge.
- **Key numbers:** reported to match or exceed GPT-4o/Claude-3.5 on several reasoning benchmarks (see its tables); the paper's own framing is a training-practice report, not an ablation-per-claim study.
- **Size / cost:** large-scale; not a 24 GB recipe.
- **Use in CRRGN:** two lessons, one of them a refusal. (a) The **length penalty** inside the objective is the precedent for CRRGN's length term, and it is the same mechanism that keeps Y10's reports from inflating. (b) The **long-CoT recipe is deliberately not used**: Y10 finds thinking does not help CXR reporting and Y9 finds gains can be non-visual, so CRRGN's thinking-off choice is a decision with two citations behind it, not an omission.
- **Caveat:** pre-training-scale claims; its RL details are a practice report and were partly superseded by R16 (DeepSeek-V3.2) inside this log.

---

## What round 5 changed, in one place

| # | Change | Driven by |
|---|---|---|
| 1 | **Reward gains a variant**: GEAR's three-way evidence split (TP grounding / FN recovery / FP suppression) is now the baseline reward design, and CRRGN's contribution is narrowed to the **firewall + GDPO normalisation** | Y2, Y4 |
| 2 | **A representation control is mandatory**: measure region-level abnormality recognition and **image sensitivity / visual-benefit** before and after RL | Y6, Y9 |
| 3 | **CCG-AUC adopted as a reported metric** for the confidence channel; conformal bands and verbalized confidence are reported together, and the §6 claim is rewritten as *per-finding validity*, not *first to calibrate* | Y7, Y8 |
| 4 | **Score along the generation path**, never canonical/teacher-forced paths, in reward and in evaluation | Y9 |
| 5 | **Data-efficiency claim must cite Y1**, and diagnostic-diversity sampling becomes the cheap alternative to random sampling in the RL rounds | Y1 |
| 6 | **Laterality consistency** added as a cheap safety metric | Y3 |
| 7 | **VinePPO reserved for the prescription agent**, not the writer | R27 |
| 8 | **Local vs global advantage normalisation** stated and ablated once | R26 |
| 9 | **Table 1 now has 10 classical rows** with protocol labels, and every number carries the paper it was tabulated in | Z1–Z10 |
| 10 | **GRPO's citation is R24**, and RLOO (R25), REINFORCE++ (R26), VinePPO (R27), k1.5 (R28) replace the "round-1 note" placeholders | R24–R28 |
