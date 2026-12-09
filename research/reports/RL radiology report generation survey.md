# Rebuild RL-ACRGNet as a certified, routed reporter

The strongest successor to RL-ACRGNet keeps the supervisors' skeleton (a frozen pretrained encoder, cached features, the new idea in what sits on top, training in phases) and replaces every block with a 2024–2026 component that the notes support. Frozen RAD-DINO patch tokens replace one pooled ImageNet DenseNet vector (E1–E4). A LoRA-tuned Qwen3.5-4B writer replaces the two LSTMs (D1, F1). Critic-free group RL on a clinical composite reward replaces actor–critic RL on BLEU/METEOR/ROUGE-L (A2, A4, C1–C4). Two new modules are built on the user's own conformal code: a triage gate that sends confidently normal studies to a 0.8B writer with a per-finding bound on missed abnormals, and a report-level gate that certifies drafts at a fixed false discovery rate (G1, G4, G5). **Today almost every 2024–2026 chest X-ray model of 7B or less with official-test numbers beats RL-ACRGNet on MIMIC-CXR BLEU-4 and ROUGE-L (MAIRA-2 by +0.110 on both, B Q1)**, but RL-ACRGNet's MIMIC BLEU-2 (0.258) already equals the ReXrank leaders (0.259–0.271), so only clinical metrics can show progress, and RL-ACRGNet reports none (B Q1). **Its IU-Xray BLEU-4 of 0.276 sits far above every RL method in the notes (0.199 for REVA-PO, 0.209 for MPO), which points to a different split, so the new paper must re-implement the baseline on the ReXrank splits rather than quote it** (A takeaways, B Q1). The realistic bars are a 1/RadCliQ-v1 above 0.887 for a sub-1B model and above 1.02 for a 3–4B model, with CARE-X's 1.213 at about 4.2B as the stretch target (B takeaways). Two of the nine goals have weak evidence and are framed below as tested hypotheses rather than promises: MoE (the only MoE entry on ReXrank scores 0.726, and MoE-style adapters have no RL evidence; B, F) and next-step advice (no public dataset pairs chest X-ray findings with guideline-correct next steps, and FDA's 2026 guidance makes any image-driven advice a device; H2, H gaps).

**How to read the citations.** An ID such as **E2** is a kept entry in note E. "C-list: R3" means an item in note C's "Checked, not kept" list. "(brief)" means the RL-ACRGNet facts, user decisions and conformal-repo details given with this assignment. "My inference" and "my arithmetic" mark reasoning that is not in any source. UNVERIFIED marks are kept from the notes. Links for every ID are in section 9.

---

## 0. One-screen summary

**The proposed system in five bullets**

1. **See once, cheaply.** Frozen RAD-DINO (86.6M parameters, MIT licence) reads the frontal and lateral views at 518 px. Patch tokens from four depths are pooled by learned attention queries into 14 finding scores and a small, fixed set of visual tokens, which are cached once (E1, E4, E5). This is MultiFusionNet's multi-depth fusion and RL-ACRGNet's feature cache, redone with a chest X-ray encoder.
2. **Write with the smallest model that is safe.** A conformal triage gate sends studies whose every finding is confidently ruled out to a Qwen3.5-0.8B writer distilled from the main model. Everything else goes to a Qwen3.5-4B writer with LoRA. Drafts that fail the report gate escalate to a 26–35B MoE model with 3–4B active parameters, or straight to the radiologist (D1, D2, D4, F7).
3. **Train in phases, like RL-ACRGNet, but with 2026 RL.** A short LoRA SFT stage, then critic-free group RL (DAPO or Dr. GRPO loss, GDPO per-term normalisation, no critic and no reference model in memory). The reward is RadGraph F1 + an asymmetric finding-label score + a sentence set-distance + a small n-gram term + a length guard. The LLM judges (CRIMSON, GREEN) stay held out for evaluation (A2, A4, A5, A7, A9, B8, C2–C4).
4. **Guarantee what matters, per finding.** The user's conformal code becomes a multi-label module. Each finding gets rule-in / rule-out / defer bands (Mondrian for common and critical findings, Clustered-PAC for rare ones, a union bound instead of the independence product). The triage gate inherits a missed-abnormal bound, and a report-level gate certifies drafts with FDR control (G1, G4, G5, G7).
5. **Advise, never act.** A small tool-calling agent proposes follow-up imaging, tests and referrals for the clinician to approve. In research mode it calls the report generator as a tool. The advice shown to clinicians is regenerated from the radiologist-signed report text, so the module's input matches FDA's 2026 non-device examples. Time-critical findings go out as urgent communication, never as advice (H1–H3, H6, H8).

**The three strongest novelty claims**

1. **Worst-finding guarantees for generated chest X-ray reports.** For 2023 to December 2026, note G found no paper giving class-conditional or worst-finding conformal guarantees for generated reports (G takeaways). The user's worst-class law and Clustered-PAC, repaired for co-occurring findings, fill exactly that gap.
2. **A small/large router for report generation with a guaranteed bound on missed abnormals.** Note D found no routing or cascade study on medical image report generation (D gaps). Text-domain routers report realistic savings of about 2× to 5× (D-list: 2611.15911), with no per-finding safety bound.
3. **Retention of SFT followed by LoRA-RL on a ≤8B chest X-ray VLM, measured by the worst held-out drop, with MoE-style adapters under RL as a tested ablation.** No paper measures this, and no study tests MoE-LoRA adapters for forgetting under RL (F gaps). A 2026 preprint shows that GRPO on a medical domain can cut one held-out skill of a 2B VLM by 67.4% while the suite average stays flat (F4).

---

## 1. Jargon first

Every later section uses these terms. Each gets one plain sentence; the notes that use it most are in the last column.

### Training and RL

| Term | Plain meaning | Where |
|---|---|---|
| SFT (supervised fine-tuning) | Train the model to copy reference reports word by word with cross-entropy; RL-ACRGNet's first phase is exactly this. | A2, F3 |
| RL for text | The model writes whole reports, a scorer gives each one a number (the reward), and training makes high-scoring reports more likely. | A, C |
| Policy, rollout, group | The policy is the report-writing model; a rollout is one sampled report; a group is the G reports sampled for the same image. | C1 |
| Actor–critic, value network, advantage | The actor writes; a second network (the critic) predicts the expected reward V; each report is judged by its advantage A = r − V. This is RL-ACRGNet's design. | brief, C table |
| Critic-free | Replace the learned critic with a baseline computed from other samples of the same image, so no second network is trained or kept in memory. | C1 |
| SCST | Self-critical sequence training (2017): the reward of the greedy-decoded report is the baseline. | C-list, A9 |
| GRPO | Group Relative Policy Optimization: sample a group of reports per image and use the group's mean (and originally its std) reward as the baseline. | C1 |
| DAPO, Dr. GRPO, GDPO, CISPO | 2025–2026 repairs to GRPO. DAPO averages the loss over tokens and clips asymmetrically (C2). Dr. GRPO removes the length and std normalisations that bias GRPO (C3). GDPO normalises each reward term separately before summing (C4). CISPO clips importance weights so every token keeps a gradient (C5). | C2–C5 |
| GSPO, SAPO | Variants with one sequence-level probability ratio per report, proposed for stable RL on MoE models; SAPO uses a soft gate instead of a hard clip. | C6, C-list |
| RLVR | RL with verifiable rewards, which a program checks exactly (a maths answer, a unit test). Most RL-algorithm evidence comes from this setting, not from free-text reports. | C7, C gaps |
| Reward hacking | The model raises its reward without getting better, for example by writing longer reports. | A3, C8 |
| KL anchor (KL penalty) | A loss term that penalises the policy for drifting from a reference model (usually the SFT model), measured by the KL divergence between their word distributions. | A2, C2 |
| Entropy collapse | Sampling becomes almost deterministic, the reports in a group stop differing, and group RL stops learning. | C2, C takeaways |
| Best-of-N | Sample N reports and keep the one a scorer likes best. | A7 |

### Models and efficiency

| Term | Plain meaning | Where |
|---|---|---|
| ViT, patch token, CLS token, GAP | A vision transformer cuts the image into patches and turns each into a token vector; CLS is one summary token; global average pooling (GAP) averages everything into one vector, as RL-ACRGNet's 1,536-d cache does. | E1, E3 |
| Frozen encoder, cached features | Frozen: the encoder's weights are not trained. Cached: its outputs are computed once and stored, so later phases never run the encoder again. | E1, brief |
| Linear probe, AUROC | A linear classifier on frozen features, used to compare encoders; AUROC is 0.5 for chance and 1.0 for perfect separation. | E2 |
| LoRA | Freeze the large weight matrices and train a small low-rank correction (rank r) added to each. | F1, F6 |
| DoRA, QLoRA, PiSSA | LoRA variants: DoRA splits each weight into magnitude and direction; QLoRA keeps the frozen base in 4-bit to save memory; PiSSA starts LoRA from the weight's top singular vectors and collapses under RL. | F5, F-list |
| MoE, active parameters | A mixture-of-experts layer holds many expert sub-networks and a router sends each token to a few, so the active parameters per token are far fewer than the stored total (35B total, 3B active in D1). | D1, D6 |
| Shared expert, routing replay | A shared expert is always on and holds common knowledge; routing replay re-uses the inference engine's expert choices during training to keep MoE RL stable. | D6, C-list |
| Gated DeltaNet, gated attention | The two layer types in Qwen3.5: a recurrent layer with a constant-size state, plus a few full-attention layers with a sigmoid gate after attention. | D1, D8 |
| Cascade, router | A cascade tries the small model first and escalates when unsure; a router picks the model before any text is generated. | D4, D5 |
| Speculative decoding | A small model drafts tokens that the big model checks in parallel, giving identical output faster. | D-list |
| Tool calling, ReAct agent | An LLM chooses an external function (a tool), calls it with structured arguments, reads the result and continues. | H1, H6 |

### Retention

| Term | Plain meaning | Where |
|---|---|---|
| Forgetting, retention | Forgetting is the loss of earlier skills after new training; retention is keeping them. | F2–F4 |
| Worst-k drop | The k largest losses across a held-out suite of benchmarks, reported instead of (or with) the average, because averages hide collapses. | F4 |
| Forward KL to base | A label-free measure of how far the tuned model has moved from the original on the new task's inputs; it predicts forgetting. | F2 |
| On-policy distillation | The student writes its own outputs and a teacher scores every token: RL's on-policy data with SFT's dense signal. | F7, F8 |
| Model merging, adapter scale λ | Blend the tuned and original weights; with LoRA this is just W0 + λ·BA. | F9 |

### Conformal prediction

| Term | Plain meaning | Where |
|---|---|---|
| Conformal prediction | A wrapper that turns any model score into a decision rule with a guaranteed error rate, using a held-out calibration set. | G4, G5 |
| Exchangeability | Calibration and test cases are statistically interchangeable; repeat studies of one patient break it, so splits must be by patient. | G2, G table |
| Conformal set, band | The labels a rule keeps. Here each finding gets a three-way band: rule-in, rule-out, or defer. | G table |
| Mondrian (class-conditional) CP | A separate threshold per class (per finding), so each class gets its own guarantee instead of an average. | G4, G table |
| PAC guarantee | "Probably approximately correct": with probability at least 1 − δ over the calibration draw, the error is at most α, instead of only on average. | brief, G table |
| Clustered CP, Clustered-PAC | Classes with similar score distributions share one threshold so rare classes borrow data; the user's version gives each group a PAC level δ_g. | G4, brief |
| Worst-class law | The user's exact distribution of the lowest per-class coverage under Mondrian CP. | brief, G table |
| CRC (conformal risk control) | Extends conformal from coverage to any bounded monotone loss, such as the false-negative rate of a multi-label set. | G5 |
| Learn-then-Test (LTT) | Calibrates several risks at once by multiple hypothesis testing. | G-list |
| FDR | False discovery rate: among the cases the system selects (for example, certifies as trustworthy), the expected fraction that are actually wrong. | G1 |
| Union (Bonferroni) bound | P(any of K bad events) ≤ the sum of their probabilities, valid whatever the dependence between them. | G table |
| Label shift, covariate shift | Label shift: prevalences change but each class's images look the same. Covariate shift: the images themselves change (new scanner or hospital). | G3, G table |
| D_design, D_cal, D_test | The user's split rule: tune everything on D_design, set thresholds only on D_cal, open D_test once. | brief |

### Metrics and clinical context

| Term | Plain meaning | Where |
|---|---|---|
| BLEU-n, METEOR, ROUGE-L | Word-overlap scores from translation and summarisation; they reward wording, not clinical correctness. | B Q3 |
| CheXbert F1 (micro/macro, 14/5 labels) | Run the CheXbert labeller on the generated and reference reports, compare the 14 (or 5) finding labels, and compute F1; micro pools all labels, macro averages per label. | B Q3 |
| SembScore | Cosine similarity of the CheXbert embedding vectors of the two reports. | B1, B Q3 |
| RadGraph F1 | Extract clinical entities and relations from both reports with the RadGraph model and score their overlap. | A9, B Q3 |
| BERTScore | Similarity of contextual token embeddings between candidate and reference. | B Q3 |
| RadCliQ-v1 | A composite of BERTScore, SembScore and RadGraph F1 (UniRG-CXR's weights 0.370 / 0.253 / 0.377) that tracks human judgement; ReXrank ranks by its inverse, so higher is better. | A2, B1 |
| RaTEScore | An entity-level score using a medical NER model and medical embeddings. | B9 |
| GREEN, LC-GREEN | An LLM judge (2B–7B) that counts clinically significant errors; LC-GREEN adds length control. | A3, B9 |
| CRIMSON | A 2026 LLM judge (a MedGemma-4B LoRA model) that weights each error by clinical significance; score in (−1, 1], where 0 means no better than a normal template. | B8 |
| ReXrank | The public leaderboard that scores report generators on fixed test sets with the same metric code. | B1 |
| Findings vs F+I | Findings section only, or findings plus impression; scores differ between the two. | B1 |
| CDS, device | Under FDA's 2026 guidance, clinician-facing advice software is not a medical device only if, among other criteria, it does not analyse a medical image and lets the clinician review the basis of its advice. | H2 |
| Automation bias | Clinicians over-trusting machine advice, especially when it carries citations. | H8 |

---
## 2. What beats RL-ACRGNet today

**The baseline in one paragraph (brief).** RL-ACRGNet passes each image through a frozen ImageNet "DenseNet" from Keras Applications, global-average-pools it into a 1,536-d vector that is computed once and cached, and decodes with word embeddings → LSTM 256 → LSTM 512 → multi-head attention over the visual vector → dense + dropout → softmax over 1,004 words. It trains first with cross-entropy (Adam, lr 1e-4, batch 256), then with off-policy actor–critic RL after Ren et al. (2017): a policy network, a value network (MSE) and a reward network trained with a bidirectional ranking loss. The reward is r = r1 (image–report embedding cosine) + r2 (0.175·B1 + 0.075·B2 + 0.075·B3 + 0.175·B4 + 0.2·ROUGE-L + 0.3·METEOR), the advantage is A = r − V, a curriculum grows from the last few words to whole reports, and decoding uses value-guided lookahead beam search. Reported scores: IU-Xray B-4 0.276, METEOR 0.384, ROUGE-L 0.518; MIMIC-CXR B-4 0.124, METEOR 0.164, ROUGE-L 0.274. It follows the Nguyen et al. (2021) split, gives no test counts, does not say whether it generates findings or impression, and reports no CheXbert or RadGraph score (B Q1). Note A found no 2025–2026 paper that cites or extends either RL-ACRGNet or Ren et al.'s actor–critic design (A, checked list).

### 2.1 MIMIC-CXR, as each paper reports it (not comparable with each other)

The Δ column is my subtraction of RL-ACRGNet's number. Rows differ in test set, report section, inputs and metric code, so read them as "evidence of a gap", not as a ranking.

| System (size) | Test set and inputs | B-4 | METEOR | ROUGE-L | Clinical numbers | Δ B-4 / Δ ROUGE-L | Note |
|---|---|---|---|---|---|---|---|
| RL-ACRGNet (size not stated) | Nguyen et al. 2021 split; n and section not stated | 0.124 | 0.164 | 0.274 | none reported | — | brief, B Q1 |
| MAIRA-2 (7B) | official test, findings, n = 2,461; frontal + lateral + prior + indication | 0.234 | 0.419 | 0.384 | RadGraph F1 0.346; CheXbert micro-14 0.585, macro-14 0.427 | +0.110 / +0.110 | B7 |
| CXRMate-2 (3B decoder + frozen RAD-DINO) | MIMIC findings; conditions on the prior study and its report | 0.245 | n/r | 0.421 | RadGraph-XL 40.3; CheXbert 48.3; GREEN 46.6; RaTEScore 67.6 | +0.121 / +0.147 (not like-for-like: uses priors) | A4 |
| LLaVA-Rad (7B) | official test, findings, 2,461 reports | 0.154 | n/r | 0.306 | RadGraph 0.294; CheXbert micro-14 0.573 | +0.030 / +0.032 | B table |
| REVA-PO (7B) | MIMIC-CXR, paper's split | 0.143 | 0.170 | 0.293 | CheXpert F1 0.506; RadGraph F1 0.246 | +0.019 / +0.019 | A6 |
| REVA-PO (3B) | same | 0.135 | 0.163 | 0.290 | n/r | +0.011 / +0.016 | A6 |
| MPO (ResNet-101 + Transformer, one RTX 4090) | MIMIC-CXR | 0.139 | 0.162 | 0.309 | P/R/F1 0.436/0.376/0.353, but from the opposite preference vector to the best BLEU-4 | +0.015 / +0.035 | A8 |
| DiTPO (Qwen2.5-VL-3B) | MIMIC-CXR | 0.125 | 0.164 | 0.285 | CheXbert F1 0.516; GREEN 0.311; RadGraph F1 0.289 | +0.001 / +0.011 | A5 |
| Lingshu-7B | official test; n and section not given | n/r | n/r | 0.308 | RaTE 0.521 | — / +0.034 | B table |
| MedGemma-4B-IT, in Lingshu's run | same | n/r | n/r | 0.256 | RaTE 0.524 | — / −0.018 | B table |
| RadGraph-reward SCST (2022, small) | MIMIC-CXR | 0.114 | n/r | 0.265 | F1-CheXbert 62.2; RG_ER 34.7 | −0.010 / −0.009 | A9 |

n/r = not reported.

### 2.2 MIMIC-CXR on ReXrank: one protocol for everyone

ReXrank scores every entry on the same official test of 2,347 studies with the same metric code; the rows below are its findings block, ranked by 1/RadCliQ-v1 (B1, B comparison table). The BLEU column on ReXrank is BLEU-2, not BLEU-4 (B1).

| Entry | Size | 1/RadCliQ-v1 | RadGraph | GREEN | RaTEScore | CRIMSON | BLEU-2 | Note |
|---|---|---|---|---|---|---|---|---|
| Deepwise-RG (company, no paper) | not stated | **1.394** | 0.316 | 0.386 | 0.619 | 0.260 | 0.264 | B1, B3, B-list |
| CARE-X | ≈4.2B (SigLIP2-so400M + Phi-4-mini 3.8B) | **1.213** | 0.283 | **0.388** | 0.607 | 0.225 | 0.267 | B3 |
| UniRG-CXR (best open weights) | 9B | 1.18 | 0.268 | 0.36 | 0.602 | 0.181 | 0.259 | B2 |
| MedVersa | not stated | 1.086 | 0.269 | 0.374 | 0.55 | n/r | 0.271 | B-list |
| CheXOne-R1 (best open ≤3B) | ≈3B | 1.023 | 0.234 | 0.314 | 0.519 | **0.080** | 0.215 | B4 |
| XONE (company) | not stated | 0.988 | n/r | n/r | n/r | **0.299** (best) | n/r | B1, B-list |
| Libra | not stated | 0.897 | 0.218 | 0.356 | 0.523 | n/r | 0.232 | B-list |
| CXRMate-RRG24 (SCST + RadGraph reward) | **0.2B** | 0.887 | 0.22 | 0.338 | 0.521 | 0.153 | 0.198 | B5 |
| MedGemma (variant not stated) | — | 0.744 | 0.159 | 0.293 | 0.549 | n/r | 0.165 | B6 |
| MoERad (the only MoE entry), MIMIC-trained | not stated | 0.726 | n/r | n/r | n/r | n/r | n/r | B-list |
| MAIRA-2 (ReXrank run) | 7B | 0.694 | 0.131 | 0.224 | 0.517 | n/r | 0.088 | B7 |
| MedGemma 1.5 4B | 4B | 0.653 | 0.152 | 0.284 | 0.565 | n/r | n/r | B6 |
| RL-ACRGNet | not on ReXrank | — | — | — | — | — | 0.258 on its own split | B Q1 |

Three lessons stand out. **Small RL-trained models now lead**: CARE-X (≈4.2B) beats UniRG-CXR (9B), and the 0.2B CXRMate-RRG24, which is RL-ACRGNet's own family (a small encoder–decoder with self-critical RL) but with a clinical reward, beats MAIRA-2 and MedGemma (B takeaways, B5). **Lexical metrics cannot separate an LSTM from a 9B VLM**: RL-ACRGNet's BLEU-2 equals the leaders' while RadGraph spans 0.131 to 0.316 across entries (B Q1). **The ranking changes with the metric**: CheXOne-R1 is fifth on 1/RadCliQ-v1 but scores only 0.080 on CRIMSON, so a paper must report several clinical metrics, never one (B Q2).

### 2.3 IU-Xray: the numbers that do not fit

| System | Split | B-4 | METEOR | ROUGE-L | Note |
|---|---|---|---|---|---|
| RL-ACRGNet | Nguyen et al. 2021 | **0.276** | **0.384** | **0.518** (BLEU-2 0.447) | brief, B Q1 |
| MPO | paper's split; IU reward is BLEU-1 + ROUGE-L only | 0.209 | 0.224 | 0.415 | A8 |
| REVA-PO 7B / 3B | paper's split | 0.199 / 0.195 | 0.216 / n/r | 0.406 / 0.392 | A6 |
| CXRG-SVLM (3B, QLoRA, one T4) | 461 test image pairs | 0.0894 | 0.2744 | 0.3527 | E5 |
| ReXrank best (UniRG-CXR, trained on IU) | R2Gen split, 590 studies | BLEU-2 0.368 | n/r | n/r; 1/RadCliQ-v1 3.907 | B1, B2 |
| Lingshu-7B | R2Gen-type test | n/r | n/r | 0.412 | B Q1 |

RL-ACRGNet's IU-Xray numbers are higher than every number reported under the standard split, including models trained on the IU training set. Note A flags this directly ("far above every RL method here"), and note B concludes that it "points to a different split rather than a better model" (A takeaways, B Q1). The new paper therefore re-implements RL-ACRGNet and runs it on the same splits as everything else (section 5).

### 2.4 Why like-for-like comparison is hard

| Caveat | Evidence | What the new paper does |
|---|---|---|
| "Official test" means different sets | 3,269 studies in the MIMIC-CXR test partition (G2 §4.1), 2,461 findings reports (MAIRA-2, LLaVA-Rad), 2,347 studies (ReXrank), a 912-image subset (MedGemma) (B Q4) | Report on the ReXrank 2,347 and say so; give n with every number |
| Different sections | Findings vs F+I are scored separately on ReXrank (B1); RL-ACRGNet does not say which it generates (B Q1) | Report both blocks |
| Different inputs | MAIRA-2 uses lateral, prior and indication; its ReXrank score (0.694) is far below its paper's numbers (B7); CXRMate-2 uses the prior study (A4) | Single-study main track; priors only as a labelled extra column |
| Different metric code | MAIRA-2's METEOR is 41.9 vs RL-ACRGNet's 16.4, too large a gap to be like-for-like; neither states its implementation (B Q1); ReXrank does not say whether BLEU-2 is corpus-level or per-report (B Q1 gaps) | One versioned package (RadEval, B9) for every system |
| Copied baselines | RL-ACRGNet's and MAIRA-2's baselines come from earlier papers on other splits (brief, B7) | Re-run every baseline that has public weights |
| Training on the test domain | UniRG-CXR and MoERad-IU train on IU X-ray, so their IU scores are partly in-domain (B Q2) | Mark in-domain rows |
| Reward contains the evaluation metric | RL-ACRGNet's r2 is BLEU/ROUGE-L/METEOR; a hand-worked example gives the report with the opposite finding a higher r2 (brief) | Keep a firewall between reward metrics and headline metrics (section 4.5) |
| Unreported details | Beam size, λ, the ranking margin, the curriculum schedule; 1,536-d features that match no standard DenseNet (DenseNet-121 GAP is 1,024-d, E table); "epochs" that are likely steps (brief) | Ask the authors (the supervisors' group) for code and splits; otherwise document every guess |

**Verdict.** On MIMIC-CXR lexical metrics, at least seven systems in the notes beat RL-ACRGNet, by up to +0.110 BLEU-4 and +0.110 ROUGE-L (MAIRA-2) among single-study models with official-test numbers (B Q1). On clinical metrics nothing can be said, because RL-ACRGNet reports none; the ReXrank leaders by 1/RadCliQ-v1 are Deepwise-RG (1.394, closed), CARE-X (1.213, ≈4.2B, no weights), UniRG-CXR (1.18, 9B, open weights) and CheXOne-R1 (1.023, ≈3B, open weights) (B1–B4). On IU-Xray, no published standard-split number beats RL-ACRGNet, which is itself the warning sign. The fair comparison only exists once RL-ACRGNet is re-run under the ReXrank protocol with clinical metrics.

---

## 3. Trends by theme (A–H)

### A. RL and preference optimisation for report generation

- **Critic-free group RL replaced self-critical and actor–critic training.** GRPO matches or beats SCST under the same reward (GREEN 41.7 vs 41.5 with LoRA, A4), and no 2025–2026 radiology paper extends Ren et al.'s actor–critic (A, checked list).
- **SFT first, then RL.** RL without SFT scores 0.950 on 1/RadCliQ against 1.110 for SFT + RL, and RadGraph F1 0.198 against 0.267 (A2). The exception is OraPO, which trains a 3B VLM with RL only on 1,000 studies (A1).
- **Rewards moved from n-grams to clinical composites.** Entity, label and semantic terms are combined (A2, A4, A9). An F1-only reward wrecks fluency (BLEU-4 0.046, below SFT's 0.094, A5), and exact-match rewards fall below SFT (A7).
- **Known failure modes are now documented.** Length exploitation (2.51× more verbose under DPO, A3), LLM-judge-only RL (1/RadCliQ 0.77 vs 1.23, A2), gamed rubrics (A-list: RRI) and recall-heavy over-reporting (P 0.24 vs R 0.83, A1).
- **Cheap fixes plug into any GRPO loop.** A DPO fallback for all-zero groups (A1), token weights for diagnostic words (A5), sentence set-distance rewards that also rerank at test time (A7), and validation-anchored policy resets (A6).
- **Small-budget evidence exists at each scale:** 1K studies on 4 × 24 GB A10 (A1), 20% of the RL data with diversity sampling (A5), 2B–4B models (A7), and multi-objective RL on one RTX 4090 (A8).

### B. State of the art and clinical metrics

- **ReXrank is the reference protocol**: four test sets, findings and F+I blocks, eight metric columns, and CRIMSON replacing FineRadScore in 2026 (B1, B8).
- **Small RL-trained models win**: CARE-X ≈4.2B at 1.213 beats UniRG-CXR 9B at 1.18; CXRMate-RRG24 0.2B at 0.887 beats MAIRA-2 (0.694) and MedGemma (0.744) (B takeaways).
- **LLM judges agree best with radiologists**: on ReXVal, Kendall τ is 0.68 for CRIMSON and 0.62 for GREEN against 0.41 for RadGraph and 0.34 for RadCliQ-v1 (B8). On the RadEval expert set, GREEN is best and F1-CheXbert is even misaligned (+0.074) (B9). Agreement changes from one benchmark to the next, so no single encoder metric is safe as the only reward (B9).
- **Only encoder metrics are cheap enough for every RL rollout**; GREEN and CRIMSON cost 2–7 s per report (B Q3).
- **Auxiliary classifier heads plus RL beat raw scale** (CARE-X, B3), while the only MoE entry (MoERad, 0.726) shows no leaderboard benefit (B-list).

### C. RL algorithms

- **GRPO's core idea, a group baseline instead of a critic, is the default** because it removes a second model "of comparable size" from memory (C1).
- **The 2024 GRPO loss is superseded.** DAPO's token-level loss and clip-higher take a 32B model from 30 to 50 on AIME (C2); Dr. GRPO removes length and difficulty biases (C3); GDPO keeps multi-term rewards from collapsing into identical advantages (C4); ScaleRL's 400,000-GPU-hour study favours CISPO, FP32 logits and zero-variance filtering (C5).
- **KL is now routinely dropped** (DAPO, CISPO, TRL's default β = 0), though ProRL keeps KL with reference resets for long runs (C2, C-list).
- **MoE RL is unsettled**: GSPO claims stable MoE training (C6), but ScaleRL saw GSPO diverge and its MoE run did not recover (C5); R3 routing replay beats GSPO (C-list); Qwen moved to SAPO for Qwen3-VL (C-list).
- **RL sharpens rather than expands**: RL models win at small k but base models win at large k (C7), so the SFT or distillation stage sets the ceiling; ProRL contests this (C-list).
- **Adoption is narrow**: only 37 of 1,598 papers proposing RL methods reached any of seven frameworks (C9), and TRL exposes every method above as a flag (C framework table).

### D. Small models, MoE and routing

- **Small VLMs moved to hybrid architectures**: Qwen3.5 (0.8B / 2B / 4B / 9B dense, 35B-A3B MoE) mixes Gated DeltaNet with gated attention, and its 4B beats Qwen3-VL-30B-A3B on SLAKE (76.1 vs 68.8) on its own card (D1, D8).
- **Medical small/large pairs appeared in December 2026**: MedGemma 2 has a 4B (E4B) and a 26B MoE with 3.8B active (D2), built on Gemma 4 (D3).
- **MoE design converged** on fine-grained routed experts plus a shared expert and loss-free load balancing (D6), and a medical MoE VLM with 2–4B active parameters trains on 24 GB-class GPUs (D7).
- **"Normal is easy" has direct evidence**: MedGemma reports were equal or better than the original in 68% of normal vs 49% of abnormal studies (D2).
- **Routing saves money in text domains**: up to 98% (FrugalGPT, D4) and 85% (RouteLLM, D5) in best cases, about 2× to 5× in published systems (D-list: 2611.15911); cascade routing beats either alone (D-list: Dekoninck et al.). None of it has been tested on report generation (D gaps).

### E. Vision encoders

- **Chest X-ray encoders replaced ImageNet CNNs**: frozen RAD-DINO beats a frozen natural-image DenseNet-121 by 92.26 vs 77.60 macro-AUROC on adults and 79.19 vs 56.11 on children, and even a fully fine-tuned DenseNet-121 (88.35) stays below frozen RAD-DINO (E2).
- **Pooling destroys small findings**: on RAD-DINO, nodule AUC rises from 0.836 with the CLS token to 0.964 with patch tokens inside the lesion box (E3).
- **Learned multi-depth pooling is the modern MultiFusionNet**: attention pooling over four blocks of frozen RAD-DINO reaches ≈0.864 mean AUROC vs ≈0.816 for a linear head on CLS (E4).
- **Small multi-view models fit one GPU**: frozen RAD-DINO per view, cross-view attention, 32 visual tokens and a 4-bit 3B decoder trained in 191.6 min on one 16 GB T4 (E5); the lateral view matters (pleural effusion F1 71.4 → 64.7 without it, E8).
- **Resolution beats scale**: 512 px is the sweet spot, larger general-domain models do not help when frozen, and DINOv3 ConvNeXt is the evidenced modern CNN if one is fine-tuned (E9).

### F. Parameter-efficient training and retention

- **LoRA on all layers can match full fine-tuning**, with a learning rate about 10× higher (F1); DoRA leads under RL (46.6 vs 42.5 for LoRA and 44.9 for full fine-tuning), and PiSSA collapses (0.2) (F5).
- **On-policy training forgets less**: at similar target gains, SFT drops IFEval by 27.8 points and GRPO by 3.4 (F3); forward KL to the base predicts forgetting (F2).
- **Averages hide collapses**: GRPO on medical VQA cut one held-out benchmark of a 2B VLM by 67.4%, and CFA held it to −0.3% for about 11% more time per step (F4).
- **Distillation became on-policy**: 74.4% on AIME'24 for 1,800 GPU-hours vs 67.6% for 17,920 with RL (F7), and the teacher decides retention (F8).
- **Merging repairs forgetting cheaply**: SLERP at t = 0.7 kept 98.3% of instruction following with clinical gains (F9).

### G. Conformal prediction and uncertainty

- **Conformal selection reached report generation**: Conformal Alignment certifies which generated MIMIC-CXR reports to trust with FDR control (G1); SCoRE controls graded, asymmetric risk and handles covariate shift (G3).
- **The label decides what the guarantee means**: CheXbert agreement has no positive association with radiologist admissibility (ρ = −0.126), while GREEN reaches ρ = 0.700 (G2).
- **Class-conditional methods matured for many classes**: clustered CP keeps sets small when Mondrian CP explodes (set size 2.5 vs 354.4 at 10 examples per class, G4), and Interp-Q gives a knob for rare classes (G7).
- **Claim-level control works on any VLM** (G6), and sampling consistency gives black-box uncertainty for reports (G8).
- **The gap**: no paper gives class-conditional or worst-finding guarantees for generated chest X-ray reports (G takeaways).

### H. Agents and decision modules

- **Chest X-ray agents call specialist tools**, including a report generator (H1), and an 8B VLM trained with GRPO beats the GPT-4o-based MedRAX by 8.6 points on held-out ChestAgentBench (H4).
- **The closest blueprint, RadAgent (chest CT), calls the report generator first and then verifies the draft with other tools**, trained with GRPO and LoRA (H3).
- **Regulation now sets the design**: FDA's January 2026 CDS guidance treats any software that analyses the image as a device, and gives non-device examples that start from a radiologist's findings (H2).
- **Follow-up detection is an evaluable sub-task**: an attention BiLSTM reaches F1 0.979 on impressions, and GPT-4 reaches 0.969 on 2,000 MIMIC-CXR reports (H5).
- **Citations cut both ways**: physicians' resistance to wrong advice fell from 92% to 34.8% when it looked citation-supported (H8).

---
## 4. The proposed third paper

**Working title:** *CoRe-RGNet: Conformally Routed, RL-tuned chest X-ray report generation with worst-finding guarantees and clinician-approved next steps.* (The "…Net" name follows the group's MultiFusionNet / CNN-O-ELMNet / RL-ACRGNet line.)

**Pitch.** RL-ACRGNet showed that a frozen encoder, cached features and a two-phase "imitate, then reinforce" recipe can train a report generator on modest hardware. CoRe-RGNet keeps that recipe and fixes its three weaknesses. It sees better: frozen chest X-ray tokens instead of one pooled ImageNet vector. It is rewarded for being clinically right instead of for word overlap with the reference. And it knows when not to trust itself. A conformal module, built from the user's own worst-class theory, decides per finding what can be ruled in, ruled out or must be deferred. It sends confidently normal studies to a 0.8B writer with a guaranteed bound on how many abnormal studies can slip through, and it certifies drafts at a controlled false discovery rate. A small agent then turns the signed report into next-step options (follow-up imaging, tests, referrals) for the clinician to approve, calling the generator as a tool in research mode. Everything is designed to train with LoRA and critic-free group RL on one 24 GB GPU: the 2B writer is the safe choice there, while the 4B writer's RL is at the edge and unmeasured (section 6). The same code scales to larger GPUs. The paper's claims are measured against a re-implemented RL-ACRGNet on the ReXrank splits, with held-out LLM judges, a worst-drop retention audit and worst-finding coverage.

### 4.0 The whole system

```mermaid
flowchart TD
  IMG["Frontal + lateral chest X-ray<br/>+ indication text"] --> ENC["Frozen RAD-DINO, 86.6M<br/>518 px, blocks 3/6/9/12<br/>run once, cached"]
  ENC --> POOL["Attention pooling + cross-view fusion<br/>14 finding queries + 32 visual tokens"]
  POOL --> HEADS["Small heads: 14 findings,<br/>view, quality, devices"]
  HEADS --> CPF{"Conformal finding module<br/>rule-in / rule-out / defer per finding<br/>+ study-level abnormality gate"}
  CPF -->|"every finding ruled out"| SMALL["Small writer<br/>Qwen3.5-0.8B, distilled on-policy"]
  CPF -->|"abnormal or uncertain"| MAIN["Main writer<br/>Qwen3.5-4B + LoRA<br/>SFT, then group RL"]
  POOL -.->|"visual tokens"| SMALL
  POOL -.->|"visual tokens"| MAIN
  SMALL --> GATE{"Report-level gate<br/>FDR-controlled selection<br/>+ claim flags"}
  MAIN --> GATE
  GATE -->|"not certified, or critical finding deferred"| ESC["Escalation: MoE writer<br/>26-35B total, 3-4B active<br/>or radiologist full read"]
  GATE -->|"certified"| DRAFT["Draft with per-finding flags"]
  ESC --> RAD["Radiologist edits and signs"]
  DRAFT --> RAD
  RAD --> ADV["Next-step advice agent<br/>small LM + LoRA, tool-calling"]
  ADV -->|"research mode: generate_report tool"| MAIN
  ADV --> TOOLS["Tools: guideline lookup,<br/>follow-up detector, finding heads"]
  ADV --> OUT["Options: follow-up imaging, tests, referrals<br/>+ guideline name and version + unknowns<br/>or abstain"]
  OUT --> CLIN["Clinician approves or rejects"]
```

**Training follows the supervisors' phase pattern**, one script per phase, each reading the previous phase's cached output:

```mermaid
flowchart LR
  P0["P0 cache RAD-DINO<br/>tokens once"] --> P1["P1 train pooling + heads<br/>then freeze and re-cache"]
  P1 --> P2["P2 short LoRA SFT<br/>iterative, near on-policy"]
  P2 --> P3["P3 critic-free group RL<br/>clinical composite reward"]
  P3 --> P4["P4 retention repair<br/>adapter-scale sweep, CFA if needed"]
  P4 --> P5["P5 on-policy distillation<br/>into 0.8B writer + advice agent"]
  P5 --> P6["P6 calibrate on D_cal<br/>on CPU from cached scores"]
```

### 4.0.1 Which component serves which goal

| Goal | Where it lives in the design | Main evidence | Strength of evidence |
|---|---|---|---|
| (a) Smaller | Frozen 86.6M encoder; 0.8B writer for normal studies; 4B main writer; LoRA-only training | E1, D1, D2, B takeaways (CARE-X ≈4.2B > UniRG-CXR 9B; CXRMate-RRG24 0.2B > MAIRA-2 7B) | Strong, against the 7–9B leaders. RL-ACRGNet reports no parameter count (B table), so "smaller than RL-ACRGNet" cannot be claimed. |
| (b) Latest encoder and LLM | RAD-DINO; DINOv3 ConvNeXt as the modern-CNN ablation; Qwen3.5 hybrid decoder; MedGemma 2 / Gemma 4 as alternatives | E1, E2, E9, D1, D2, D3, D8 | Strong for the encoder; moderate for Qwen3.5 (model card only) |
| (c) MoE | Native-MoE escalation writer; MoE-LoRA ablation, including conformal hard routing between adapters | D1, D2, D6, D7; against: B-list (MoERad), F takeaways | Weak; framed as a tested hypothesis |
| (d) Better performance | Clinical composite reward; SFT then RL; multi-view input | A2, A4, A5, A7, A9, B5, E8 | Strong for the direction; the size of the gain must be measured |
| (e) Retention | LoRA; short, near on-policy SFT; RL for most adaptation; forward-KL and worst-k monitors; CFA; adapter-scale sweep | F2, F3, F4, F6, F9, A3, A6 | Moderate: text and VQA evidence, none on report generation (F gaps) |
| (f) Small models for trivial sub-tasks | Heads on cached features; 0.8B normal-report writer; follow-up detector; small verifier and retriever | E4, E6, D1, D9, F7, H5, H7, A-list (0.5B PRM) | Moderate |
| (g) Conformal decision module | Per-finding bands, triage bound, report-level FDR gate, built on the user's repo | G1, G3, G4, G5, G6, G7, brief | Strong theory; the application is new (G takeaways) |
| (h) Next-step advice, generator as a tool | Tool-calling agent; research mode calls `generate_report`; clinician sign-off | H1–H4, H6, H7, H8 | Weak on data (no public dataset, H gaps); clear on regulation (H2) |
| (i) Latest parameter-efficient RL | LoRA/DoRA on all linear layers; DAPO/Dr. GRPO loss with GDPO; TRL flags; no critic and no reference model | F1, F5, C2, C3, C4, C framework table, A4, A6 | Strong for text RL; radiology evidence in A4 and A6 |

### 4.0.2 The brief's design ideas, checked against the notes

| Idea (brief) | Verdict | Evidence | Where |
|---|---|---|---|
| Conformal triage gate: confidently normal studies to a small writer, abnormal or uncertain ones to the large (MoE) model, with a guaranteed bound on missed abnormals | **Keep, with two changes.** The bound is stated per finding and per study, relative to the labeller's labels. The "large" path is the tuned 4B dense writer and the MoE is an escalation step, because an untuned general model writes worse chest X-ray output than a tuned medical one | D2 (68% vs 49%; Gemma 4 E4B 74.2 vs MedGemma 2 4B 86.3), D4, D5, G2, G table, D gaps | 4.3 |
| Per-finding rule-in / rule-out / defer bands for rare findings | **Keep.** Rare findings need the calibration-size table, clusters with Bonferroni levels, and an "always defer" class | G4, G7, G table | 4.7 |
| A multi-term clinical reward replacing r2 | **Keep.** Normalise each term (GDPO), keep a small n-gram term, guard length, hold out the LLM judges | A2, A5, A7, A9, C4, B8 | 4.5 |
| Frozen chest X-ray encoder features instead of ImageNet DenseNet | **Keep**, and keep the patch tokens instead of one pooled vector | E2, E3, E4 | 4.1 |
| LoRA SFT, then RL | **Keep.** In one radiology study LoRA kept about 60% of full RL's GREEN gain (+1.2 vs +2.0; my arithmetic), so full RL is the upper-bound ablation | A2, A4, F1, F6 | 4.4, 4.5 |
| Retention measured by the worst held-out drop | **Keep**; it is F4's worst-k metric | F4 | 4.6 |
| Novelty: retention of SFT then LoRA-RL on a ≤8B chest X-ray VLM | **Supported** as an open gap | F gaps | 4.10 (C4) |
| Novelty: MoE-style adapters under RL | An open gap, but the evidence leans negative, so it is a pre-registered ablation, not a headline claim | F takeaways, B-list (MoERad) | 4.2 |
| Novelty: routing studies for report generation | **Supported** as an open gap | D gaps | 4.3 (C3) |
| Novelty: conformal guarantees inside an RL report generator | **Supported** for worst-finding guarantees on generated reports; feeding the bands back into the RL reward is an untested idea | G takeaways, C-list (C-GRPO) | 4.7 |

Every component below has the same shape: one line of intuition, then a table with Choice · Why · Alternative · Risk · Goals. Where notes disagree, the conflict and the recommendation sit in the "Why" row.

### 4.1 Image encoder

**Intuition.** The encoder is the eyes. RL-ACRGNet uses eyes trained on everyday photos and squeezes the whole picture into one number-vector; eyes trained on chest X-rays that keep the picture's grid of patches see the small findings that one vector loses.

| | |
|---|---|
| **Choice** | Frozen **RAD-DINO** ViT-B/14 (86.6M, MIT) at 518 px, giving a 37 × 37 grid of 768-d patch tokens plus a CLS token (E1). Both views go through the same encoder. Read tokens from blocks 3/6/9/12, as E4 did. Train an **attention-pooling module** with 14 finding queries (they become the finding heads) and 32 generic queries (they become the writer's visual tokens), with frontal tokens attending to lateral tokens when a lateral view exists (E5). Train it in phase P1 on finding labels, optionally with E5's image–indication contrastive loss, then freeze it and **cache its outputs**: 46 vectors of 768-d per view, about 70 KB per image at fp16, so about 27 GB for MIMIC-CXR-JPG's 377,110 images (my arithmetic from B Q4). The same cache feeds the writer, the triage gate and the conformal module, so all calibration reruns on CPU (brief, user convention). |
| **Why** | Frozen RAD-DINO beats a frozen natural-image DenseNet-121 by 92.26 vs 77.60 macro-AUROC on adults and 79.19 vs 56.11 on children, and even a fully fine-tuned DenseNet-121 reaches only 88.35 (E2). One pooled vector discards small lesions: nodule AUC is 0.836 from CLS but 0.964 from lesion patches, and on a controlled-perturbation panel CLS sits at chance, 0.500–0.524 (E3). Attention pooling over four depths reaches ≈0.864 mean AUROC vs ≈0.816 for a linear head on CLS, and the layer choice barely matters (blocks 9–12 ≈0.865, 3/6/9/12 ≈0.864) (E4). A fixed small token budget keeps the decoder cheap (32 tokens on one 16 GB T4, E5), whereas keeping all 1,369 tokens of three images would mean about 4.1k visual tokens (E8). The lateral view matters: pleural effusion F1 falls from 71.4 to 64.7 without it (E8). Frozen RAD-DINO plus a query adapter is also the encoder of CXRMate-2, a strong small RL report generator with public code (A4), and of MAIRA-2 (E8). Caching raw tokens instead would cost 2.1 MB per image per layer (E takeaways), about 3.2 TB for four layers of MIMIC (my arithmetic), which is why the pooled outputs are cached. **Conflict:** MedSigLIP's frozen probe is slightly higher (mean AUC 0.846 vs 0.836 in E3's text, 0.838 vs 0.830 on re-averaging) for 4.6× the parameters and a gated licence (E7), and CARE-X tops ReXrank with a general SigLIP2 encoder trained jointly with auxiliary heads (B3). **Recommendation:** RAD-DINO as the main encoder (open, small, independently benchmarked); MedSigLIP only where text alignment pays (section 4.5); the VLM's own vision tower as an ablation (section 4.2). |
| **Alternative** | DINOv3 ConvNeXt-T/B fine-tuned at 512 px, the best-evidenced modern CNN on chest X-rays (E9), as the "latest CNN" ablation. RDNet, a modernised DenseNet (22M, Apache-2.0, ImageNet-only, no chest X-ray evidence), as a "same family, modern" ablation (E-list). MedSigLIP-448 (E7). Ark+ is the strongest open supervised chest X-ray encoder in its own tests, but heavy, with weights on request (E-list). |
| **Risk** | Pooling trained on labels may drop details the writer needs, such as device positions or sizes; the ablation keeps the pooling trainable during SFT on a 2 × 2-pooled single-layer cache (about 0.2 TB for MIMIC, my arithmetic). RAD-DINO has no text alignment (E1). GRPO changes visual representations little (A-list and E-list: Zuo et al., 2611.29783), so if RL stalls the fix is on the encoder side. Cached features cannot be augmented afterwards (my inference): cache two or three augmented views per image or accept no augmentation. Higher accuracy did not reliably shrink subgroup gaps (E4), so subgroup audits are needed. |
| **Goals** | (a) frozen 86.6M encoder; (b) latest encoder; (d) better features; (e) a frozen encoder cannot forget, and heads trained now survive a later encoder swap through a linear map fitted on 4,096 unlabeled radiographs, at 0.987 of their AUROC (E takeaways, E-list: 2607.20274); (f) the heads are the cheapest sub-task models; (g) the heads supply the conformal scores. |

### 4.2 Decoder / VLM and MoE choice

**Intuition.** The writer turns visual tokens into sentences. The leaderboard says a well-trained 3–4B model beats untrained giants, so the parameter budget goes into training signal, not size; MoE enters where it is cheap and evidenced, and is tested where it is new.

| | |
|---|---|
| **Choice** | **Main writer: Qwen3.5-4B** (4.66B dense, Apache-2.0), used as a language model that receives the cached RAD-DINO tokens through a small trained projector, the pattern of MAIRA-2, CXRMate-2 and CXRG-SVLM (E8, A4, E5). LoRA r = 32, α = 32 on every linear layer of the language model; the projector is fully trained; thinking mode is off. If 4B RL does not fit 24 GB, fall back to Qwen3.5-2B (2.27B) with the same recipe. **MoE, in two places.** (1) Escalation writer: a native MoE VLM, either MedGemma 2 26B-A4B (25.2B total, 3.8B active, medical, gated) or Qwen3.6-35B-A3B (35.95B total, 3B active, 256 experts with 8 routed + 1 shared, Apache-2.0) (D1, D2); 4-bit inference on 24 GB, LoRA-RL only on a cluster. (2) A pre-registered **MoE-LoRA ablation** on the main writer: 4 LoRA experts with top-2 routing and the frozen base as the always-on shared expert (the Med-MoE and DeepSeekMoE pattern, D6, D7), plus a variant whose routing is the conformal triage decision itself ("normal" and "abnormal" adapters, hard-routed per study). |
| **Why** | Qwen3.5 is the most recent small family whose benchmarks note D read (later 2026 small VLMs such as Molmo3 or Granite-Vision-5.0 were checked for metadata only), with sizes from 0.8B to 9B plus a 35B-A3B MoE; its 4B card reports MMMU 77.6, SLAKE 76.1 and MedXpertQA-MM 42.9, above Qwen3-VL-30B-A3B (self-reported, D1). Its gated-attention layers remove the attention sink and train more stably (D8). Small RL-tuned models lead ReXrank (B takeaways). LoRA-GRPO works in radiology: on CXRMate-2, LoRA-GRPO adds +1.2 GREEN over SFT and full GRPO +2.0 (A4); REVA-PO trains LoRA on 3B and 7B Qwen2.5-VL (A6). Thinking off: in RadVLM with GRPO, RL helps but explicit thinking does not, and Med-R1's no-thinking variant generalises better (A-list), while Qwen3.5 thinks by default (D1). For MoE, inherit rather than train: DeepSeekMoE 16B matches LLaMA2 7B at about 40% of the compute (D6), and Med-MoE trains 2.0–3.6B-active medical MoE models on 24 GB RTX 3090s (D7); LoRA must cover MLP and MoE layers (F1). **Conflict over MoE:** the only MoE on ReXrank (MoERad) scores 0.726, below the 0.2B CXRMate-RRG24, and note B concludes "heads, not MoE" (B takeaways); note F finds that MoE-style adapters (LoRAMoE, MixLoRA, HydraLoRA, MoLE) have only SFT-era retention evidence and no RL or VLM tests, "not worth their complexity" (F takeaways); GSPO's claim to stabilise MoE RL is contested (C5, C6). On the other side, MedGemma 2's 26B MoE beats its 4B on CheXpert macro-F1, 51.2 vs 48.8 (D2). **Recommendation:** meet goal (c) where MoE is evidenced (the escalation writer) and test it where it is new (the MoE-LoRA ablation, a gap in F); never let the main claims depend on MoE winning. A negative result would still be the first test of MoE adapters under RL for report generation. |
| **Alternative** | MedGemma 2 E4B (8.0B stored, 4.5B effective, gated; strong chest X-ray classification but no report-generation metric on its card) (D2). Gemma 4 E4B, the Apache-2.0 route to the same architecture (D3). Qwen3-VL-4B, with mature tooling (D table, D-list). CheXOne (Qwen2.5-VL-3B, already GRPO-trained, the best open model at ≤3B on ReXrank) as a starting checkpoint that skips most SFT (B4). "Option A": Qwen3.5's own vision tower instead of RAD-DINO tokens, which stays on TRL's tested VLM path (TRL tests Qwen2.5-VL-3B; Unsloth has a Qwen3.5-4B vision GSPO notebook; C framework table). |
| **Risk** | Qwen3.5 has no technical report and all its numbers are self-reported; LoRA and RL tooling for Gated DeltaNet layers was not checked (D1). Feeding external visual embeddings to Qwen3.5 is untested (my inference). 4B RL with 16-bit LoRA sits at the edge of 24 GB: EasyR1 estimates 3B LoRA GRPO at 1 × 24 GB, and Unsloth's rule of "at minimum 4×" the parameter count gives about 19 GB for 4.66B (C framework table, F takeaways; my arithmetic), so measure in week one. MedGemma 2 is days old and gated (D2). A general MoE that is not tuned may write worse chest X-ray reports than the tuned 4B: Gemma 4 E4B scores 74.2 vs 86.3 for MedGemma 2 4B on MIMIC top-5 macro-F1 (D2), so on 24 GB escalation goes to the radiologist unless the MoE is medical or tuned. |
| **Goals** | (a), (b), (c), (d), (i). |

### 4.3 Small model for trivial cases, and routing

**Intuition.** Most chest X-rays are routine, and a routine normal report is formulaic. A small model can write it, as long as something guarantees that abnormal studies do not slip into the small model's queue. The router is that guarantee, and it is where the conformal module first earns its place.

| | |
|---|---|
| **Choice** | **Trivial sub-tasks go to small models:** finding scores, view, image quality and lines/devices come from heads on the cached RAD-DINO tokens, which cost almost nothing (E4), or from EVA-X-Ti/S (6M/22M) fine-tuned if a head is weak (E6). Normal-study reports come from **Qwen3.5-0.8B** with LoRA, built by on-policy distillation from the RL-trained 4B writer (D1, F7, F8). "Is a follow-up recommendation present?" goes to a small text classifier: an attention BiLSTM reached F1 0.979 on impressions (H5), an LSTM in the supervisors' own lineage. Sentence checking and reranking use a 0.5B process reward model (A-list: 2510.23217). Guideline retrieval uses a fine-tuned ColBERT retriever (H7). During RL, rewards come from encoder metrics, not LLM judges (B Q3). **The routing rule:** a study goes to the small writer only if (i) its study-level abnormality score is below a threshold calibrated on abnormal studies, (ii) every finding (or finding cluster) that passes the calibration-size rule sits in its rule-out band, and (iii) the view and quality checks pass. Everything else goes to the 4B writer; drafts that fail the report gate escalate (section 4.7). **The guarantee (my derivation, to be proven in the paper):** a study with finding k present can reach the small writer only if finding k was ruled out, so P(small writer \| finding k present) ≤ α_k for every singleton finding; for a clustered finding the bound holds for its cluster as a whole, which can hide one under-covered member (G table, row 3); and rule (i) gives P(small writer \| abnormal) ≤ α_A. Both bounds hold at once whatever the co-occurrence between findings, because the small-writer route is contained in every rule-out event. The high-probability (PAC) version over all findings needs the union bound, because co-occurring findings make the per-finding coverages dependent (G table, rows 1 and 3). |
| **Why** | "Normal is easy" has direct evidence: MedGemma's reports were equal or better than the original in 68% of normal vs 49% of abnormal studies (D2). Cascades and routers cut cost by up to 98% (FrugalGPT, D4) and 85% (RouteLLM, D5) in best cases, and about 2× to 5× in published systems (D-list: 2611.15911); cascade routing beats either alone (D-list: Dekoninck et al.). Savings scale with the share of normal studies times the small-to-large cost ratio, and the quality risk concentrates in abnormal studies wrongly accepted as normal (D takeaways), which is exactly what the bound controls. Small models suit narrow, repetitive calls (D9; its 10–30× serving-cost figure is a general claim). A chest X-ray-pretrained EVA-X-S (22M) beat a five-model ImageNet ensemble (macro-AUROC 0.828 vs 0.814) with a tenth of the parameters and about 7.8× less latency (E6). On-policy distillation reached 74.4% on AIME'24 for 1,800 GPU-hours, against 67.6% for 17,920 with RL (F7), and students of an RL-trained teacher keep their out-of-domain skills (relative OOD-change ratio 0.131 vs 1.998 with a base teacher, F8). **Conflict:** a router decides before generation (D5) and a cascade after it (D4); learned routers carry no guarantee and need preference labels that do not exist for chest X-rays (D5 caveat). **Recommendation:** a conformal router before generation (it skips the small pass on clearly abnormal studies) plus a conformal cascade after it (the report gate), which is cascade routing with guarantees. |
| **Alternative** | A learned RouteLLM-style router (D5); an LLM complexity rating as in MDAgents, which gained +11.8% average accuracy with moderator review and external knowledge (H9); learned deferral as in CoDoC, which cut false positives by 25% and clinician workload by 66% against UK double reading (H-list) — all three as baselines. No routing (the 4B writer for every study) is the main ablation. |
| **Risk** | The "normal" label comes from report labellers, whose agreement with radiologists is questionable (G2), so the bound is relative to those labels; validate on a radiologist-checked subset. A truly normal study can still get a wrong small-model report, which the report gate must catch. The share of studies routed small, and so the savings, is unknown until measured; the price of the guarantee is a conservative gate. Prevalence changes leave the per-finding bounds intact, but changes in how findings co-occur do not (G table, row 4). |
| **Goals** | (a), (f), (g); (c) as hard routing between experts at the system level; (d) as cost per study. |

### 4.4 SFT stage

**Intuition.** SFT teaches the format and vocabulary of a report; RL then sharpens what SFT taught. RL rarely creates skills the SFT model lacks (C7), so SFT sets the ceiling, but long SFT also causes most of the forgetting (F3), so keep it short and as close to on-policy as possible.

| | |
|---|---|
| **Choice** | LoRA SFT (r = 32, α = 32 on every linear layer of the language model; projector and pooling heads trainable; LR 1e-4 to 2e-4, inside F6's best LoRA range of 5e-5 to 5e-4) (F takeaways). Data: the MIMIC-CXR official training split plus ReXGradient-160K's 140k training studies, with CheXpert Plus as extra data or external test (B takeaways, B Q4). The prompt carries the indication text (E8). An auxiliary finding-label loss on the pooled queries (CARE-X's auxiliary heads, B3; REVA-PO's classifier-guided SFT, A6). For the last epochs, iterative on-policy SFT: regenerate drafts with the current model, score them with the RL reward and fine-tune on the best ones (F3). Select the checkpoint on D_design with a held-out clinical metric under length control, since selection by GREEN alone picked 2.51× longer reports where LC-GREEN picked 1.23× (A3). |
| **Why** | SFT before RL beats RL alone: 1/RadCliQ 1.110 vs 0.950 and RadGraph F1 0.267 vs 0.198 (A2). SFT "stabilizes the model's output format" so RL can work (F-list: Chu et al.). LoRA nearly matches full fine-tuning on instruction-style tasks (maths 0.594 vs 0.599; code 0.466 vs 0.416) and forgets less (retention score 0.510 vs 0.414 for code) (F6). SFT forgets far more than GRPO at similar gains (IFEval −27.8 vs −3.4 points for Llama-3.1-8B) (F3), and regenerating the SFT data each epoch shows mild to no forgetting (F3). **Conflict:** OraPO skips SFT entirely and reaches CheXpert Plus F1 0.341 from 1,000 studies, and adding interleaved SFT inside its RL loop cut F1 from 0.291 to 0.106 (A1); for tool calling, SFT on 400 or 4K examples scored below the untrained model (H6). **Recommendation:** SFT before RL for the writer, where data is plentiful and A2's evidence applies; never interleave SFT steps inside RL (A1), and use OraPO's DPO fallback when a group gets all-zero rewards; skip SFT for the tool-calling agent (section 4.8). |
| **Alternative** | Start from CheXOne and skip most SFT (B4). Full-parameter SFT on larger GPUs (section 6). SDFT self-distillation, which beat SFT on new-task accuracy and forgetting in its abstract, though a related method (SDPO) was unstable (F-list). Offline DPO or KTO after SFT as a cheap preference stage with no reward model: GREEN 0.249 → 0.328 with KTO on CheXagent and no alignment tax on six other chest X-ray tasks (A3), with PU-DPO treating unmentioned findings as unlabeled (A-list). |
| **Risk** | LoRA "learns less" (F6), so long reports may underfit; raise r to 64 if they do (F takeaways). Iterative SFT costs generation time, and reward-filtered data inherits the reward's flaws (F3 caveat). The licences of ReXGradient-160K and CheXpert Plus were not checked (B gaps). The MIMIC-CXR agreement says "the user will not share the data", so no API-hosted LLM may see MIMIC text (B Q4). |
| **Goals** | (b), (d), (e), (i). |

### 4.5 RL algorithm and reward

**Intuition.** In group RL the model writes several reports for the same image, and the better-than-average ones are reinforced. RL-ACRGNet needs a separate critic network to say what "average" means; group RL simply takes the average of the group, so the critic disappears. The reward must measure clinical truth, or the model learns to game word overlap, as RL-ACRGNet's opposite-finding example shows (brief).

| | |
|---|---|
| **Choice** | **Algorithm:** a group of G = 4–8 reports per image (our choice, not a tested value), adding images per batch before adding samples per image (C takeaways; C-list: 2612.07110). DAPO's token-level loss with clip-higher (ε_low 0.2, ε_high 0.28) or Dr. GRPO's mean-only baseline (C2, C3); GDPO per-term normalisation (C4); batch-level reward scaling; β = 0 by default, so no reference model sits in memory (C2). Under LoRA a KL anchor would not need one either: merge the SFT adapter into the base, and the policy with its RL adapter switched off is the SFT reference, at the cost of one extra forward pass (my inference). That makes the β = 0 vs KL-anchor ablation in section 5.4 cheap, and worth running, since note A's recipe keeps a KL anchor (A takeaways); FP32 logits at the LM head, zero-variance filtering, and retiring solved prompts (C5). In TRL: `loss_type="dapo"` (or `"dr_grpo"`), `epsilon_high=0.28`, `beta=0.0`, `multi_objective_aggregation="normalize_then_sum"`, `scale_rewards="batch"`, `peft_config`, `vllm_mode="colocate"` (C takeaways). **PEFT:** LoRA r = 32 (never below 16), α = 32, all linear layers, LR 1e-5 to 5e-5 (about 10× full-parameter RL rates), modest batches; DoRA if memory allows (F1, F5, F takeaways). **Stability:** validation-anchored policy reset (A6), OraPO's DPO fallback for all-zero groups (A1), entropy and forward-KL logging (F2), and a random-reward control run (C-list: Spurious Rewards). **Data:** start from a diagnostically diverse ~20% subset of the training studies (A5). **Reward:** the table below. |
| **Why** | A group baseline removes the value network, "another model of comparable size as the policy model" (C1). RL-ACRGNet keeps four networks in memory during RL (policy, value, reward network, old behaviour policy); DAPO keeps one (C algorithm table). Under the same reward, GRPO matches or beats SCST (GREEN 41.7 vs 41.5, A4). A composite reward, a KL anchor and two reward steps each matter, costing 2.4–11.4% of 1/RadCliQ when removed (A2). DAPO's fixes lift naive GRPO from 30 to 50 on AIME (C2); Dr. GRPO removes the length bias that TRL now calls "not recommended" (C3); GDPO keeps distinct reward mixes from collapsing into identical advantages (C4). Training on stale samples is a known failure mode (C-list: RFPO), which is why RL-ACRGNet's off-policy design is not carried over. **Conflict on KL:** DAPO, CISPO and TRL's default drop KL (C2, C framework table); UniRG-CXR keeps a KL anchor (0.03) to its step-1 policy to "preserve the gains" (A2); REVA-PO argues an EMA reference "is inherently vulnerable to reward hacking" and resets to the best validation checkpoint instead (A6); retention comes from on-policy data rather than KL (F3), and GRPO + KL still lost 36% on one held-out benchmark (F4). **Recommendation:** β = 0 plus validation-anchored resets; add a KL anchor only for a second reward stage built on a learned judge (cluster tier, as A2 did); use CFA, not KL, for retention (section 4.6). **Conflict on LoRA vs full RL:** LoRA matches full fine-tuning with the right LR in text RL (F1); in radiology, full GRPO gains +2.0 GREEN over SFT against +1.2 for LoRA-GRPO (A4); on maths RLVR, DoRA beats full, which beats LoRA (46.6 / 44.9 / 42.5, F5). **Recommendation:** LoRA or DoRA on 24 GB, full-parameter GRPO as an upper-bound ablation on the cluster, and report the gap. **Conflict on rank:** rank 1 has "more than enough capacity" for RL (F1), but rank 1 scored 40.5 vs 42.5 at rank 32 (F5), and rank 8 failed while rank 256 worked for ≤1.5B models (F-list: 2601.06677). **Recommendation:** r = 32, never below 16, with a 16/32/64 sweep as an ablation and the LR tuned per rank. On α, F1 uses α = 32 while F5 and F6 use α = 2r; keep α = 32 (F takeaways). |
| **Alternative** | SCST with the same reward, the cheapest baseline (A9, B5, A4). Offline DPO/KTO with no reward model in the loop (A3). MPO's preference-vector conditioning, which lets a clinician pick the trade-off between fluency and clinical F1 at inference (A8). CISPO as a robustness check (C5). A modern critic (VAPO) only with ample compute (C-list). An off-policy actor–critic in the RL-ACRGNet line would be novel, but must beat a GRPO baseline to be worth it (A takeaways). |
| **Risk** | No 2024–2026 RL-algorithm paper tests report-like rewards; all the evidence comes from maths, code or detection (C gaps). RL may mostly sharpen what SFT taught (C7). Reward hacking: verbosity (A3), template text (A5), exact-match rewards below SFT (A7), length tricks in detection (C8). Weighting misses above false alarms pushes towards over-reporting, as OraPO's P 0.24 vs R 0.83 shows (A1), so precision and recall are reported separately. GRPO-trained VLMs can repeat themselves until the token budget runs out (C-list: FT-GRPO), and GRPO's gains do not reach tail classes (C-list: TARS), which matters for rare findings. Random rewards still added 21.4 points on MATH-500 for one Qwen maths model (C-list: Spurious Rewards), hence the control run. No framework publishes wall-clock time for VLM + LoRA RL on one 24 GB GPU (C gaps). |
| **Goals** | (d), (i); (a) no critic and no reference model in memory; (e) on-policy RL forgets less. |

**The reward, with a firewall between what is optimised and what is reported.** RL-ACRGNet's r2 optimises the very metrics it reports (brief). CoRe-RGNet keeps two disjoint lists, so the headline numbers come from metrics the policy never saw.

| Term | What it checks | Evidence | Cost per report | Role |
|---|---|---|---|---|
| RadGraph F1 (entities + relations) | Clinical entities and their relations | A9 (CheXbert F1 44.8 → 62.2 with SCST), B5 (0.2B model at 0.887 on ReXrank), A2 | one encoder pass | **reward** |
| Asymmetric finding-label score | Per-finding agreement of labeller outputs; a missed positive costs twice a hallucinated one, following SCoRE's chest X-ray risk (type-I + ½ type-II) | G3, A5 | one encoder pass | **reward** |
| Sentence set-distance (Hausdorff) | Sentence-level meaning, order-free | A7 (CheXbert F1 0.515 vs 0.495 for SFT) | one frozen sentence encoder | **reward** |
| BLEU-2 at a small weight | Fluency guard | A5 (an F1-only reward gives BLEU-4 0.046; adding BLEU-2 at 0.25 gives 0.081) | trivial | **reward** |
| Length and format penalty | Stops verbosity hacking | A3, C2 (overlong shaping), C8 | trivial | **reward** |
| Image–report agreement (RL-ACRGNet's r1, modernised) | A reference-free check that the text matches the image, via a frozen image–text encoder such as MedSigLIP | brief (r1), E7, A4 | one encoder pass | **reward ablation** |
| Conformal consistency term | Agreement between the report's findings and rule-in / rule-out bands (section 4.7) fitted on D_design, not D_cal. If D_cal's bands shaped the writer, the report-level gate calibrated on D_cal would lose its guarantee, so the D_cal bands are fitted only after the writer is frozen (my inference) | G takeaways (gap) | free (cached) | **reward ablation (novelty)** |
| CRIMSON, GREEN / LC-GREEN | Clinically significant errors, judged by an LLM | B8, A3, B9 | 2–7 s | **held out** |
| RaTEScore, BERTScore, SembScore | Entity and semantic agreement | B9, B1 | one encoder pass | **held out** |
| 1/RadCliQ-v1 | Leaderboard composite | B1 | one encoder pass | held out, but marked "partly in reward" because it contains RadGraph |
| BLEU-4, METEOR, ROUGE-L | Continuity with RL-ACRGNet | brief | trivial | held out (BLEU-2 overlaps) |

Start with equal weights on the GDPO-normalised terms (my choice, untested) and tune them on D_design: REVA-PO's BLEU-4 reward beat its RadGraph reward on CheXpert F1 (0.506 vs 0.480), so weights cannot be assumed (A6). UniRG-CXR's published weights (BERTScore 0.370, SembScore 0.253, RadGraph 0.377) are the fallback default (A2, B2). The label and entity terms should score RL-ACRGNet's opposite-finding example as wrong, where r2 scored it higher (brief; my inference, to be checked as a unit test).

### 4.6 Retention strategy

**Intuition.** Teaching a model something new can quietly erase something old. The defences are to change the model as little as needed, to change it with its own outputs (on-policy) rather than with copied text, and to watch the worst loss rather than the average.

Retention here means three things: the VLM's general skills (instruction following, general VQA, OCR, grounding), chest X-ray skills this paper does not train (VQA, classification, grounding), and the SFT gains during RL.

| | |
|---|---|
| **Choice** | **Structure:** frozen encoder; LoRA rather than full fine-tuning; short, iterative SFT; RL for most of the adaptation (F2, F3, F6). **Primary retention metric: the worst held-out drop** (worst-1 and worst-3) on a fixed suite after every phase (base → SFT → RL → merge), plus the mean, plus a leave-one-task-out check of in-domain chest X-ray tasks (F4; F-list: IDRA protocol). **Monitors:** forward KL between the tuned and the base policy (F2). With LoRA the base is the same model with the adapter switched off, so the monitor costs no extra memory (F2, inference). In the RAD-DINO-prefix design, the LoRA sits on the language model shared with Qwen3.5's native vision path, so the general-skill suite runs through the native path with the adapter on and off (my inference). **Interventions, cheapest first:** (1) an end-of-training sweep of the adapter scale λ from 0.5 to 1.0, a linear merge that costs only evaluation (F9); (2) CFA during RL if any held-out drop exceeds about 10% (F4; the 10% threshold is note F's inference), at about 11% extra time per step; (3) on-policy distillation from the base model on general prompts (F7); (4) distil the small models from the RL-trained teacher, never from an SFT-only one (F8). |
| **Why** | At similar target gains, SFT drops IFEval by 27.8 points and GRPO by 3.4 (Llama-3.1-8B), and MMLU by 14.6 vs 0.2 (Qwen-2.5-7B); the protection comes from on-policy data, not from the KL term (F3). Forward KL predicts forgetting with R² 0.96 on a toy task and 0.71 for LLMs (F2). Averages hide collapses: GRPO on medical VQA cut one held-out benchmark of Qwen3-VL-2B by 67.4% (−36.0% with KL), while CFA held it to −0.3%; across nine domain × scale cells CFA kept the worst drop between 0.1% and 9.1%, while every baseline lost at least 36% somewhere (F4). Offline DPO on CheXagent left six other chest X-ray tasks unchanged (76.0 → 76.0; 82.2 → 82.2 for CheXagent-2) (A3). SLERP merging kept 98.3% of instruction following with clinical gains (F9). On-policy distillation lifted IF-eval from 79% to 83% after domain training (F7). **Conflict:** LoRA "forgets less" partly because it "learns less" (F6): CFA's LoRA baseline learned 3.9% of one task, yet still lost 38.2% on its worst benchmark in another cell (F4), and one 2026 study reportedly finds LoRA does not reduce forgetting during knowledge injection (F-list, UNVERIFIED). **Recommendation:** treat LoRA as the default adapter, not as the retention method; the worst-drop audit plus CFA is the retention method. MoE-style adapters might help retention (LoRAMoE kept world knowledge as SFT data grew, F-list; shared-and-private experts for continual instruction tuning, D-list: CoPre-MoE), but MoE transformers still forget (F-list, numbers UNVERIFIED), so this is measured in the MoE-LoRA ablation, not assumed. |
| **Alternative** | TIES or DARE merging (untested on medical VLMs, F-list). SDFT self-distillation (F-list). A replay mix: a 70/30 document/chat mix kept IF-eval at 79% (F7). EWC, of which CFA is a Gauss–Newton generalisation (F4). |
| **Risk** | CFA is a brand-new preprint with no replication (F4). The choice of held-out suite shapes the result, so fix it before training. The forward-KL fit is much weaker for LLMs than for the toy task (F2). All retention evidence comes from text or VQA; none comes from report generation (F gaps). |
| **Goals** | (e), (i); (c) through the MoE-LoRA ablation. |

### 4.7 Conformal decision module

**Intuition.** The heads give a probability for each finding. A conformal module turns each probability into a three-way decision — present (rule-in), absent (rule-out), not sure (defer) — with a promised error rate per finding, learned from a calibration set the model never trained on. The user's repo already proves this kind of promise for single-label classes; the work is to keep it true when one X-ray shows several findings at once, and to extend it to whole reports.

```mermaid
flowchart LR
  S["14 finding scores<br/>from cached heads"] --> T["Per-finding temperature<br/>fit on D_design"]
  T --> B["Per-finding bands<br/>rule-out threshold from positives<br/>rule-in threshold from negatives"]
  B --> R["Triage gate<br/>small writer only if all ruled out<br/>+ study-level abnormality gate"]
  B --> G["Report-level gate<br/>FDR among certified drafts"]
  G --> C["Claim flags per sentence"]
```

| | |
|---|---|
| **Choice** | **Layer 1, finding bands.** For each finding k, a rule-out threshold calibrated on positive D_cal patients bounds P(rule-out \| k present) ≤ α_k, and a rule-in threshold calibrated on negative patients bounds P(rule-in \| k absent) ≤ β_k; scores in between defer. Checking rule-out first keeps both bounds valid even if the two thresholds cross (my derivation). Findings with enough positive patients get singleton (Mondrian) thresholds; rarer ones are grouped by Clustered-PAC with Bonferroni levels; critical findings such as pneumothorax stay singletons when the counts allow; findings below the calibration-size rule that cannot be clustered are marked "always defer", which means the module makes no claim about them and the draft says so (G table, G takeaways). The worst-finding guarantee combines each finding's exact Beta law (the user's worst-class law) with a union bound instead of the independence product, or calibrates jointly with Learn-then-Test (G table, G-list). **Layer 2, triage gate:** section 4.3. **Layer 3, report-level gate.** Conformal Alignment selects which drafts to certify with FDR ≤ α among certified drafts: an alignment predictor is trained on D_design and its threshold set on D_cal (G1). Its features are the agreement between the N sampled reports (G8), token log-probabilities, and conflicts between the report text and the bands (a report that says "no effusion" while effusion sits in rule-in is never certified; H takeaways). SCoRE replaces it when the loss is graded and asymmetric, or at a second hospital (G3). Sentences get claim-level flags (G6). A draft that is not certified, or that has a critical finding in the defer band, escalates. **Validity rule:** patient-level four-way split — D_train (SFT and RL), D_design (all tuning, including reward weights, the alignment predictor, clusters, temperatures and Interp-Q's τ), D_cal (thresholds only, one study per patient), D_test (opened once) — asserted disjoint (brief, G2, G takeaways). |
| **Why** | Conformal selection certifies generated MIMIC-CXR reports with the realised FDR tight at target, and "hundreds of reference data suffice" (G1). The definition of "aligned" decides what the guarantee means: CheXbert agreement has no positive association with radiologist admissibility (ρ = −0.126), while GREEN reaches ρ = 0.700 (G2), so the alignment label is clinically weighted, uses GREEN as its automatic proxy, and is validated on a radiologist-labelled subset of D_design. Mondrian CP becomes unusable at about 10 calibration examples per class (set size 354.4 vs 2.5 for clustered CP, ImageNet), which supports the calibration-size rule (G4). Clustered CP falls back to the marginal threshold for tail classes (FracBelow50% 0.398 vs 0.389 for standard CP, G7), so rare findings need explicit handling. CRC gives multi-label FNR control but only on average over images, which common findings dominate (G5). Sampling consistency is a strong black-box uncertainty signal: rejecting the 20% most uncertain reports improves factuality by 10% (G8). |
| **Alternative** | Conformal sets of whole reports (CLM, SCOPE-Gen): on MIMIC-CXR, CLM needed 9.59–9.91 of 10 candidate reports for 0.70 coverage and failed to calibrate in 45–52% of random splits at one target level (G2, G-list), so it is not used. CRC average-FNR control (G5) and Interp-Q with its rare-class knob (G7) as baselines. CONRep, the closest applied two-level system, reports group differences rather than a controlled error rate (G9). Learned deferral, CoDoC (H-list), as the non-conformal baseline. |
| **Risk** | Every guarantee is relative to the labels used, and report labellers disagree with radiologists (G2). Guarantees are marginal over studies, not conditional on one image. Rare findings below the size rule raise the defer rate. Calibration can fail on some splits (G2), so report the failure rate over 100 random patient-level splits. Co-occurrence shifts across hospitals break the label-shift corollary (G table, row 4). CLARITY's evidence comes from one generator and 97 studies (G2). |
| **Goals** | (g); (a) by enabling safe routing; (h) by feeding the advice module's abstention; (d) by catching unsafe drafts. |

**The user's contributions in the multi-label, generative setting** (condensed from G's mapping table):

| Contribution | Role in CoRe-RGNet | What breaks | Fix |
|---|---|---|---|
| (1) Exact worst-class law | Each finding's realised miss rate has an exact Beta law, which gives the worst-finding guarantee | The product form needs independent, disjoint per-class calibration sets; one study is positive for several findings, scores are correlated, and the 14 findings do not partition the label space | Union bound P(min_k C_k < t) ≤ Σ_k P(C_k < t), valid under any dependence, or Learn-then-Test; or assign each calibration study to one finding (costs data); report the bound and the empirical worst finding on D_test |
| (2) Calibration-size rule | Counted per finding in positive patients; the rarest finding sets the total budget (≈ max_k n_k⁺ / prevalence_k) | Images are not exchangeable units: an MRI preprint calibrating on slices saw minority-class coverage SD 0.240 against ≈0.026 predicted by the Beta law (G-list: Millar et al.); at α = 0.1 a finding with fewer than 9 positive calibration cases gets an infinite threshold (G, my calc) | One study per patient in D_cal; merge rare findings into clusters or mark them "always defer"; never fall back silently to the marginal threshold (G4, G7) |
| (3) Clustered-PAC, δ_g = 1 − (1 − δ)^(1/G) | Groups rare findings so each group has enough positives; G4's score-quantile clustering builds the groups | The Šidák level assumes independent group events; co-occurring findings share studies across clusters; one under-covered finding can hide inside a cluster | Bonferroni δ_g = δ/G (δ = 0.1, G = 5: 0.0200 vs 0.0209); one cluster per study (for example, its rarest positive finding); critical findings as singletons; clusters chosen on D_design only |
| (4) Label-shift corollary and empty-set lemma | If only finding k's prevalence changes (ICU vs outpatient), its coverage is unchanged, so the worst finding still bounds any prevalence mix | A multi-label shift moves the whole 14-dimensional label vector; changed co-occurrence (pneumothorax with chest tubes in ICU) changes P(image \| Y_k = 1) itself; the empty set ("No Finding") is a valid answer, so "empty ⇒ abstain" fails | Weighted CP, or SCoRE's covariate-shift and doubly robust calibration with estimated hospital likelihood ratios, plus per-site audits; the three-way bands and the report-level gate replace the empty-set trigger |
| (5) Audits of APS, RAPS, SAPS, Mondrian, ACI, weighted CP | The audit protocol (per-class and worst-class coverage and set size under shift) carries over, as do Mondrian, weighted CP and ACI, with radiologist sign-off as ACI's feedback | APS, RAPS and SAPS rank mutually exclusive softmax classes, but a finding head is 14 independent sigmoids; ACI gets very sparse feedback on rare findings | Per-finding binary scores (1 − p_k on positives) with CRC FNR/FDR control; prevalence-adjusted thresholds (G7's PAS idea); audit the gate's realised FDR (G1, G3) and the claim error (G6) per hospital and per finding; report FracBelow50% and UnderCovGap (G7) |

**What each function in the user's repo becomes** (the changes are my design, following the fixes above):

| Function (brief) | New role | Change needed |
|---|---|---|
| `conformal_quantile` | Threshold for each band and for the study-level gate | None: apply it to positives for rule-out and to negatives for rule-in |
| `mondrian_quantiles` | Per-finding, label-conditional thresholds | Condition on Y_k = 1 or Y_k = 0 per finding; one study joins several findings' calibration sets |
| `mondrian_quantiles_pac`, `pac_k` | PAC rule-out thresholds | Per-finding δ_k = δ/K for a statement that holds for all findings at once |
| `group_quantiles`, `cluster_classes` | Clustered-PAC for rare findings | Bonferroni instead of Šidák; clusters fit on D_design; a singleton option for critical findings |
| `build_sets_grouped` | Builds the per-finding bands | Return rule-in / rule-out / defer instead of a set |
| `weighted_thresholds`, `bbse_weights`, `label_shift_sets` | Second hospital, ICU vs outpatient | Per-finding binary prevalence estimates (my inference); weighted CP or SCoRE when co-occurrence shifts |
| `aci` | Online updates from radiologist sign-off | Use on the study-level gate, where feedback is dense; keep rare-finding bands offline |
| `worst_class_law` | Worst-finding guarantee | Union bound by default; the product form only when calibration sets are made disjoint |
| `n_per_class_needed` | Calibration budget | Count positive patients; output the singleton / cluster / always-defer table |
| `empty_rate_lower_bound` | No direct role | Its trigger no longer means abstain; a defer-rate analogue is an open question (my inference) |
| `label_shift_coverage` | Invariance under a single finding's prevalence shift | Valid only while P(image \| Y_k = 1) is stable; audit per site |
| `fit_temperature` | Per-finding temperature on D_design | It does not move a single finding's threshold (a monotone map), but it matters wherever scores are pooled across findings, as in clusters and the study-level score (my inference) |
| `worst_class_gap`, class-conditional coverage | Worst-finding gap; per-finding sensitivity and specificity | Add FracBelow50%, UnderCovGap (G7), the gate's realised FDR (G1) and the defer rate |

**Conformal guarantees inside the RL loop (novelty candidate).** During RL, an optional reward term pays the writer for agreeing with the bands (thresholds fitted on D_design, for training only), teaching it to state what the certified heads support. After training, every threshold is recalibrated on the untouched D_cal, so the guarantees remain valid under the user's validity rule. Two related ideas in the notes support the direction without doing it: C-GRPO uses conformal stopping rules for adaptive rollout budgets with a finite-sample guarantee (C-list, NeurIPS 2026), and a MICCAI 2026 paper adds an inference-time precision/recall knob to group-relative training (A-list, abstract only).

### 4.8 Next-step advice module

**Intuition.** After a report is signed, someone still has to decide what happens next: another image, a test, a referral. The module drafts those options, names the guideline each one comes from, says what it does not know, and leaves the decision to the clinician. It never prescribes treatment and never acts on its own (brief, user decision of 2026-12-07).

| | |
|---|---|
| **Choice** | A small tool-calling agent (Qwen3.5-2B or the 4B writer's base, with LoRA), trained with GRPO straight from the instruct checkpoint (H6), in **two modes**. **Mode R (clinician-facing):** the input is the radiologist-signed report text plus structured context. The tools are `lookup_guideline(finding, context)` (retrieve, then select; H7), `detect_followup(report_text)` (H5) and a text finding extractor. The output is a list of options — follow-up imaging, tests, referrals — each with the guideline's name and "date or version", the inputs used, and the "knowns/unknowns … (e.g., missing, corrupted, or unexpected input data values)" that FDA's 2026 guidance asks for (H2). **Mode I (research only):** the agent may also call `generate_report(image) → {report, findings, bands, gate_decision, scores}`, which wraps the whole CoRe-RGNet writer stack as one schema-typed tool, together with the independent finding heads (H1, H3). Mode I measures how far draft-based advice agrees with signed-report advice and how well the agent uses tools; disagreement between the report text, the heads and an independent classifier is an abstention trigger (H1, H takeaways). **Output whitelist:** follow-up imaging, tests and referrals, as options; never medication, treatment or orders. A nodule seen on a chest X-ray yields "consider CT characterisation" as an option (clinical convention, not checked against a guideline text; H takeaways), while the interval within Fleischner's ranges stays with the clinician, because Fleischner covers nodules "Detected on CT Images" and its ranges leave room for discretion (H-list). Time-critical findings go out as urgent communication, not advice (H2, examples 26–27). **Abstention:** a per-recommendation conformal selection gate (one selection unit per recommendation; G takeaways, my inference, no paper does it), plus abstention on missing priors or history, on tool conflicts, and on weak retrieval support (H takeaways, H8). **RL reward:** ToolRL's format reward {0, 1} plus correctness in [−3, 3] from tool-name Jaccard, parameter-name overlap and exact value matches against gold traces (H6). No public dataset has such traces for this task (H gaps), so they must be built, and a radiologist-checked sample with its agreement rate reported (my inference), plus an outcome reward (follow-up need, guideline exact match), counted only on correct trajectories as in X-Ragent's accuracy gating (H4). |
| **Why** | MedRAX shows the interface: every tool is a class with a name, a description, an input schema and execution logic, and the report generator is one more tool (H1). RadAgent calls its report generator first and then checks and refines the draft with other tools, trained with GRPO and LoRA (r = 16, α = 32), gaining 5.8 macro-F1 points over the generator alone on chest CT (H3). An 8B chest X-ray VLM trained with GRPO beats the GPT-4o-based MedRAX on held-out ChestAgentBench (71.7 vs 63.1); it calls tools more on questions it would otherwise get wrong (64.9% vs 43.6%, a rescue-to-damage ratio of 3.15×), and its `view_check` validity gate blocks measurement on 24.5% of inputs (H4). GRPO without SFT lifts tool calling from 33.04 to 52.98 on BFCL for a 3B model and from 19.41 to 46.20 for a 1.5B model, while SFT on 400 or 4K examples scored below the untrained model (H6). A fine-tuned retriever reaches recall@10 of 93.9% and 81% exact-match selection on ACR Appropriateness Criteria (H7). Follow-up detection is well within reach of a small model (F1 0.979 on impressions; GPT-4 F1 0.969 on 2,000 MIMIC-CXR reports) (H5). **Conflict:** the goal asks the module to call the report generator as a tool, but under FDA's 2026 guidance any software that analyses the image fails Criterion 1 and is a device "whatever it outputs", whereas a module whose input is the radiologist-finalised report and whose output is guideline-based follow-up options matches FDA's non-device examples (H2). **Recommendation:** use the tool in research mode, and regenerate the clinician-facing advice from the signed report text; the paper must not call the full pipeline "non-device CDS" (H2 caveat). |
| **Alternative** | A training-free ReAct agent in the MedRAX style on a local model (H1). A 14B orchestrator in the RadAgent style on the cluster tier (H3). A rule-based guideline engine as the non-learned baseline (my suggestion). Learned deferral (CoDoC, H-list) as the abstention baseline. |
| **Risk** | No public chest X-ray dataset pairs findings with guideline-correct next steps, and whether H5's MIMIC-CXR labels are released is unconfirmed (H gaps), so a small annotated set must be built. No verified paper trains a tool-calling agent on a single 24 GB GPU (H gaps). FDA's guidance is US-only and nonbinding; the EU MDR Rule 11 class is UNVERIFIED (H-list). Citations raise acceptance of wrong advice: physicians' resistance to it fell from 92% to 34.8% (H8; the domain is not stated as radiology). X-Ragent's design needs a 27B knowledge server that does not fit 24 GB (H4), so evidence lookup is retrieval over guideline text instead. The Parkland LLM follow-up agent is UNVERIFIED (H-list). |
| **Goals** | (h), (f), (g), (i). |

### 4.9 Inference

**Intuition.** Spend compute where the risk is: almost nothing on clearly normal studies, more on hard ones, and a few extra samples that do double duty — picking the best draft and measuring how sure the model is.

| | |
|---|---|
| **Choice** | (1) Run RAD-DINO once per view, then the heads and the bands. (2) Triage. The small writer decodes greedily. The main writer samples N = 4 reports, keeps the best by sentence set-distance against the other samples or by the 0.5B process reward model (A7, A-list), and passes the same N samples to the report gate as its consistency feature (G8): sample once, use twice (my inference). (3) Escalated drafts use the MoE writer, with a small Qwen3.5 model as the speculative-decoding drafter (D1, D-list). (4) The report gate certifies or defers; the radiologist edits and signs; the advice agent runs on the signed text. (5) Sign-off outcomes are logged as ACI feedback for the study-level gate (G table, row 5). |
| **Why** | Best-of-N selection with set-distance scores gives +16.4% BERTScore on average (relative), and mid-generation pruning cuts generated tokens by more than 50% (A7). Note A keeps RL-ACRGNet's value-guided lookahead only if it beats best-of-N reranking (A takeaways), and note C argues that RL already sharpens single-sample quality, so extra inference compute is better spent on reranking or the conformal module (C takeaways, C7). Speculative decoding is lossless: 2–3× on T5-XXL, up to 3.58× on VLMs, although draft acceptance drops from 46% to 22% on the most visually dependent tokens (D-list). NVIDIA has published Qwen3.5-0.8B/4B drafter checkpoints for a larger Qwen model (D1). |
| **Alternative** | Greedy decoding only (cheapest); beam search; RL-ACRGNet's value-guided lookahead beam search as a baseline; MPO-style preference vectors to choose an operating point at inference (A8). |
| **Risk** | N samples multiply the main writer's cost by N (my inference), which routing offsets by sending normal studies to a greedy small writer. A reranker from the same family as the reward can be exploited by the policy. Latency has not been measured anywhere for this stack. On 24 GB, a 35B-A3B MoE in 4-bit (about 20 GB, D table) cannot sit beside the 4B writer in bf16 (about 9.3 GB, my arithmetic), so escalation runs as a separate batched pass. |
| **Goals** | (a), (d), (g). |

### 4.10 The concrete paper plan

**Contributions, in priority order.** If the page limit forces a cut, C2 and C3 are the novelty core, C1 is the vehicle, C4 is a strong secondary result, and C5 can move to a companion paper.

| # | Contribution | Claim to test | Main evidence of novelty |
|---|---|---|---|
| C1 | CoRe-RGNet: RL-ACRGNet's frozen-encoder, cached-feature, phased design rebuilt with a chest X-ray encoder, a small hybrid LM, critic-free group RL and a firewalled clinical reward | Beats the re-implemented RL-ACRGNet and an SCST + RadGraph baseline on held-out CRIMSON and GREEN; 1/RadCliQ-v1 above 0.887 at ≤1B and above 1.02 at 3–4B (B takeaways) | No 2025–2026 paper extends RL-ACRGNet's line (A) |
| C2 | Multi-label conformal module with worst-finding guarantees | Empirical worst-finding miss rate within the union-bound prediction on D_test and across 100 calibration splits | None found for generated reports (G takeaways) |
| C3 | Conformally guaranteed small/large routing | Per-finding and per-study missed-abnormal bounds hold, at a measured cost saving | No routing study on medical report generation (D gaps) |
| C4 | Retention audit of SFT → LoRA-RL on a ≤8B chest X-ray VLM, with MoE-LoRA under RL | Worst held-out drop of the full recipe below that of SFT-only and plain GRPO | Not measured anywhere (F gaps) |
| C5 | Next-step advice with the generator as a tool, and a signed-report mode aligned with FDA's 2026 examples | Tool-call accuracy, retrieval recall, abstention quality, and clinician acceptance with planted wrong advice | No dataset or paper (H gaps) |

**The ablation ladder from the baseline** gives the "successor" story one change at a time:

| Rung | Change from the previous rung | What it isolates |
|---|---|---|
| R0 | RL-ACRGNet re-implemented on the ReXrank splits (DenseNet GAP, two LSTMs, actor–critic, r1 + r2, lookahead beam) | The fair baseline |
| R1 | Frozen RAD-DINO patch tokens with attention pooling instead of the GAP vector | The encoder (E2, E3, E4) |
| R2 | Critic-free group RL instead of actor–critic, same reward | The RL algorithm (C1–C4) |
| R3 | The firewalled clinical composite instead of r1 + r2 | The reward (A2, A9) |
| R4 | Qwen3.5-0.8B / 2B / 4B with LoRA instead of the LSTMs | The decoder (D1) |
| R5 | Conformal module and routing | Safety and cost (G, D) |
| R6 | Advice agent | The decision module (H) |

**Milestones, with go/no-go gates** (no dates, because compute is unknown; brief):

| Milestone | Work | Gate before moving on |
|---|---|---|
| M0 | Ask the authors (the supervisors' group) for RL-ACRGNet's code and splits; build the patient-level four-way split with an assert; install RadEval; reproduce R0 | R0 runs end to end; any gap to the paper's numbers is documented |
| M1 | Cache RAD-DINO tokens; train the pooling heads; run R1 | Heads clearly beat the GAP-DenseNet heads on D_design |
| M2 | SFT for 0.8B, 2B and 4B; profile memory and step time on 24 GB | The 4B fits, or the plan switches to 2B |
| M3 | RL: reward unit tests (the flipped-finding report must score lower), a random-reward control, rungs R2–R4 | Held-out CRIMSON and GREEN improve over SFT and over the SCST baseline |
| M4 | Retention suite, CFA, adapter-scale sweep, MoE-LoRA ablation | Worst-drop table complete |
| M5 | Conformal module on cached scores (CPU): size table, bands, triage, report gate, 100 random splits | Guarantees hold on D_design simulations before D_test is opened |
| M6 | Distil the 0.8B writer; routing cost–quality curves | Missed-abnormal bounds hold at a useful small-writer share |
| M7 | Advice agent, small annotated set, reader study | Ethics approval and annotators in place |
| M8 | Open D_test once; submit to ReXrank; generate every paper number by script | `results/numbers.tex` regenerates from scripts |

---
## 5. Evaluation plan

### 5.1 Datasets and splits

| Dataset | Role | Split used | Access | Note |
|---|---|---|---|---|
| MIMIC-CXR-JPG v2.1.0 (377,110 JPGs, 227,827 reports) | Main training data; official test = D_test | Official split file `mimic-cxr-2.0.0-split.csv.gz`; D_design and D_cal carved from training patients; the test reported on ReXrank's 2,347 findings studies | Credentialed; CITI training; the agreement forbids sharing the data, so no API-hosted LLM may see it | B Q4, B1 |
| ReXGradient-160K | Extra training data (140k train); 10k validation; 10k public test; 10k private test via ReXrank | Given split | Hugging Face; licence not checked | B Q4 |
| IU-Xray | External test | R2Gen split (590 studies), plus the Nguyen et al. (2021) split only to reproduce RL-ACRGNet | Public | B1, brief |
| CheXpert Plus | External test | ReXrank's 200-study validation set | Stanford AIMI; licence not stated | B Q4 |
| PadChest-GR (4,555 studies with sentence-level boxes) | Optional grounding check | — | BIMCV, on request | B Q4 |
| Retention suites | General VQA, OCR/documents, grounding, non-chest-X-ray medical tasks; chest X-ray tasks (CheXalign's six tasks, ReXVQA) | Fixed before training | Mostly public | F4, A3, B1 |
| ChestAgentBench (2,500 questions from 675 cases) | Held-out tool-use benchmark for the agent | — | Public | H1 |
| Follow-up recommendation labels (2,000 MIMIC-CXR reports) | Advice sub-task | — | Release unconfirmed | H5 |
| Radiologist-labelled subset (about 100 studies) | Admissibility labels for the report gate; metric validity | Inside D_design | To be built | G2 |

**The split rule from the user's repo applies unchanged, by patient.** D_train (SFT and RL), D_design (every tuning decision), D_cal (thresholds only, one study per patient), D_test (opened once), asserted disjoint in code (brief, G2).

### 5.2 Metrics, clinical first

| Tier | Metrics | Role |
|---|---|---|
| 1. Held-out clinical (headline) | CRIMSON; GREEN and LC-GREEN; RaTEScore | Never in the reward (B8, B9, A3) |
| 2. Clinical, partly in the reward (marked) | RadGraph F1; CheXbert precision, recall and F1, micro and macro, over 14 and 5 labels | Reported with a marker; precision and recall separately (A1, B7) |
| 3. Leaderboard composite | 1/RadCliQ-v1, SembScore, BERTScore | For ReXrank comparability (B1) |
| 4. Continuity with RL-ACRGNet | BLEU-1 to BLEU-4, METEOR, ROUGE-L; BLEU-2 for ReXrank | Lexical only (brief, B Q1) |
| 5. Safety | Per-finding miss rate on positives; defer rate; FDR among certified drafts; share routed to the small writer | Section 5.5 |
| 6. Efficiency | Total, active and trainable parameters; peak VRAM; GPU-hours per phase; latency per study; cost per 1,000 studies | Goal (a) |

All text metrics come from one versioned RadEval install (B9) plus the `crimson-score` package (B8), and the same code scores every baseline.

### 5.3 Baselines

| Baseline | Why it is there | How it is run |
|---|---|---|
| **RL-ACRGNet, re-implemented (R0)** | The predecessor; its published IU-Xray numbers cannot be compared (section 2.3) | Same splits and metric code; its paper numbers quoted separately, labelled "own split" |
| CXRMate-RRG24 (0.2B; SCST with a RadGraph reward) | Same family as RL-ACRGNet, with a clinical reward | Public weights (B5) |
| SCST + clinical reward on the R1 model | Isolates group RL from the reward | Our run (A9, A4) |
| CheXOne (≈3B) | Best open model at ≤3B | Public weights (B4) |
| UniRG-CXR (9B) | Best open weights | Inference only (B2) |
| MedGemma 1.5 4B, MedGemma 2 E4B | Strong small medical models | Gated weights (B6, D2) |
| REVA-PO 3B | Same datasets and metrics as RL-ACRGNet, code public | Released code (A6) |
| MAIRA-2 (7B) | Official-test reference | Research licence (B7) |
| CXRMate-2 | A strong small RL model with code; uses priors | Separate "with priors" column (A4) |
| CARE-X, Deepwise-RG | Leaderboard leaders without weights | Quoted from ReXrank with a protocol note (B1, B3) |
| Routing baselines | No routing; a learned router; random routing at the same small-writer share; CoDoC-style learned deferral | Our runs (D5, H-list) |
| Conformal baselines | Marginal CP; CRC; clustered CP; Interp-Q; Conformal Alignment vs SCoRE; SCUQ uncertainty without a guarantee | Our runs on cached scores (G1, G3, G4, G5, G7, G8) |
| Advice baselines | A rule-based guideline engine; a training-free MedRAX-style agent on a local model | Our runs (H1) |

### 5.4 Ablations, one per claimed component

| Component | Ablation | Deciding metric |
|---|---|---|
| Encoder | ImageNet DenseNet-121 GAP → RDNet → DINOv3 ConvNeXt at 512 px → RAD-DINO CLS → RAD-DINO patches + attention pooling → MedSigLIP; with and without the lateral view | Head AUROC on D_design; CRIMSON, GREEN |
| Token budget | 16 / 32 / 64 visual tokens; frozen vs trainable pooling | CRIMSON, GREEN, step time |
| Decoder | Qwen3.5 0.8B / 2B / 4B; RAD-DINO prefix vs native vision tower; Qwen3.5 vs Gemma 4 E4B or MedGemma 2 E4B | CRIMSON, GREEN, VRAM |
| MoE | Dense LoRA vs MoE-LoRA (4 experts, top-2, shared base) vs adapters hard-routed by the triage decision; escalation MoE on or off | Clinical metrics, rare-finding recall, worst-k retention |
| SFT | None (RL-only, as OraPO) / standard / iterative on-policy | Clinical metrics, worst-k retention |
| RL algorithm | Actor–critic (R0) / SCST / original GRPO / DAPO or Dr. GRPO + GDPO / CISPO; group size 4 vs 8; LoRA vs DoRA vs full (cluster); rank 16 / 32 / 64 | Clinical metrics per GPU-hour |
| Reward | r1 + r2 / n-gram only / clinical only / full composite; with and without the length guard; with and without the conformal consistency term; random reward | Held-out CRIMSON, GREEN; report length |
| Retention | β = 0 / KL anchor / validation reset / CFA / adapter-scale λ | Worst-1 and worst-3 drop |
| Routing | No routing / triage at α = 0.01, 0.05, 0.1 / learned router / random | Missed-abnormal rate vs cost |
| Conformal | Marginal / Mondrian / Clustered-PAC (Bonferroni vs Šidák) / Interp-Q; image-level vs patient-level calibration; union vs product bound | Worst-finding coverage, defer rate |
| Inference | Greedy / beam / value-guided lookahead / best-of-N | CRIMSON, GREEN, latency |
| Advice | Without vs with tools; without vs with conformal abstention; RL-only vs SFT then RL | Tool-call score, exact match, wrong-advice rate |

### 5.5 Conformal checks

- **Coverage per finding:** sensitivity of the rule-out band on positives against 1 − α_k, and specificity of the rule-in band on negatives against 1 − β_k.
- **Worst-finding coverage:** the empirical worst finding against the union-bound prediction from the worst-class law, plus FracBelow50% and UnderCovGap (G7).
- **Set size, in band form:** deferred findings per study, the overall defer rate, and the list of "always defer" findings from the size table.
- **Report gate:** realised FDR among certified drafts against the target, and the share certified (power) (G1).
- **Triage:** realised P(small writer | abnormal) and P(small writer | finding k), the small-writer share and the cost saved.
- **Stability:** the calibration-failure rate and the spread of coverage over 100 random patient-level D_cal splits (G2).
- **Shift:** calibrate on MIMIC-CXR and test on CheXpert Plus, IU-Xray and ReXGradient, with per-site worst-finding audits, with and without weighted CP (G table).
- **Exchangeability:** image-level vs patient-level calibration, to show the spread the MRI preprint warns about (G-list: Millar et al.).
- **Label validity:** on the radiologist-labelled subset, coverage measured against labeller labels vs radiologist labels (G2).

### 5.6 Retention checks

Fix the held-out suite before training: general VQA, OCR/documents, grounding and non-chest-X-ray medical tasks (F4), chest X-ray tasks (CheXalign's six, A3; ReXVQA, B1), and ChestAgentBench (H1). After each phase (base, SFT, RL, merge), report the mean drop, the worst-1 and worst-3 drops (F4), the forward KL to the base (F2) and the leave-one-task-out in-domain check (F-list: IDRA). Pre-register the 10% trigger for CFA.

### 5.7 Statistical tests

Run at least three seeds for every SFT and RL configuration, five where the budget allows (E2 used 3, A7 used 5). Give patient-clustered bootstrap 95% confidence intervals for every metric, following the user's repo (brief). Compare systems with paired bootstrap or permutation tests on the same studies and apply a Holm correction across headline metrics (G2 used Holm). Report conformal results as distributions over 100 random calibration splits (G2). Check metric validity with Kendall τ against the radiologist labels (B8, B9).

### 5.8 Reader study

Note H supports one directly: evaluate sign-off "with a reader study that includes deliberately wrong advice carrying citations" (H takeaways, H8). Precedents set the scale: three consultants rated 120 studies for CXRMate-2, with 45% of ratings "acceptable" (A4); one unblinded reader reviewed 306 MedGemma cases (B6); radiologists annotated 97 studies for CLARITY (G2); MAIRA-X used 600 studies (B-list). Proposed design: 2–3 radiologists and about 100–120 studies, stratified by normal/abnormal and by routing path. The tasks are (1) CLARITY-style admissibility of drafts, which also yields the report gate's labels; (2) blinded comparison of CoRe-RGNet, the re-implemented RL-ACRGNet and one strong baseline; (3) approval of next-step advice that includes planted wrong advice with citations; and (4) time to sign. It needs ethics approval.

---
## 6. Compute tiers

The user's compute is unknown, so the design must run end to end on one 24 GB GPU and show what larger hardware buys (brief). The memory figures below are the notes' estimates, not measurements, and must be profiled in milestone M2. The key trick for 24 GB is RL-ACRGNet's own: cache the encoder output, so no vision tower runs during RL rollouts (my inference).

| Phase or component | One 24 GB GPU | One 40–80 GB GPU | Multi-GPU cluster |
|---|---|---|---|
| Feature caching (RAD-DINO 86.6M, fp16 ≈ 0.17 GB) | Yes; about 27 GB of disk for the pooled cache (my arithmetic) | Same, faster | Can also cache raw multi-layer tokens (≈ 3.2 TB for MIMIC, my arithmetic) for trainable-pooling ablations |
| Heads and projector | Yes (E4's pooling head has 37.8M parameters; a smaller one suffices) | Yes | Yes |
| Main-writer SFT | Qwen3.5-4B or 2B with bf16 LoRA; bf16 LoRA works for dense models up to about 8B, QLoRA for 9B (D takeaways, estimates) | 4B–9B with bf16 LoRA; full fine-tuning of ≤2B | Full fine-tuning of 4B–9B |
| Main-writer RL | 2B with bf16 LoRA is the safe choice; 4B with LoRA is at the edge (EasyR1 estimates 3B LoRA GRPO at 1 × 24 GB and 1.5B full BF16 at 1 × 24 GB; C framework table); group of 4; vLLM colocated at 30% of memory (C framework table) | 4B with bf16 LoRA or DoRA, group of 8; 7–8B with LoRA (EasyR1 estimates 7B LoRA at 2 × 32 GB, so one 80 GB card should fit, my inference) | Full-parameter GRPO (A4: +2.0 vs +1.2 GREEN for LoRA); UniRG-CXR scale of 16 rollouts × batch 256 at 8B (A2); EasyR1 estimates full AMP 3B at 4 × 40 GB |
| Small writer (0.8B) by on-policy distillation | Yes: 4B teacher in bf16 (≈ 9.3 GB) plus 0.8B student (≈ 1.7 GB), my arithmetic | Yes | Yes |
| MoE escalation writer | 4-bit inference only, as a separate batched pass: 35B-A3B needs ≈ 20 GB in 4-bit, and 26B-A4B is "borderline" (D table); otherwise defer to the radiologist | 4-bit inference beside the 4B writer; fine-tuning still needs about 2 × 48 GB with QLoRA or more than 80 GB with bf16 LoRA (D takeaways) | LoRA-RL of the MoE with a sequence-level ratio (GSPO or SAPO), plus R3 routing replay if a separate engine produces rollouts (C takeaways, C-list), on verl or OpenRLHF |
| MoE-LoRA ablation | On 2B (four adapters); 4B if it fits | On 4B | Any size |
| Reward models (RadGraph, CheXbert, sentence encoder) | Yes, encoder-sized (B Q3) | Yes | Yes |
| LLM judges (light GREEN on Gemma-2B at 2–3 s per report; CRIMSON ≈ 4B) | Offline evaluation only (B9, B8) | Evaluation, plus a subsampled judge in the loop if wanted | Distil a judge into a small reward model, or add a second reward stage with a KL anchor of 0.03 as UniRG-CXR did (B Q3 inference, A2) |
| Conformal module | CPU, from cached scores (brief) | CPU | CPU |
| Advice agent | 2B with LoRA and GRPO; no paper has measured agent RL on 24 GB (H gaps) | 4B–7B with LoRA (ToolRL trained 1.5B–7B on 2 × A100-80GB, H6) | A 14B orchestrator as in RadAgent (8 × GH200, H3) |
| Seeds and sweeps | Three seeds of the main recipe; a reduced ablation set | Most ablations | The full ablation grid; ScaleRL-style sigmoid fits on short runs to compare recipes cheaply (C5) |

**Scaling rules from the notes.** With more GPUs, first add images per batch, then samples per image (C-list: 2612.07110). LoRA tolerates large batches poorly, and raising the rank does not close that gap (F1), so batch growth under LoRA must be watched. Move from TRL to EasyR1, verl or OpenRLHF only when the run needs several GPUs or MoE router replay (C framework table). The 24 GB tier can produce the whole paper at the 2B scale (and probably 4B; my inference); MoE fine-tuning, full-parameter RL and judge-based rewards are the parts that need the larger tiers.

---

## 7. Coding plan

### 7.1 The supervisors' patterns, modernised

The user wants "the same coding patterns as sir, but with modern and better techniques" (brief). Every row keeps the pattern and swaps the technique.

| Supervisor pattern (MultiFusionNet, RL-ACRGNet; brief) | Modern equivalent in CoRe-RGNet | Why |
|---|---|---|
| Flat top-to-bottom scripts with global constants (`batch_size = 32`, 224 × 224, `epochs = 100`) | Flat numbered scripts that load one `configs/default.yaml` at the top and then run top to bottom; no class hierarchy | Same readability; one place for constants, as in the user's conformal repo (brief) |
| `keras.applications` ImageNet backbone with every layer `trainable = False` | Hugging Face `microsoft/rad-dino` with `requires_grad_(False)`, `eval()`, under `torch.no_grad()` | E1, E2 |
| 224 × 224 inputs | 518 px for RAD-DINO; 512 px for DINOv3 ConvNeXt ablations | E1, E9 |
| Taps with `get_layer(name).output` at several depths | `output_hidden_states=True`, keeping blocks 3/6/9/12 | E4 |
| `MaxPooling2D` to align sizes, then `concatenate` along channels | Learned attention pooling with one query per finding across depths; 2 × 2 pooling only to shrink caches | E3, E4 |
| A small trained head on top of frozen features | Finding heads, projector and LoRA adapters remain the only trained parts | E4, F1 |
| Features computed once and cached (RL-ACRGNet) | Pooled RAD-DINO tokens cached to disk once; every later phase reads the cache; conformal analyses rerun on CPU | brief, E takeaways |
| `ImageDataGenerator` augmentation | Augment at caching time (two or three cached views per image) or not at all | my inference |
| Adam, lr 1e-4, batch 256 | The trainer's optimizer with LoRA rates of 1e-4–2e-4 (SFT) and 1e-5–5e-5 (RL), and modest batches | F1, F takeaways |
| Phased training (cross-entropy, then RL) | Phases P0–P6 (section 4.0), one script each, each saving its adapter | brief |
| "Epochs" that are probably steps | Log optimizer steps, samples seen and GPU-hours explicitly | brief |
| A separate test script | `08_evaluate.py` plus `paper_numbers.py`, which writes `results/numbers.tex`, so every number in the paper comes from a script | brief |
| Keras 2 / TensorFlow | PyTorch with transformers, PEFT, TRL and vLLM | Section 7.2 |

### 7.2 Framework choice: PyTorch and the Hugging Face stack

1. **The user's conformal repo is already PyTorch** (brief). One stack means one cache format, one test suite and no conversion layer between the generator and the conformal module. Install the conformal repo in editable mode and add the multi-label functions (section 4.7) there, with their own tests.
2. **Every chosen model ships as PyTorch / Hugging Face weights**: RAD-DINO (E1), Qwen3.5 (D1), MedGemma (D2), CXRMate-RRG24 (B5), CheXOne (B4), UniRG-CXR (B2).
3. **TRL's `GRPOTrainer` exposes every RL choice in this report as a flag**: the DAPO loss (default), `beta=0.0` (default), Dr. GRPO, CISPO, SAPO, GSPO through sequence-level importance ratios (`importance_sampling_level="sequence"`), GDPO through `normalize_then_sum`, LoRA through PEFT, QLoRA, and vLLM colocated on the training GPU (C framework table). Only 37 of 1,598 proposed RL methods reached any framework (C9), so staying inside TRL's flags avoids unmaintained custom code.
4. **There is a scale path without a rewrite**: EasyR1, verl or OpenRLHF for multi-GPU runs and MoE router replay (C framework table).
5. **The metrics are pip packages**: RadEval and `crimson-score` (B8, B9).
6. **Keras-style plainness is still possible where it helps**: the RL-ACRGNet re-implementation and, if TRL cannot take the external visual prefix, the main RL loop are short plain-PyTorch scripts; for a custom model, "a short GRPO/RLOO loop in plain PyTorch is less work than any framework" (C takeaways).

**Known friction.** TRL's tested-model list does not include Qwen3.5, Unsloth's vision RL turns off LoRA on the vision layers when vLLM fast inference is used, and Qwen2.5-VL learned only after about 60 steps in Unsloth's notes (C framework table). Staying on Keras 2 / TensorFlow would mean re-implementing the GRPO variants, LoRA/DoRA and vLLM sampling that the PyTorch stack provides as options.

### 7.3 Proposed folder layout (following the conformal repo's conventions)

```
coregnet/
├── configs/
│   └── default.yaml          # every constant: paths, seeds, image size, α and δ per finding,
│                             # LoRA rank and α, learning rates, group size G, best-of-N
├── src/
│   ├── data.py               # loaders; patient-level four-way split; assert disjoint
│   ├── features.py           # frozen RAD-DINO; multi-depth taps; cache read and write
│   ├── heads.py              # attention pooling; finding, view and quality heads; projector
│   ├── writer.py             # Qwen3.5 + LoRA; prompts; generation; best-of-N
│   ├── rewards.py            # RadGraph F1, asymmetric label score, set-distance, BLEU-2, length guard
│   ├── rl.py                 # TRL GRPO config; plain-PyTorch Dr. GRPO loop as fallback
│   ├── rlacrg.py             # RL-ACRGNet re-implementation: DenseNet GAP, LSTMs, actor–critic, r1 + r2
│   ├── retention.py          # forward KL, worst-k drops, CFA term, adapter-scale sweep
│   ├── route.py              # triage gate and escalation
│   ├── agent.py              # tools and the advice agent, modes R and I
│   └── evaluate.py           # RadEval and CRIMSON wrapper; worst-finding metrics; bootstrap CIs
│                             # (conformal.py, theory.py, calibrate.py: imported from the conformal repo)
├── scripts/
│   ├── 00_make_splits.py
│   ├── 01_cache_features.py
│   ├── 02_train_heads.py
│   ├── 03_sft.py
│   ├── 04_rl.py
│   ├── 05_distill_small.py
│   ├── 06_calibrate.py       # CPU only, from cached scores
│   ├── 07_train_agent.py
│   ├── 08_evaluate.py
│   ├── run_all.py
│   ├── sweep.py
│   ├── make_figures.py
│   └── paper_numbers.py      # writes results/numbers.tex
├── tests/                    # pytest
├── cache/                    # features, logits, sampled reports (git-ignored)
└── results/
```

**Tests that matter most** (pytest, in the style of the repo's 22 checks; brief): the patient-level split is disjoint; a finding with fewer than 9 positive calibration patients at α = 0.1 gets an infinite rule-out threshold (G, my calc); a simulation with co-occurring synthetic labels respects the union-bound worst-finding guarantee and the triage bound; the reward scores RL-ACRGNet's flipped-finding example below the correct report, and a longer report is not automatically better; group advantages have zero mean per group; the feature cache round-trips; and `results/numbers.tex` regenerates from scripts.

---
## 8. Risks and open questions

### 8.1 Risks

| Risk | Why it is real | Mitigation |
|---|---|---|
| The baseline cannot be reproduced exactly | RL-ACRGNet does not report beam size, λ, the ranking margin or the curriculum schedule; its 1,536-d features match no standard DenseNet; its "epochs" are probably steps (brief) | Ask the authors, who are the supervisors' group, for code and splits; otherwise document every guess and run both its split and the ReXrank splits |
| Published IU-Xray numbers mislead reviewers | RL-ACRGNet's IU-Xray B-4 0.276 is far above every standard-split result (A takeaways, B Q1) | Report the re-implemented baseline only, and explain the split difference in one paragraph |
| Guarantees are only as good as the labels | Report-labeller agreement has no positive association with radiologist admissibility (G2) | Clinically weighted labels; a radiologist-labelled subset; state every guarantee "with respect to" its label |
| 24 GB is not enough for the 4B writer's RL | No framework publishes VLM + LoRA RL time or memory on one 24 GB GPU (C gaps); the 4B sits at the edge (section 6) | Profile in M2; fall back to 2B; cached visual tokens; QLoRA during RL |
| Qwen3.5 tooling is immature | No technical report; LoRA/RL support for Gated DeltaNet layers unchecked; not on TRL's tested list (D1, C framework table) | Keep Qwen3-VL-4B or Gemma 4 E4B as drop-in fallbacks (D table, D3) |
| RL gains on report rewards are uncertain | Every RL-algorithm paper used maths, code or detection rewards (C gaps); RL mostly sharpens (C7) | Strong SFT; held-out judges; random-reward control; report best-of-N beside greedy (C7) |
| Reward hacking | Verbosity (A3), template text (A5), recall-heavy over-reporting (A1), gamed rubrics (A-list: RRI) | The firewall, length guard, precision and recall reported separately, LC-GREEN for checkpoint selection |
| The MoE goal does not pay off | MoERad (0.726) shows no leaderboard benefit (B-list); MoE adapters have no RL evidence (F takeaways) | MoE is a pre-registered ablation and an escalation option; a negative result is still reported |
| Rare findings defer too often | Fewer than 9 positive calibration patients at α = 0.1 gives an infinite threshold (G); clustering falls back to marginal thresholds in the tail (G7) | The size table; clusters chosen on D_design; ReXGradient for more positives; report defer rates honestly |
| Hospital shift breaks guarantees | Changed co-occurrence alters P(image \| finding) (G table, row 4) | Per-site audits; weighted CP or SCoRE's doubly robust calibration (G3) |
| Data access and licences | MIMIC-CXR forbids sharing, so no API judges (B Q4); ReXGradient-160K, CheXpert Plus and PadChest-GR licences were not checked (B gaps); MedGemma and MedSigLIP are gated (D2, E7); DINOv3 has a custom licence (E9) | Local judges only (CRIMSON's MedGemma judge, light GREEN); check every licence in M0 |
| Advice has no ground truth and a regulatory edge | No dataset of guideline-correct next steps (H gaps); any image-driven advice is a device under FDA's 2026 guidance (H2); EU MDR Rule 11 class UNVERIFIED; the EU AI Act Omnibus moved high-risk obligations for AI in regulated products to 2 Aug 2028 (H-list) | Signed-report mode; options, never orders; a small annotated set; the paper never claims "non-device CDS" |
| Automation bias | Citation-backed wrong advice cut physicians' resistance from 92% to 34.8% (H8) | Planted wrong advice in the reader study; flags for weak retrieval support |
| The field moves under the paper | CFA was 8 days old, MedGemma 2 and Qwen4 4 days old when the notes were written (F4, D2, D-list) | Re-run the literature check before submission, especially for worst-finding conformal guarantees on reports |
| Scope is too large for one paper | Five contributions (section 4.10) | The priority order in 4.10; C5 can become a companion paper |

### 8.2 Open questions for the user and the supervisors

- Will the supervisors share RL-ACRGNet's code and splits, and are they comfortable with PyTorch for the successor?
- What GPU is actually available, and for how long? This decides 2B vs 4B and whether MoE fine-tuning happens at all.
- May the model use the prior study and the indication? Both raise scores (B7, E8) but change comparability (A4).
- Which venue and page limit? This decides whether the advice module (C5) stays in.
- Are radiologists available for labels and the reader study, and is ethics approval feasible on the paper's timeline?
- Which guideline set defines the advice label space? Fleischner covers CT-detected nodules (H-list) and ACR Appropriateness Criteria map presentations to imaging orders (H7); a clinical collaborator must define what a correct next step is for chest X-ray findings.
- What α and δ per finding are clinically acceptable, and which findings count as critical singletons?
- Is "MoE-based" a hard requirement from the supervisors, or do the escalation MoE and the MoE-LoRA test satisfy it?
- Theory left open: a defer-rate analogue of the empty-set lemma, how much tighter Learn-then-Test is than the union bound for 14 correlated findings, and a per-recommendation conformal gate for advice (G takeaways: no paper does it).

---
## 9. Master paper table

### 9.1 Every kept entry from notes A–H

| ID | Short name | Year | Venue or preprint | Link | Theme | Use in our paper |
|---|---|---|---|---|---|---|
| A1 | OraPO | 2026 | CVPR 2026 | https://arxiv.org/abs/2509.18600 | A RL for report generation | DPO fallback for all-zero GRPO groups; evidence for RL with 1K studies on 24 GB-class GPUs; interleaved SFT hurts |
| A2 | UniRG-CXR | 2026 | preprint | https://arxiv.org/abs/2601.17151 | A | SFT-then-RL evidence; composite reward weights; KL anchor for a second reward stage |
| A3 | CheXalign | 2025 | ACL 2025 | https://arxiv.org/abs/2410.07025 | A | Offline DPO/KTO alternative; length-controlled checkpoint selection; no alignment tax |
| A4 | CXRMate-2 | 2026 | preprint | https://arxiv.org/abs/2604.18967 | A | Frozen RAD-DINO + adapter design; LoRA vs full GRPO; GRPO vs SCST; "with priors" baseline |
| A5 | DiTPO / DEER | 2026 | preprint | https://arxiv.org/abs/2603.04022 | A | Diverse 20% RL subset; token weights; an F1-only reward breaks fluency |
| A6 | REVA-PO | 2026 | ECCV 2026 (per arXiv comment) | https://arxiv.org/abs/2607.10147 | A | Validation-anchored reset; 3B baseline on the same datasets; reward weights must be tuned |
| A7 | SDR | 2026 | preprint | https://arxiv.org/abs/2606.00440 | A | Sentence set-distance reward; best-of-N reranking and pruning at inference |
| A8 | MPO | 2025 | AAAI 2025 (per arXiv comment) | https://arxiv.org/abs/2412.08901 | A | Multi-objective RL on one RTX 4090; clinician-selectable operating point |
| A9 | RadGraph reward | 2022 | Findings of EMNLP 2022 | https://arxiv.org/abs/2210.12186 | A | Origin of the RadGraph reward term; SCST baseline |
| B1 | ReXrank | 2024 (v2 2026) | preprint + leaderboard (https://rexrank.ai/) | https://arxiv.org/abs/2411.15122 | B State of the art and metrics | Main protocol and test sets; private-test submission |
| B2 | UniRG-CXR (same paper as A2) | 2026 | preprint | https://arxiv.org/abs/2601.17151 | B | Open-weight 9B baseline |
| B3 | CARE-X | 2026 | ML4H 2026 (PMLR 340) | https://proceedings.mlr.press/v340/porya26a.html | B | ≈4.2B leader; auxiliary heads; CRIMSON kept held out |
| B4 | CheXOne (first author UNVERIFIED) | 2026 | preprint | https://arxiv.org/abs/2604.00493 | B | Best open model at ≤3B; baseline and possible starting checkpoint |
| B5 | CXRMate-RRG24 (first author UNVERIFIED) | 2024 | BioNLP @ ACL 2024 shared task | https://huggingface.co/aehrc/cxrmate-rrg24 | B | 0.2B SCST + RadGraph baseline in RL-ACRGNet's family |
| B6 | MedGemma Technical Report | 2025 (v4 2026) | preprint per B6; Nature Medicine 32 (2026) per the journal ref in D2 and E7 | https://arxiv.org/abs/2507.05201 | B | Small medical baseline; base model of the CRIMSON judge |
| B7 | MAIRA-2 | 2024 | preprint | https://arxiv.org/abs/2406.04449 | B | Official-test reference numbers |
| B8 | CRIMSON | 2026 | preprint | https://arxiv.org/abs/2603.06183 | B | Held-out headline clinical metric |
| B9 | RadEval | 2025 | EMNLP 2025 System Demos (listing not opened) | https://arxiv.org/abs/2509.18030 | B | One versioned implementation of every metric |
| C1 | GRPO (DeepSeekMath) | 2024 | preprint | https://arxiv.org/abs/2402.03300 | C RL algorithms | Group baseline that removes the critic |
| C2 | DAPO | 2025 | NeurIPS 2025 | https://arxiv.org/abs/2503.14476 | C | Default token-level loss; clip-higher; no KL |
| C3 | Dr. GRPO | 2025 | COLM 2025 | https://arxiv.org/abs/2503.20783 | C | Length-unbiased loss for reports |
| C4 | GDPO | 2026 | technical report (preprint) | https://arxiv.org/abs/2601.05242 | C | Per-term normalisation of the composite reward |
| C5 | ScaleRL | 2025 | ICLR 2026 | https://arxiv.org/abs/2510.13786 | C | CISPO, FP32 logits, zero-variance filtering; GSPO divergence on MoE |
| C6 | GSPO | 2025 | preprint | https://arxiv.org/abs/2507.18071 | C | Sequence-level ratio for MoE RL |
| C7 | RLVR boundary | 2025 | NeurIPS 2025 (Oral) | https://arxiv.org/abs/2504.13837 | C | RL sharpens; SFT sets the ceiling; report best-of-N |
| C8 | VLM-R1 | 2025 | preprint | https://arxiv.org/abs/2504.07615 | C | GRPO on a 3B VLM generalises; length guard against hacking |
| C9 | Framework inclusion | 2026 | preprint | https://arxiv.org/abs/2610.28027 | C | Choose methods that are framework flags |
| D1 | Qwen3.5 small models | 2026 | model release (no report) | https://huggingface.co/Qwen/Qwen3.5-4B | D Small models, MoE, routing | Decoder family: 0.8B small writer, 4B main writer, 35B-A3B MoE |
| D2 | MedGemma 2 | 2026 | model card | https://developers.google.com/health-ai-developer-foundations/medgemma/model-card | D | Medical small/large MoE pair; "normal is easy" evidence |
| D3 | Gemma 4 | 2026 | preprint | https://arxiv.org/abs/2607.02770 | D | Apache-2.0 fallback architecture |
| D4 | FrugalGPT | 2023 | TMLR (year not confirmed) | https://arxiv.org/abs/2305.05176 | D | Cascade template |
| D5 | RouteLLM | 2025 | ICLR 2025 | https://arxiv.org/abs/2406.18665 | D | Learned-router baseline |
| D6 | DeepSeekMoE | 2024 | ACL 2024 | https://arxiv.org/abs/2401.06066 | D | Fine-grained and shared experts; loss-free balancing |
| D7 | Med-MoE | 2024 | EMNLP 2024 (main vs Findings not confirmed) | https://arxiv.org/abs/2404.10237 | D | MoE-LoRA template that trains on 24 GB GPUs |
| D8 | Gated Attention | 2025 | NeurIPS 2025 | https://arxiv.org/abs/2505.06708 | D | Rationale for the hybrid decoder |
| D9 | SLM agents | 2025 | preprint (position paper) | https://arxiv.org/abs/2506.02153 | D | Framing for small models on sub-tasks |
| E1 | RAD-DINO | 2025 | Nature Machine Intelligence | https://arxiv.org/abs/2401.10815 | E Vision encoders | Main frozen encoder |
| E2 | Adults-to-children encoder benchmark | 2026 | WACV 2027 (accepted, per arXiv comment) | https://arxiv.org/abs/2610.21809 | E | Evidence for dropping the ImageNet DenseNet |
| E3 | Small-lesion signal in pooled features | 2026 | preprint | https://arxiv.org/abs/2606.11606 | E | Keep patch tokens; perturbation test |
| E4 | Multi-layer attention pooling on RAD-DINO | 2026 | MICCAI 2026 FAIMI workshop | https://arxiv.org/abs/2608.19078 | E | Modern multi-depth fusion; finding queries |
| E5 | CXRG-SVLM | 2026 | Scientific Reports | https://www.nature.com/articles/s41598-026-77203-3 | E | Cross-view fusion and a 32-token budget on one GPU |
| E6 | EVA-X | 2025 | npj Digital Medicine | https://arxiv.org/abs/2405.05237 | E | Tiny chest X-ray ViTs for sub-tasks |
| E7 | MedSigLIP (MedGemma TR, same paper as B6) | 2026 | Nature Medicine (journal ref) | https://arxiv.org/abs/2507.05201 | E | Text-aligned alternative; image–report reward term |
| E8 | MAIRA-2 (same paper as B7) | 2024 | preprint | https://arxiv.org/abs/2406.04449 | E | Multi-view design; lateral-view ablation |
| E9 | DINOv3 on chest X-rays | 2026 | Communications Medicine | https://arxiv.org/abs/2510.07191 | E | Modern-CNN ablation; 512 px |
| F1 | LoRA Without Regret | 2025 | blog | https://thinkingmachines.ai/blog/lora/ | F PEFT and retention | LoRA recipe: all layers, 10× LR, modest batches |
| F2 | RL's Razor | 2025 | ICLR 2026 (Semantic Scholar venue) | https://arxiv.org/abs/2509.04259 | F | Forward-KL forgetting monitor |
| F3 | Retaining by Doing | 2025 | ICML 2026 | https://arxiv.org/abs/2510.18874 | F | On-policy data protects; iterative SFT |
| F4 | CFA | 2026 | preprint | https://arxiv.org/abs/2611.39202 | F | Worst-k retention metric; CFA penalty |
| F5 | PEFT for RLVR | 2025 | preprint | https://arxiv.org/abs/2512.23165 | F | DoRA over LoRA; avoid PiSSA; rank evidence |
| F6 | LoRA Learns Less and Forgets Less | 2024 | TMLR | https://arxiv.org/abs/2405.09673 | F | LoRA as the retention-friendly default; LR range |
| F7 | On-Policy Distillation | 2025 | blog | https://thinkingmachines.ai/blog/on-policy-distillation/ | F | Small writer by distillation; repair pass |
| F8 | OPDArena | 2026 | preprint | https://arxiv.org/abs/2610.25651 | F | Distil from an RL-trained teacher |
| F9 | Clinical merging | 2026 | preprint | https://arxiv.org/abs/2604.01538 | F | Adapter-scale sweep |
| G1 | Conformal Alignment | 2024 | NeurIPS 2024 | https://arxiv.org/abs/2405.10301 | G Conformal and uncertainty | Report-level FDR gate |
| G2 | CLARITY CP evaluation | 2026 | preprint | https://arxiv.org/abs/2611.10288 | G | Label definition; patient splits; calibration-failure reporting |
| G3 | SCoRE | 2026 | preprint | https://arxiv.org/abs/2603.24704 | G | Asymmetric graded risk; shift-aware calibration |
| G4 | Clustered CP | 2023 | NeurIPS 2023 | https://arxiv.org/abs/2306.09335 | G | Clustered-PAC baseline; support for the size rule |
| G5 | Conformal Risk Control | 2022 (v4 2025) | ICLR (year not confirmed) | https://arxiv.org/abs/2208.02814 | G | Multi-label FNR control baseline |
| G6 | ConfLVLM | 2025 | EMNLP 2025 (Semantic Scholar venue) | https://arxiv.org/abs/2502.20560 | G | Claim-level flags |
| G7 | Long-tailed CP | 2025 (v3 2026) | ICLR (probably 2026; not confirmed) | https://arxiv.org/abs/2507.06867 | G | Interp-Q, PAS and worst-class audit metrics |
| G8 | SCUQ-RRG | 2025 | NAACL 2025 Findings | https://arxiv.org/abs/2412.04606 | G | Consistency features for the report gate |
| G9 | CONRep | 2026 | Journal of Imaging Informatics in Medicine | https://doi.org/10.1007/s10278-026-02179-5 | G | Applied two-level baseline |
| H1 | MedRAX | 2025 | ICML 2025 (per repo) | https://arxiv.org/abs/2502.02673 | H Agents and decisions | Tool interface; ChestAgentBench |
| H2 | FDA CDS guidance 2026 | 2026 | FDA final guidance (nonbinding) | https://www.fda.gov/regulatory-information/search-fda-guidance-documents/clinical-decision-support-software | H | Constraint on the advice module's inputs and outputs |
| H3 | RadAgent | 2026 | preprint | https://arxiv.org/abs/2604.15231 | H | Generator-as-tool blueprint with GRPO and LoRA |
| H4 | X-Ragent | 2026 | preprint | https://arxiv.org/abs/2610.16811 | H | Accuracy-gated reward; validity gate |
| H5 | Follow-up detection at scale | 2025 | Radiology 317(2) | https://doi.org/10.1148/radiol.242167 | H | Follow-up sub-task and a small model for it |
| H6 | ToolRL | 2025 | preprint | https://arxiv.org/abs/2504.13958 | H | Tool-call reward; RL without SFT |
| H7 | ACR-AC multi-agent RAG | 2025 | preprint | https://arxiv.org/abs/2510.04969 | H | Retrieve-then-select guideline grounding |
| H8 | Citation false reliance | 2026 | preprint | https://arxiv.org/abs/2608.00817 | H | Planted wrong advice in the reader study |
| H9 | MDAgents | 2024 | NeurIPS 2024 (Oral, per repo) | https://arxiv.org/abs/2404.15155 | H | Complexity-routing baseline |

### 9.2 Supporting items from the notes' "checked, not kept" lists that this report cites

| Item | Note | Link | Used for |
|---|---|---|---|
| RL-ACRGNet | brief; B, C | https://arxiv.org/abs/2606.02035 | The baseline |
| Ren et al. 2017 | C-list | https://arxiv.org/abs/1704.03899 | Origin of RL-ACRGNet's actor–critic |
| SCST | C-list | https://arxiv.org/abs/1612.00563 | Critic-free baseline |
| LLaVA-Rad | B-list | https://arxiv.org/abs/2403.08002 | Section 2 numbers |
| Lingshu-7B | B-list | https://arxiv.org/abs/2506.07044 | Section 2 numbers |
| ReXrank entries without papers (Deepwise-RG, XONE, MedVersa, Libra) | B-list | https://rexrank.ai/ | Section 2 numbers |
| MoERad | B-list | DOI 10.1007/978-3-032-09569-5_35 | Evidence against MoE |
| MAIRA-X | B-list | https://arxiv.org/abs/2511.21735 | Reader-study scale |
| ReXGradient-160K | B Q4 | https://arxiv.org/abs/2505.00228 | Training data and private test |
| CheXpert Plus | B Q4 | https://arxiv.org/abs/2405.19538 | External test |
| PadChest-GR | B Q4 | https://arxiv.org/abs/2411.05085 | Grounding check |
| RadVLM + GRPO | A-list | https://arxiv.org/abs/2512.10691 | Thinking mode off |
| Med-R1 | A-list | https://arxiv.org/abs/2503.13939 | Thinking mode off |
| Sentence-level process reward model (0.5B) | A-list | https://arxiv.org/abs/2510.23217 | Small verifier and reranker |
| PU-DPO | A-list | https://arxiv.org/abs/2608.05341 | DPO with omission noise |
| Precision–recall controllable RRG | A-list (abstract only) | https://arxiv.org/abs/2606.21447 | Operating-point knob |
| RRI | A-list | https://arxiv.org/abs/2610.21040 | Gamed rubric rewards |
| Zuo et al., Beyond Language Optimization | A-list, E-list | https://arxiv.org/abs/2611.29783 | Encoder-side fix if RL stalls |
| R3 (Rollout Routing Replay) | C-list | https://arxiv.org/abs/2510.11370 | MoE RL stability |
| SAPO | C-list | https://arxiv.org/abs/2511.20347 | MoE loss option |
| MiniMax-M1 / CISPO | C-list | https://arxiv.org/abs/2506.13585 | Loss option |
| VAPO | C-list | https://arxiv.org/abs/2504.05118 | The case for a critic |
| ProRL | C-list | https://arxiv.org/abs/2505.24864 | KL with resets; counterpoint to C7 |
| Spurious Rewards | C-list | https://arxiv.org/abs/2506.10947 | Random-reward control |
| RFPO | C-list | https://arxiv.org/abs/2611.38446 | Off-policy degradation |
| Critical batch size | C-list | https://arxiv.org/abs/2612.07110 | Scaling rule |
| FT-GRPO | C-list | https://arxiv.org/abs/2612.06666 | Repetition risk |
| TARS | C-list | https://arxiv.org/abs/2611.37281 | Tail classes under GRPO |
| C-GRPO | C-list | https://arxiv.org/abs/2611.05591 | Conformal inside the RL loop |
| Cascade routing (Dekoninck et al.) | D-list | https://arxiv.org/abs/2410.10347 | Combining router and cascade |
| Smart Model Routing | D-list | https://arxiv.org/abs/2611.15911 | Realistic routing savings |
| Speculative decoding (Leviathan et al.) | D-list | https://arxiv.org/abs/2211.17192 | Lossless speed-up |
| MMFlash | D-list | https://arxiv.org/abs/2611.18482 | VLM speculative decoding limits |
| CoPre-MoE | D-list | https://arxiv.org/abs/2611.18417 | MoE for retention |
| RDNet | E-list | https://arxiv.org/abs/2403.19588 | "Same family, modern" CNN ablation |
| Ark+ | E-list | DOI 10.1038/s41586-025-09079-8 | Alternative encoder |
| Encoder convergence and linear maps | E-list | https://arxiv.org/abs/2607.20274 | Heads survive encoder swaps |
| SFT Memorizes, RL Generalizes (Chu et al.) | F-list | https://arxiv.org/abs/2501.17161 | SFT before RL |
| Plasticity vs. Rigidity | F-list | https://arxiv.org/abs/2601.06677 | Rank conflict |
| LoRAMoE | F-list | https://arxiv.org/abs/2312.09979 | MoE-LoRA retention evidence (SFT only) |
| SDFT | F-list | https://arxiv.org/abs/2601.19897 | SFT alternative |
| Denser ≠ Better | F-list | https://arxiv.org/abs/2607.01763 | Self-distillation instability |
| IDRA (Not as Specialized as You Think) | F-list | https://arxiv.org/abs/2611.38139 | Leave-one-task-out retention protocol |
| Multi-Head Attention and forgetting in MoE | F-list (numbers UNVERIFIED) | https://arxiv.org/abs/2602.12587 | MoE still forgets |
| Learning the Mechanism of Catastrophic Forgetting | F-list (UNVERIFIED) | https://arxiv.org/abs/2601.21577 | LoRA forgetting claim |
| Unsloth RL guide (vendor claims) | F takeaways | https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide | VRAM rule of thumb |
| Learn then Test | G-list | https://arxiv.org/abs/2110.01052 | Joint calibration of several risks |
| Conformal Language Modeling (CLM) | G-list | https://arxiv.org/abs/2306.10193 | Report sets, rejected |
| Millar et al. (MS, class-conditional CP) | G-list | medRxiv, PMC13193150 | Exchangeability warning |
| CoDoC | H-list | Nature Medicine 29:1814–1820 (2023) | Learned-deferral baseline |
| Fleischner Society guideline 2017 | H-list | PMID 28240562 | Interval discretion stays with clinicians |
| EU AI Act page | H-list | https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai | Regulatory context |

### 9.3 Counts

| Theme | Kept entries | Notes |
|---|---|---|
| A. RL and preference optimisation for report generation | 9 | Includes one 2022 origin paper (A9) |
| B. State of the art, leaderboards and metrics | 9 | B2 = A2, B7 = E8, and B6 is the same report as E7 |
| C. RL algorithms | 9 | |
| D. Small models, MoE and routing | 9 | Includes two model releases (D1, D2) and a 2023 origin (D4) |
| E. Vision encoders | 9 | |
| F. PEFT, retention and distillation | 9 | Includes two blog posts (F1, F7) |
| G. Conformal prediction and uncertainty | 9 | Includes 2022–2023 origins (G4, G5) |
| H. Agents and decision modules | 9 | Includes one regulatory guidance (H2) |
| **Total** | **72 entries = 69 unique works** | Three works appear under two IDs |

Supporting items cited from the "checked, not kept" lists: 52 (section 9.2).

---

**What this report did not check.** It adds no source beyond the notes, so every limitation the notes record carries over: Qwen3.5 and MedGemma 2 numbers are self-reported model-card figures (D1, D2); no memory or wall-clock figure for VLM + LoRA RL on one 24 GB GPU exists in the notes (C gaps); CRIMSON's latency is not measured (B8); and every "my inference", "my arithmetic" and "my derivation" above is reasoning that the paper must still prove or measure.
