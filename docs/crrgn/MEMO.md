# CRRGN: a small, conformally routed, RL-trained chest X-ray reporter that also says what to do next

**Working title.** *CRRGN: Conformally Routed Chest Radiology Report Generation with Worst-Finding
Guarantees and Reinforcement-Learned Next-Step Prescriptions.*

**One line.** Take the supervisors' recipe from RL-ACRGNet — freeze the encoder, cache the features,
imitate then reinforce, keep the new idea above the frozen backbone — and rebuild every block with a
2026 component, then add the two modules their paper leaves out: one that decides what the model may
*not* say, and one that turns a signed report into next-step options.

**What this memo is.** The round-3 design. It supersedes §4 of
`research/reports/RL radiology report generation survey.md` (which called the system CoRe-RGNet) and
carries forward the SFT and DeepSeek findings from `research/research_notes/RL report generation 2026
methods/`. Every claim has an ID pointing at [`papers/PAPER-LOG.md`](papers/PAPER-LOG.md).

---

## 0. What changed since the December 2026 memo

Five things. Each one changes work, not wording.

| # | Round 1 said | Round 3 says | Why |
|---|---|---|---|
| 1 | GRPO with DAPO or Dr. GRPO loss | The same loss, plus **G²RPO's mode-granularity bonus** and **SC-GRPO's self-conditioned weighting**, with **JANUSPO's asymmetric clip** for tool rollouts | GRPO loses up to 57% of active correct modes; a report writer's failure mode is exactly mode collapse into "no acute cardiopulmonary process" [R8, R12, R13] |
| 2 | SFT: plain cross-entropy, maybe ASFT | **NLL → measure mean token probability → NLL or ASFT**, with **EAFT's entropy gate** always on, and **EditGRPO** at the RL boundary | SFT loss choice is decided by the model's prior, and EAFT cuts general-skill loss at equal target score [S1–S4, S8] |
| 3 | Conformal module as an add-on after training | Conformal module **inside the loop as a reward term**, with **CAP-style learned abstention** on top of the static bands, and **SCoRE/StratCP** for the deferral arm | CAP reports +22.2% hallucination-detection AUROC and holds 90% coverage while learning per-instance risk; StratCP gives selection *and* deferral guarantees [C4, C5, C7] |
| 4 | Prescription module: "no public dataset, weak" | A **three-part task** (detect → retrieve → decide) with a rule-verifiable reward, so RL works without expert traces; plus **MedMT-RL**-style two-stage training | ConfGuide shows CRC-grounded arguments on chest X-ray multi-label decisions; LA-CDM shows calibrated confidence expressions can be *learned*; several 2026 agents show RL tool-calling at 4B [P1–P6] |
| 5 | MoE as a pre-registered ablation, expect negative | MoE as **routed LoRA experts** (not a new backbone), because routed PEFT experts cut forgetting to ~5% where baselines lose 20–50% | MedQwen's Sparse Spectral LoRA and MoPET both put MoE in the *adapter* space, which is where our 24 GB budget lives [M3, M4, M6] |

**What did not change.** The frozen chest X-ray encoder with cached tokens; the small/large router; the
four-way patient split; the firewalled reward; the worst-drop retention audit; the rule that advice is
generated from the *signed report text* and never from the image.

---

## 1. The system in one screen

1. **See once.** Frozen **RAD-DINO** ViT-B/14 (86.6M, 518 px) on frontal plus lateral. Attention-pool
   four depths into 14 finding tokens and 32 visual tokens. Cache the outputs once. This is
   MultiFusionNet's multi-depth fusion and RL-ACRGNet's feature cache, redone with chest X-ray eyes [V1–V3].
2. **Decide before writing.** A **multi-label conformal module** turns the 14 finding scores into
   rule-in / rule-out / defer per finding, with per-finding error rates and a study-level bound on
   missed abnormals. Confidently-normal studies go to the **0.8B writer**; everything else to the
   **2B or 4B writer** [C1–C8].
3. **Write small.** Main writer: **Qwen3.5-2B or 4B** with LoRA r=32 on every linear layer, fed by a
   trained projector. **Routed LoRA experts** (4 experts, top-2, frozen base as shared expert) are the
   MoE ablation, not a new backbone [M1–M6, D1].
4. **Train in three moves.** Short **ASFT** SFT → **group RL** (Dr. GRPO or DAPO loss, GDPO
   normalisation, G²RPO bonus, no critic, no reference model) on a clinical composite reward →
   **EditGRPO-style mixed groups** so all-zero groups still teach [S2, R1–R13].
5. **Certify or escalate.** A **conformal selection gate** certifies drafts at a controlled false
   discovery rate; anything uncertified, or with a critical finding deferred, escalates to the 26–35B
   MoE in 4-bit or straight to the radiologist [C1, C3].
6. **Prescribe, never order.** A small tool-calling agent takes the **radiologist-signed report text**
   and produces follow-up imaging, tests and referrals, each with its guideline and version, or
   abstains. Trained with **SFT on a trajectory mix, then GRPO only if a verifiable reward beats it** [P1–P8].

```mermaid
flowchart TD
  IMG["Frontal + lateral CXR<br/>+ indication"] --> ENC["Frozen RAD-DINO 86.6M<br/>518 px · blocks 3/6/9/12<br/>run once, cached"]
  ENC --> POOL["Attention pooling<br/>14 finding queries + 32 visual tokens"]
  POOL --> HEADS["Small heads:<br/>14 findings · view · quality · devices"]
  HEADS --> BANDS{"Conformal bands<br/>rule-in / rule-out / defer<br/>per finding + PAC over findings"}
  BANDS -->|"all ruled out<br/>and study score below bound"| SMALL["0.8B writer<br/>distilled, greedy"]
  BANDS -->|"abnormal or deferred"| MAIN["2B / 4B writer + LoRA<br/>ASFT then group RL"]
  POOL -.->|"visual tokens"| SMALL
  POOL -.->|"visual tokens"| MAIN
  SMALL --> GATE{"Conformal selection<br/>FDR-controlled certification<br/>+ claim flags"}
  MAIN --> GATE
  GATE -->|"uncertified or critical deferred"| ESC["Escalate: 26-35B MoE 4-bit<br/>or radiologist full read"]
  GATE -->|"certified"| DRAFT["Draft + per-finding flags"]
  ESC --> SIGN["Radiologist edits and signs"]
  DRAFT --> SIGN
  SIGN --> PRESC["Prescription agent<br/>signed text only · tool calling"]
  PRESC --> GUIDE["Tools: guideline lookup ·<br/>follow-up detector · finding extractor"]
  PRESC --> OUT["Options: imaging · tests · referrals<br/>+ guideline + version + unknowns<br/>or abstain"]
  OUT --> CLIN["Clinician approves or rejects"]
```

---

## 2. Encoder: frozen RAD-DINO, tokens not one vector

| | |
|---|---|
| **Choice** | RAD-DINO ViT-B/14, 518 px, both views through the same encoder. Read blocks 3/6/9/12. Attention-pool with 14 finding queries (which become the heads) and 32 generic queries (which become the writer's visual tokens), with frontal tokens attending to lateral tokens. Train in P1 on finding labels, freeze, cache: 46 × 768-d per view, ≈70 KB per image fp16 [V1–V3]. |
| **Why** | Frozen RAD-DINO beats a frozen ImageNet DenseNet-121 on macro-AUROC, 92.26 vs 77.60 on adults; even a fully fine-tuned DenseNet-121 (88.35) stays below it [V1]. Pooling to one vector destroys small findings: nodule AUC 0.836 from CLS vs 0.964 from lesion patches [V2]. Attention pooling over four depths reaches ≈0.864 mean AUROC vs ≈0.816 for a linear head on CLS [V3]. RL-ACRGNet's single 1,536-d GAP vector is the block being replaced. |
| **Alternative** | DINOv3 ConvNeXt-T fine-tuned at 512 px, the best-evidenced modern CNN on chest X-ray, as the "latest CNN" ablation. MedSigLIP-448 where text alignment pays. The VLM's own vision tower as an ablation. |
| **Risk** | Pooling trained on labels may drop device positions or sizes the writer needs; keep a 2×2-pooled single-layer cache so pooling can stay trainable during SFT. Cached features cannot be augmented afterwards: cache two or three augmented views. |
| **Cost** | 86.6M frozen, ≈27 GB of cache for MIMIC-CXR-JPG's 377,110 images at 70 KB each (my arithmetic). |

**Small-model sub-tasks ride on the same cache.** View, quality, lines/tubes, and a "follow-up
recommendation present?" text classifier are heads, not models. A chest X-ray-pretrained EVA-X-S (22M)
beat a five-model ImageNet ensemble (0.828 vs 0.814 macro-AUROC) at about 7.8× less latency, which is
the fallback if a head underfits [V4].

---

## 3. Writer: 2B or 4B, LoRA, routed experts as the MoE story

| | |
|---|---|
| **Choice** | **Qwen3.5-4B** (4.66B dense, Apache-2.0) as the main writer, **Qwen3.5-2B** (2.27B) as the 24 GB safe choice and the measured fallback. LoRA r=32, α=32, every linear layer; projector fully trained; thinking mode off. Escalation writer: MedGemma 2 26B-A4B or Qwen3.6-35B-A3B, 4-bit, separate pass. |
| **Why** | Small RL-trained models now lead: CARE-X ≈4.2B at 1.213 beats UniRG-CXR 9B at 1.18 on 1/RadCliQ-v1, and the 0.2B CXRMate-RRG24 at 0.887 beats MAIRA-2 (0.694) [W1, W3, W5]. A 1.99B model with 38.1M trainable parameters (1.91%) reaches ROUGE-L 0.3527 / METEOR 0.2744 on IU-Xray at 5.27 s per report on one GPU [W4] — the size regime this paper claims. MedGemma 4B shows a 500-fold compute advantage over the most expensive comparator at competitive accuracy [W8]. |
| **MoE, where it is evidenced** | **Routed LoRA experts, not a new backbone.** 4 experts, top-2 routing, frozen base as the always-on shared expert. MedQwen's Sparse Spectral LoRA reaches near-full-fine-tuning zero-shot classification with **339× fewer trainable parameters** and cuts sequential forgetting to **~5% where strong baselines lose 20–50%** across 23 medical datasets including report generation [M6]. MoPET routes between LoRA and BOFT experts and beats isolated per-domain adapters [M4]. A native MoE vision encoder at matched latency beats a 1.7× larger dense one [M5], and a 2M-parameter MoE outperforms models with 10–20× more parameters on MedMNIST [M2]. |
| **MoE, where it is not** | The only MoE entry on ReXrank (MoERad) scores 0.726, below the 0.2B CXRMate-RRG24. So MoE must never carry a headline claim. Report it as an ablation with a pre-registered hypothesis: routed adapters improve **retention** and rare-finding recall, not average quality. |
| **Risk** | Qwen3.5 has no technical report; all numbers self-reported. Feeding external visual embeddings into a hybrid Gated-DeltaNet decoder is untested. 4B + 16-bit LoRA RL sits at the edge of 24 GB: EasyR1 estimates 3B LoRA GRPO at 1 × 24 GB and Unsloth's "at minimum 4× params" rule gives ≈19 GB for 4.66B, so **measure in week one** and default to 2B. |

---

## 4. SFT: pick the loss from the model's own prior

The one real change from round 1. Full detail in [`techniques/SFT-2026.md`](techniques/SFT-2026.md).

**Procedure.**

1. **Align.** Projector + LoRA with plain NLL first. Before alignment the model has no prior for
   image-grounded findings, and probability-weighted losses collapse in that regime [S5].
2. **Measure.** Compute the mean token probability of ~500 held-out reference reports under the aligned
   model [S5]. Above ≈0.7 → ASFT. 0.4–0.7 → compare NLL vs ASFT-LoRA, default ASFT on the medical
   result. Below ≈0.3 → NLL.
3. **Short SFT.** ASFT loss (DFT's probability weights plus a KL to the adapter-off model), LoRA r=32,
   LR 1e-4 to 2e-4, 1–2 epochs. **EAFT's entropy gate on by default**: it cut a 4B model's general-skill
   drop from −4.8 to −1.6 (medical) and −6.3 to −3.6 (tool calls) at equal target score [S3].
4. **Select the checkpoint** by held-out loss and best-of-8 clinical reward, not by the top greedy score.
   EditGRPO started RL from SFT epoch 2, not its best epoch 3 [S1].
5. **No SFT for the prescription agent.** LoRA SFT was best in-distribution in 15 of 18 settings from
   0.6B to 32B, and SFT→GRPO was rarely strongest, so SFT is the main stage there and GRPO is the test [S6].

**Why ASFT.** Plain DFT lifted math a lot (Qwen2.5-Math-1.5B 18.01 → 31.58) but fell *below the untuned
model* on medical QA (25.97 vs base 31.38), because medical text sits where NLL and −p tie at mean token
probability 0.50–0.59 [S5, S8]. Anchoring DFT with a KL term gave the best medical SFT (42.03 vs 33.44)
and the lead survived DAPO (44.10 vs 40.24) at about SFT's cost with LoRA [S2]. That is a 12.4%
relative SFT gain and a 9.6% relative post-RL gain for a one-line change plus a KL term.

---

## 5. RL: group RL, four reward terms, three 2026 stabilisers

Full detail in [`techniques/RL-2026.md`](techniques/RL-2026.md).

| Element | Choice | Evidence |
|---|---|---|
| Base algorithm | Group of G=4–8 reports per image; **Dr. GRPO** mean-only baseline or **DAPO** token-level loss with clip-higher (ε_low 0.2, ε_high 0.28); β = 0 | Group baseline removes the critic, "another model of comparable size" [R1]; DAPO's fixes took a 32B model from 30 to 50 on AIME [R2] |
| Multi-term reward | **GDPO** per-term normalisation before summing | Direct GRPO normalisation collapses distinct reward mixes into identical advantages, causing early training failure [R3] |
| Diversity guard | **G²RPO** granule bonus, inverse to mode probability | GRPO loses up to 57% of active correct modes; G²RPO raises correct-mode coverage 172–205% and pass@1 by +1.4 to +7.9 [R8] |
| Credit assignment | **SC-GRPO** self-conditioned weighting (KL to the verified-trajectory-conditioned policy as a multiplicative weight) | +8.1% over GRPO, +5.9% over DAPO, stronger OOD [R12] |
| Mixed groups | **EditGRPO**: 6–8 own rollouts + 1–2 sentence-edited-toward-reference copies per group | Plain GRPO collapsed to "no finding" (avg 0.1735); EditGRPO 0.4716 vs Dr. GRPO 0.4528 and SFT 0.4401 on MIMIC-CXR, with larger OOD gains [S1] |
| Staleness | **SPIRE** segment-wise prefix importance sampling if rollouts are replayed or asynchronous | +4.9 on MATH-500 and +5.2 on AIME-2024 over GRPO for Llama-3.1-8B, largest where the off-policy fraction is largest [R14] |
| Reference discipline | β = 0 plus **validation-anchored resets**, not a KL anchor | REVA-PO argues an EMA reference is "inherently vulnerable to reward hacking" and resets to the best validation checkpoint [W2] |
| DeepSeek fixes | **Keep Sampling Mask** (same top-p/top-k action space in rollout and update), **off-policy sequence masking**, **unbiased KL** only if KL is kept, **Keep Routing** for the MoE ablations | DeepSeek-V3.2 calls Keep Routing "crucial for RL training stability of MoE models" and notes that for maths "even omitting [KL] entirely can yield improved performance" [R16] |
| Distillation order | Distil, then RL; distil the 0.8B from the RL-trained teacher, never from an SFT-only one | R1: "distilling more powerful models into smaller ones yields excellent results, whereas smaller models relying on the large-scale RL ... may not even achieve the performance of distillation" [R17] |

### 5.1 The reward, with a firewall

Two disjoint lists. Headline numbers come from metrics the policy never saw.

| Term | Weight | Cost | List |
|---|---|---|---|
| RadGraph F1 (entities + relations) | 1.0 | one encoder pass | **reward** |
| Asymmetric finding-label score (missed positive costs 2× a hallucinated one) | 1.0 | one encoder pass | **reward** |
| Sentence set-distance (Hausdorff) | 0.5 | one frozen sentence encoder | **reward** |
| BLEU-2 fluency guard | 0.25 | trivial | **reward** |
| Length + format penalty | −0.1 per 10% over reference length | trivial | **reward** |
| Conformal-consistency: report agrees with D_design bands | 0.5 | free (cached) | **reward** (novel) |
| CRIMSON, GREEN/LC-GREEN, RaTEScore, 1/RadCliQ-v1, BLEU-4/METEOR/ROUGE-L | — | 2–7 s | **held out** |

Start with equal weights on GDPO-normalised terms; tune on `D_design`. This cannot be assumed: REVA-PO's
BLEU-4 reward beat its RadGraph reward on CheXpert F1 (0.506 vs 0.480) [W2].

**Unit test before any training.** RL-ACRGNet's `r₂` scores a report with the *opposite* finding higher
than a correct rephrasing (0.865 vs 0.810 in its own worked example). The first assertion in
`code/` must be that CRRGN's composite scores the flipped report *lower*.

### 5.2 Two hard rules learned from 2026 papers

- **Length is the default hack.** DPO on chest X-ray reports produced 2.51× longer text under a GREEN-only
  objective; with LC-GREEN, 1.23× [W9]. Keep the length term and report length ratios.
- **A learned judge in the reward is a hacking vector.** With a helpful reward model, DeepSeek-R1's reward
  rose while its CodeForces score fell [R17, Suppl. B.5]. Every learned-judge term needs an independent
  monitor, and the headline judges stay held out.

---

## 6. Conformal decision module

This is the paper's first novelty claim and its safety story. The module is implemented in
[`code/conformal_decision.py`](code/conformal_decision.py), on top of `conformal-worst-class`.

### 6.1 Three layers

```mermaid
flowchart LR
  S["14 finding scores<br/>from cached heads"] --> T["Per-finding temperature<br/>fit on D_design"]
  T --> B["Per-finding bands<br/>rule-out from positives<br/>rule-in from negatives<br/>+ Bonferroni PAC variant"]
  B --> R["Layer 2: triage gate<br/>small writer only if<br/>study score below its bound"]
  B --> G["Layer 3: report gate<br/>conformal selection, FDR ≤ α"]
  G --> F["Per-sentence claim flags"]
  R --> OUT1["0.8B or 4B writer"]
  G --> OUT2["certify / escalate"]
```

**Layer 1 — per-finding bands.** Rule-out threshold calibrated on **positives** bounds
`P(rule-out | finding present) ≤ α_k`; rule-in threshold calibrated on **negatives** bounds
`P(rule-in | finding absent) ≤ β_k`; in between, **defer**. Rule-out is checked first, so both bounds
stay valid even if the two thresholds cross.

**Layer 2 — triage gate.** A study score (max over findings) calibrated on **abnormal** studies gives
`P(small writer | abnormal study) ≤ α_A`. Because the small-writer route is contained in the rule-out
event, both bounds hold simultaneously whatever the co-occurrence between findings.

**Layer 3 — report gate.** **Conformal selection** at the report level: an alignment predictor trained
on `D_design`, a threshold set on `D_cal`, and certification only while the estimated false discovery
rate among certified drafts stays below α. A report that says "no effusion" while effusion sits in the
rule-in band is never certified.

### 6.2 Where the user's contributions carry over, and what breaks

| Contribution in `conformal-worst-class` | Role in CRRGN | What breaks in multi-label generation | Fix (implemented) |
|---|---|---|---|
| Exact worst-class law (`worst_class_law`) | The predicted distribution of the worst finding's coverage | Product form needs independent disjoint per-class calibration sets; one study is positive for several findings, so scores correlate | **Union bound** `P(min_k C_k < t) ≤ Σ_k P(C_k < t)`, valid under any dependence; report both the bound and the empirical worst finding |
| Calibration-size rule (`n_per_class_needed`) | Decides which findings may get their own threshold | Counts are positive *patients*, and the rarest finding sets the budget | Per-finding positive counts; below the rule → cluster or **always defer** |
| Clustered-PAC (`group_quantiles`, `cluster_classes`, δ_g = 1 − (1−δ)^(1/G)) | Lets rare findings borrow data | The Šidák level assumes independent group events; co-occurring findings share studies across clusters | **Bonferroni δ_g = δ/G** (δ=0.1, G=5: 0.0200 vs 0.0209), clusters fit on `D_design`, critical findings kept as singletons |
| Label-shift corollary | Invariance when one finding's prevalence changes | A multi-label shift moves the whole 14-dimensional label vector; changed co-occurrence changes `P(image | Y_k=1)` | Weighted CP or SCoRE for the second hospital; per-site audits; never claim shift-invariance for the joint |
| Empty-set lemma | — | "No Finding" is a valid answer, so "empty ⇒ abstain" fails | Three-way bands and the report gate replace the empty-set trigger |
| `conformal_quantile`, `mondrian_quantiles` | Thresholds for every band | — | Unchanged; applied to positives for rule-out and to negatives for rule-in |
| `fit_temperature` | Per-finding calibration on `D_design` | Does not move a single finding's threshold (monotone), but matters wherever scores pool, as in clusters and the study score | Fit on `D_design` per finding |
| `aci` | Online updates | Feedback on rare findings is too sparse | Use on the **study-level gate**, where sign-off feedback is dense |
| Audit protocol (APS/RAPS/SAPS/Mondrian/ACI, per-class + worst-class coverage and set size) | The measurement plan | APS/RAPS/SAPS rank mutually exclusive softmax classes; a finding head is 14 independent sigmoids | Per-finding binary scores with CRC-style FNR/FDR control; report `FracBelow50%` and `UnderCovGap` |

### 6.3 The validity rule, unchanged and binding

`D_design` tunes everything (temperatures, reward weights, cluster map, alignment predictor, band
monitors). `D_cal` sets thresholds only, one study per patient. `D_test` is opened once. Asserted
disjoint in code.

**One consequence the earlier memo missed:** if the conformal bands shape the writer during RL, the
report gate calibrated on `D_cal` loses its guarantee. So the **reward term uses bands fitted on
`D_design`**, and the `D_cal` bands are fitted only after the writer is frozen. The code makes this
separation explicit with two separate `fit` calls.

### 6.4 2026 work that this module must cite and beat

| Paper | What it does | Why it matters here |
|---|---|---|
| **Conformal Alignment** [C1] | Certifies generated MIMIC-CXR reports with FDR control; "hundreds of reference data suffice" | The direct baseline for layer 3; also the source of the MIMIC-CXR FDR numbers in the scoping review (EFDR 0.234, power 0.604) [C8] |
| **StratCP** [C5] | Stratified conformal: decides per patient whether a prediction may guide care, FDR-controlled, **with coverage in the deferral arm** | The two-arm design our triage gate needs; we adopt selection-conditional coverage as a reported metric |
| **CAP** [C4] | Conformalized abstention policy learned with deep RL; per-instance risk level; holds 90% coverage, +22.2% hallucination-detection AUROC | The learned version of our static bands. Our novelty is the *per-finding* guarantee CAP does not give |
| **SCoRE** [C6] | Selective conformal risk control with e-values for any bounded, continuously-valued risk; graded asymmetric risk | Replaces the boolean "aligned" label when the report gate must control a graded error |
| **ConfGuide** [C3] | CRC prediction sets on multi-label chest X-ray, then a VLM writes arguments for and against each decision | The bridge between our layer 1 and the prescription module: the same prediction set can drive both |
| **IntroConformal** [C7] | Training-free factuality control for LVLMs from layer-wise semantic stability and verification probability | A cheap feature for the alignment predictor that needs no second model |
| **Cost-aware deferral** [C2] | Mondrian variant + importance weighting, single deferral threshold chosen to minimise expected clinical cost; error on retained cases −49.6% ID, −46.7% OOD | The cost model our escalation policy should use instead of a flat α |

**The gap that remains.** No paper gives **class-conditional or worst-finding** guarantees for *generated*
chest X-ray reports, and none puts the conformal decision **inside** an RL reward loop. That is the claim.

---

## 7. Prescription: the decision module

Full design in [`prescription/RL-PRESCRIPTION.md`](prescription/RL-PRESCRIPTION.md). Summary of the
decisions:

- **"Prescription" means next-step advice**: follow-up imaging, tests, referrals. Never medication,
  never treatment, never an order. This was agreed on 2026-12-07 and it is also what keeps the module
  outside FDA's device definition [P7].
- **Input is the signed report text**, not the image. Under FDA's January 2026 CDS guidance, software
  that analyses an image is a device "whatever it outputs"; a module whose input is the radiologist-finalised
  report and whose output is guideline-based options matches the non-device examples [P7].
- **Decomposed into three learnable sub-tasks** so RL has a verifiable signal without expert traces:
  1. **Detect** whether a follow-up recommendation is present (attention BiLSTM, F1 0.979 on impressions;
     a 2B LLM is the modern equivalent).
  2. **Retrieve** the applicable guideline clause (fine-tuned retriever: recall@10 93.9%, 81% exact-match
     selection on ACR Appropriateness Criteria).
  3. **Decide** which options to offer, in what order, with which interval, or abstain.
- **Reward is rule-verifiable**: guideline-id match, interval within the clause's allowed range, modality
  match, no forbidden category (medication/treatment), citation present and correct. This is what makes
  GRPO work here [P1–P6].
- **Report generator as a tool, in research mode only.** Mode I (research) lets the agent call
  `generate_report(image)`; Mode R (clinician-facing) never does. The disagreement between draft-based and
  signed-based advice is itself a measured result.

---

## 8. Retention

Retention means three things: the VLM's general skills, chest X-ray skills this paper does not train, and
the SFT gains during RL.

| Defence | Configuration | Evidence |
|---|---|---|
| Structure | Frozen encoder, LoRA not full FT, short iterative SFT, RL for most of the adaptation | On-policy data is the protection, not the KL term: at similar gains SFT drops IFEval 27.8 points, GRPO 3.4 [R18] |
| Primary metric | **Worst-1 and worst-3 held-out drop** after every phase, plus mean | GRPO on medical VQA cut one held-out benchmark of a 2B VLM by 67.4% while the average stayed flat [R19] |
| Monitor | Forward KL to base (adapter off = free reference under LoRA) | Predicts forgetting with R² 0.96 toy / 0.71 LLM [R20] |
| Cheapest fix | End-of-training adapter-scale λ sweep 0.5–1.0 | Linear merge, costs only evaluation |
| If drop > 10% | CFA during RL (~11% extra time/step) | Held the worst drop between 0.1% and 9.1% across nine cells where every baseline lost ≥36% somewhere [R19] |
| Structural fix | **Routed LoRA experts**, frozen base as shared expert | Sequential forgetting ~5% vs >20–50% for strong baselines [M6] |
| Distillation | On-policy distillation from the RL-trained teacher, never an SFT-only teacher | Students of an RL teacher keep OOD skills (relative OOD-change 0.131 vs 1.998) [S9] |

**Conflict to report honestly.** LoRA "forgets less" partly because it "learns less". One 2026 study
reportedly finds LoRA does not reduce forgetting during knowledge injection. MoE transformers forget too.
So the retention claim is the **audit plus CFA plus routed experts**, not LoRA by itself.

---

## 9. Reproducing MultiFusionNet and CNN-O-ELMNet

Both predecessors are re-implemented in `reproduce/` (unchanged, not touched by this round). This round
adds an independent check, [`code/check_repro.py`](code/check_repro.py), that loads the library part of
each notebook and asserts the paper's own structural numbers. Results and limits are in
[`reproduce/REPRODUCE.md`](reproduce/REPRODUCE.md).

What is checked, and why it matters for CRRGN:

| Check | Assertion | Why it matters |
|---|---|---|
| MultiFusionNet parameter counts | 61,393,699 total / 16,011,011 trainable | Confirms the two-backbone FDSFM head is the architecture the paper describes; the released code's dropout never ran |
| FDSFM tap shapes | 7×7×3968 (ResNet50V2) and 5×5×3584 (InceptionV3) | The multi-depth concat is the block CRRGN replaces with attention pooling over RAD-DINO depths |
| Six variants build and differ | TL-R50V2, TL-IncV3, M1–M4 | The ablation ladder the paper's Table 3 needs |
| ELM closed form | `pinv(H) @ T` equals the minimum-norm least-squares solution | CNN-O-ELMNet's whole claim is that the classifier needs no backprop |
| ICA actually optimises | Best training MSE is non-increasing over iterations, and strictly lower than the best random start on a non-trivial problem | If the ICA found nothing, "O-ELM" would be "S-ELM" with extra steps |
| ICA beats random weights on held-out data | O-ELM ≥ S-ELM balanced accuracy on a synthetic separable task | The paper's headline comparison, at toy scale |
| Ridge ELM | Closed-form ridge solution reduces to ELM as λ → 0 | Sanity check on the baseline |
| Metrics | sensitivity/precision/F1/MCC match `sklearn` on the same predictions | The paper reports all four; a bug in MCC would invalidate Table II |

**Not reproduced here:** the papers' actual accuracies. That needs the Kaggle data (COVID-19 Radiography
Database, Kermany pneumonia, TB database, SIIM-ACR pneumothorax) and, for the third paper, MIMIC-CXR
credentialing. The notebooks run on Kaggle or Colab and have a `SMOKE=1` CPU mode; the smoke tests pass
(11/11), which checks code paths, not accuracies.

**Why this belongs in the third paper.** The CRRGN ablation ladder starts at R0 = RL-ACRGNet
re-implemented, and the two predecessors supply the encoder and head blocks that R1 replaces. A paper that
claims "better than the group's previous work" must show it can rebuild that previous work. The parameter
counts and the ELM/ICA machinery are the parts that can be verified without data.

---

## 10. Ablation ladder and evaluation

| Rung | Change | Isolates |
|---|---|---|
| R0 | RL-ACRGNet re-implemented on the ReXrank splits (DenseNet GAP, two LSTMs, actor–critic, r₁+r₂, lookahead beam) | The fair baseline |
| R1 | Frozen RAD-DINO patch tokens + attention pooling | The encoder |
| R2 | Group RL instead of actor–critic | The algorithm |
| R3 | Firewalled clinical composite instead of r₁+r₂ | The reward |
| R4 | 2B / 4B + LoRA instead of the LSTMs | The decoder |
| R5 | ASFT + EAFT instead of NLL | The SFT objective |
| R6 | G²RPO bonus + SC-GRPO weighting + EditGRPO mixed groups | The 2026 RL additions |
| R7 | Conformal bands + triage gate | Safety and cost |
| R8 | Routed LoRA experts | The MoE hypothesis |
| R9 | Prescription agent | The decision module |

**Metrics, clinical first.** Tier 1 (held out): CRIMSON, GREEN/LC-GREEN, RaTEScore. Tier 2 (partly in the
reward, marked): RadGraph F1, CheXbert micro/macro over 14 and 5 labels, precision and recall separately.
Tier 3: 1/RadCliQ-v1 for leaderboard comparability. Tier 4: BLEU-1–4, METEOR, ROUGE-L. Tier 5 (safety):
per-finding miss rate, defer rate, FDR among certified drafts, share routed small. Tier 6 (efficiency):
total/active/trainable parameters, peak VRAM, GPU-hours, latency, cost per 1,000 studies.

**The bars to beat**, from ReXrank 1/RadCliQ-v1: >0.887 for sub-1B, >1.02 for 3–4B, 1.213 (CARE-X) as the
stretch. And the honest caveat: RL-ACRGNet's MIMIC BLEU-2 (0.258) already equals the leaders (0.259–0.271),
so word overlap cannot demonstrate progress.

---

## 11. What is weak, and how the paper says so

| Weakness | Honest framing |
|---|---|
| No 2026 RL-algorithm paper tests report-like rewards | Every algorithm claim is borrowed from maths/code; report the transfer as a hypothesis with an ablation |
| Qwen3.5 has no technical report | Use it, but benchmark against Qwen3-VL-4B and MedGemma 2 E4B, and say the base is unverified |
| MoE evidence for this task is negative | Pre-registered ablation, negative result published |
| No public dataset pairs findings with guideline-correct next steps | Build a small annotated set; report inter-annotator agreement; call the module a prototype |
| FDA guidance is US-only and non-binding | State it; do not call the pipeline "non-device CDS" |
| Reports are not clinical evidence | No outcome claim; a reader study is the ceiling |
| Preprints with no replication (CFA, AdaOPD, CAP) | Mark each one as unreplicated in the results table |

---

## 12. Milestones with go/no-go gates

| # | Work | Gate |
|---|---|---|
| M0 | Ask the supervisors for RL-ACRGNet's code and splits; build the four-way patient split with an assert; install RadEval; reproduce R0 | R0 runs end to end; every gap to the paper's numbers is documented |
| M1 | Cache RAD-DINO tokens; train pooling heads; R1 | Heads beat GAP-DenseNet heads on `D_design` |
| M2 | SFT for 0.8B / 2B / 4B; profile step time and VRAM | 4B fits 24 GB, or the plan switches to 2B |
| M3 | Reward unit tests (flipped-finding report must score lower); random-reward control; R2–R3 | Held-out CRIMSON and GREEN improve over SFT and over SCST |
| M4 | ASFT + EAFT (R5); G²RPO + SC-GRPO + EditGRPO (R6) | Each addition beats its predecessor on the deciding metric per GPU-hour |
| M5 | Retention suite, CFA, adapter-scale sweep, routed-experts ablation | Worst-drop table complete |
| M6 | Conformal module on cached scores (CPU): size table, bands, triage, report gate, 100 random splits | Guarantees hold on `D_design` simulations before `D_test` is opened |
| M7 | Distil the 0.8B writer (AdaOPD, not plain OPD) | Routing cost–quality curve at a useful small-writer share |
| M8 | Prescription agent, annotated set, reader study | Ethics approval and annotators in place |
| M9 | Open `D_test` once; submit to ReXrank; every paper number generated by script | `results/numbers.tex` regenerates from scripts |

---

## 13. Where every claim comes from

IDs are entries in [`papers/PAPER-LOG.md`](papers/PAPER-LOG.md). Prefixes: **V** vision, **W** report
generation systems, **S** SFT/hybrid, **R** RL algorithms, **D** small models/decoding, **M** MoE/PEFT,
**C** conformal, **P** prescription/agents.

- Encoder and small models: V1–V4, D1, M1–M6, W4, W8
- Report-generation state of the art: W1–W8
- SFT: S1–S9
- RL: R1–R20
- Conformal: C1–C8
- Prescription: P1–P8
- The predecessors: `papers/1-multifusionnet/EXPLAINED.md`, `papers/2-cnn-o-elmnet/EXPLAINED.md`,
  `papers/3-rl-acrgnet/EXPLAINED.md`

---

## 14. Round-4 revision (2026-12-08) — what the second sweep changed

Written after the first draft, when the question "is the research actually complete?" was asked and the
answer was no. Round 4 added 47 papers across seven axes that rounds 1–3 missed entirely or
under-weighted. Full entries are in `papers/PAPER-LOG.md` under the round-4 heading; this section
records only what changes **decisions**. Where it contradicts an earlier section, this section wins.

### 14.1 The seven axes that were missing

| Axis | Prefix | Why it mattered | Worst gap |
|---|---|---|---|
| Test-time compute and verifiers | T | I had best-of-N as a line item and no papers | No specification of *how* to select |
| Diffusion / non-autoregressive decoders | K | **zero** papers on a whole decoder family | An architectural claim with no evidence |
| Anatomy and grounding | U | treated grounding as optional polish | The cheapest known quality lever, omitted |
| Longitudinal / retrieval / agents | L | priors were "a labelled extra column" | The closest published competitor was unread |
| The RL frontier | J | only GRPO variants; no risk control, no curriculum, no data efficiency | The failure mode I care about was unaddressed |
| Efficiency | Q | MoE was the whole cost story | Token pruning is cheaper and better evidenced |
| Evaluation | N | GREEN and RadGraph only | A confound that invalidates the headline metric |

### 14.2 Four decisions that changed

**1. The decoder is now an ablation arm, not an assumption (K1, K2).**
DRRG reaches BLEU-4 0.210 / CheXpert-F1 0.549 / RadGraph-F1 0.281 / GREEN 0.360 / RaTE 0.604 on
MIMIC-CXR **with a substantially smaller decoder than its autoregressive baselines**. ECHO turns
block diffusion into one step per block (8× faster, training FLOPs −72.3%). Consequences:

- §3's claim "the decoder family matters less than the encoder and the reward" is **no longer safe**.
  R4 becomes a three-way decoder comparison: dense AR, routed-expert AR, discrete diffusion.
- Diffusion makes the conformal loop affordable: a 4-sample pool at one step per block costs roughly
  what one AR sample did.
- Diffusion also buys **any-order infill** (K4), which is the technical basis for the interactive
  drafting mode in §7 — regenerate one section, not the report.
- New risk, stated up front: RL on discrete diffusion LMs is nearly unexplored. StepRS-GRPO exists and
  is diffusion-only; if the diffusion arm cannot be trained with GRPO inside the budget, that is a
  reported negative result, not a silent drop.

**2. Grounding becomes a training objective (U1, U2, U5, U6).**
Grounding with anatomical and pathology boxes improves all six metrics on PadChest-GR, and **noisy
grounding still helps** — so imperfect boxes are not a blocker. CURE's error-aware curriculum over
grounded tasks cuts hallucination **18.6% with no additional data**.

- §4's SFT phase gains a third head: phrase grounding, with the curriculum ordering tasks by measured
  performance rather than a hand-set mixture.
- §2 keeps **absence** sentences in the notation. PadChest-GR's negative sentences exist because a
  grounded system must assert absence, and a positive-only objective cannot be evaluated on it.
- U5 answers a question I had left open: feed **text + bbox**, don't design a new module.

**3. Priors are promoted to a first-class branch (L1, L2, L3, U7).**
This is the uncomfortable one. **CXRMate-2 already combines a small model, priors and GRPO**, and
reports +11.2% GREEN and +24.4% RadGraph-XL over MedGemma 1.5 4B with a blinded radiologist
evaluation. CPVB-RG reaches F1RadGraph 0.2847 with an **82M** decoder, against 0.2647 for MAIRA-2 at
7B and 0.2530 for CheXagent at 2.7B. TRACE shows change detection **only emerges** when temporal
comparison and spatial grounding are trained together.

- §2's "prior as a labelled column" is replaced by a prior branch, and §10 gains a prior-off ablation
  that is now **mandatory**, because the effect is large and would otherwise be attributed to the reward.
- Change labels become **ordinal** (worse / stable / better), not binary, so a missed change and a
  direction reversal are not scored equally (L3).
- §10's related work must say plainly what remains mine: **the calibrated error budget, the reward
  firewall, and the isolation ablation**. Not "small model + priors + GRPO".

**4. Risk control on the reward aggregate (J1), plus data-efficient RL (J2, J3, J4).**
RS-GRPO interpolates between mean and max reward in the advantage and shows that from a sharply
peaked policy, **standard RL collapses further** while risk-sensitive RL converges. On a corpus where
most reports are normal, that is precisely the collapse-to-normal failure mode.

- Reward aggregation becomes a two-sided choice: **risk-seeking** during exploration to escape
  normal-collapse, **risk-averse** (minimum, or a CVaR tail over the seven terms) for the safety
  objective. This is a few lines of code and, as far as the log shows, has not been done in RRG.
- The k-sample analogue of pass@k is **distinct-finding coverage at k** — report it, since pass@k does
  not exist for free text.
- Budget: DEPO matches full-data RLVR with **20% of the data**; MRACL converges **1.62×** faster with a
  multi-reward-space curriculum; PAC allocates rollouts across tasks by measured reward gain. On one
  24 GB GPU this is the difference between an experiment and a plan.
- Reward noise is now handled explicitly: TOOL-CURE's sample screening masks dirty samples. When the
  labeler and the report disagree, **mask, don't average**.

### 14.3 The threat: HalluCXR, and the length confound (N1)

This is the finding that would have sunk a review, and it is worth stating in the paper's own
limitations before a reviewer does.

- **61.9–82.3% of model outputs contain a hallucination**, with clinically dangerous errors in up to
  80.2% (856 MIMIC studies × 3 query types × 6 VLMs = 15,408 evaluations).
- **Normal radiographs attract the most severe hallucinations.** My conformal study gate is designed
  around missed abnormals; the audit must therefore also run on **normals**, which is the opposite of
  the usual "we only checked abnormals" audit.
- **Response length alone predicts hallucination risk, AUC up to 0.908.** My reward has a length cap and
  my metrics are length-sensitive. So:

| Change | Before | After |
|---|---|---|
| Length | a penalty term in the reward | a **reported covariate**: every headline metric reported at matched length |
| Hallucination | implied by GREEN | **per-severity rate** on an 8-category taxonomy |
| Normal cohort | the easy case | the **highest-risk stratum**, audited separately |
| GREEN | the headline | reported with its **detection/reasoning split** (N3: 53.5 D / 41.5 R) and beside CRIMSON (gap 5.5) |
| Motivation | "reduce workload" | **"the field is at parity with slightly worse false negatives, on almost entirely high-risk-of-bias evidence"** (N5: 18.5% vs 17.8%; no low-bias study in 101) |

Two anchors to use carefully and never side by side without explanation: N4's deployed system reports
**0.3%** hallucination and *fewer* major discrepancies than radiologists (RADPEER 3b 5.3% vs 13.9%),
while N1 reports 61.9–82.3%. Different definitions, different tasks, different denominators. Quoting
both as "hallucination rate" would be a mistake a reviewer would catch.

### 14.4 Additions to the reward, in one table

| Term | Status | Source |
|---|---|---|
| Set-distance (sentence-set) instead of token F1 | **replaces** | T1: +6.80 BERTScore, +7.82 RadGraph, +4.45 CheXbert relative |
| Severity weight per finding | **new** | J9: errors on critical conditions weighted above lexical ones |
| Findings ⊂ Impression as a hard set constraint | **upgrades** the soft consistency term | J9, J10 |
| Risk-seeking / risk-averse aggregation | **new** | J1 |
| Precision/recall control knob at inference | **replaces** the preference-vector idea | J11 |
| Sample screening for labeler disagreement | **new** | J7 |

### 14.5 New rungs in the §10 ladder

| Rung | Change | Why it is now required |
|---|---|---|
| R1b | grounding auxiliary head, curriculum-ordered | U1, U2 — the cheapest quality lever |
| R2b | prior branch on/off | L1, L2 — the effect is large enough to steal credit from the reward |
| R3b | risk-seeking vs mean advantage | J1 — the collapse-to-normal control |
| R4b | diffusion decoder vs dense AR vs routed AR | K1, K2 — decoder family is no longer assumed |
| R5b | inference-time selection: none / consensus / set-distance | T1, T2, T3 — free gains that would otherwise look like RL gains |
| R6b | token pruning on/off | Q1, Q3 — separates the cost claim from the MoE claim |

### 14.6 What did not change

The conformal construction, the two-band split, the validity rule, the union bound and Bonferroni
correction, the reward firewall, and the prescription module's rule-checked reward all stand. Nothing
in round 4 supplies a calibrated error guarantee, which is why §6 remains the paper's distinctive
contribution — and why L1 and T1, which both do RL on reports, are the right comparisons rather than
the right competitors.

### 14.7 The one-line summary for a supervisor

Rounds 1–3 built a system and got the guarantee right but missed an entire decoder family, the
grounding literature, the closest competitor, and a published confound that affects the headline
metric. Round 4 fixes the plan; it does not change the thesis. The thesis is still: **a small model
with a stated error budget beats a larger one without one, and you can prove the budget.**
