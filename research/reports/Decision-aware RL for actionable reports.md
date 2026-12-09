# CRRGN: reports that lead to the right next step (the decision-aware proposal)

**Working title.** *Does the Report Lead to the Right Next Step? Decision-Aware Reinforcement Learning for Chest X-ray Reports and Next-Step Recommendations, with Conformal Guarantees.*

**One line.** RL-ACRGNet rewarded a report for *describing the image*. This paper also rewards it for *leading a reader to the right next step*, writes that next step from the report text, and bounds how often an urgent one is missed.

**What this memo is.** A thesis proposal, written 2026-12-08 alongside freebuff's round 5. That round adds papers; this memo changes the thesis. To avoid two "round 5"s, it is called the decision-aware proposal.
- It keeps the round 3–4 components (`docs/crrgn/MEMO.md`) that serve one thesis and cuts the rest (§9).
- It replaces the round-4 thesis, "a small model with a stated error budget", because that thesis is no longer new (§2.2).
- Every claim has a link, or an ID you can look up in [`../PAPER-INDEX.md`](../PAPER-INDEX.md).
- The searches behind the novelty claim are in [`../research_notes/Decision-aware RL novelty check/`](../research_notes/Decision-aware%20RL%20novelty%20check/novelty-check.md).

---

## 0. One-screen summary

- **The plan had grown too wide.** Round 4 has about fifteen components on one 24 GB GPU, and a reviewer cannot tell which one is the contribution (§2.1).
- **Its headline is taken.**
  - Conformal guarantees for chest X-ray report generation now exist in at least four papers (RadFlag 2024, CONRep and SCoRE in early 2026, and a clinical evaluation in November 2026).
  - "Small model + priors + GRPO" is CXRMate-2 (§2.2).
- **What is still open** (searched on 2026-12-08, §2.3):
  - no paper writes next-step recommendations from a chest X-ray;
  - no RL reward asks whether a report leads to the right decision;
  - no conformal method bounds *missed actions* rather than wrong sentences.
- **The thesis:** a report is good when a reader who sees only its text would take the same next step as they would from the radiologist's report. Three contributions:
  1. **Actionability, measured.** A text-only *decision reader* maps a report to next-step actions. The *actionability gap* is how much decision information a generator loses. It can be measured on existing models before anything is trained.
  2. **Decision-aware RL.** Group RL on a small VLM, with a decision-consistency reward beside a finding-level one. RL-ACRGNet's curriculum comes back as reference-prefix rollouts.
  3. **Next-step recommendations with a guarantee.**
     - A text-only adapter writes evidence-linked next steps (imaging, tests, referral, urgent communication; never medication), RL-trained on rewards that code can check.
     - Your conformal-worst-class work becomes an action-level risk control. It bounds missed actions for every action class, the worst one included, and sends routine studies to a small model.
- **The first milestone stands as a paper on its own:** E1, the actionability gap of existing report generators (§8). It needs the label extraction and the reader, and no RL.

---

## 1. Jargon first

| Term | What it means here |
|---|---|
| **Next-step action** | What a clinician does after reading the report: nothing; call the team now; repeat the X-ray; extra views; CT; other imaging; tests or a clinical check; compare with old films; referral. **Never** a medication or a treatment. |
| **"Prescription"** | Your word for the module that proposes next steps. In the paper, call it **next-step recommendation**. A clinician reads "prescription" as drugs, which this module never outputs (agreed 2026-12-07). |
| **Decision reader (listener)** | A small text classifier that reads a report, with its recommendation sentences removed, and predicts which next-step actions the report implies. Like CheXbert, except that its outputs are actions, not findings. |
| **Speaker and listener** | The report writer is the speaker and the decision reader is the listener. The writer is rewarded when the listener reaches the same decision as it would from the radiologist's report. |
| **Actionability gap** | How much worse the decision reader does on generated reports than on the radiologist's own reports. A gap of 0 means no decision information was lost. |
| **Decision-consistency reward** (R<sub>dec</sub>) | The reward term built from the reader. It measures agreement between the actions implied by the generated report and those implied by the reference report, and a missed urgent action costs the most. |
| **Group RL (GRPO family)** | Sample several reports per image, score each one, and make the ones above the group's average more likely. No critic network. |
| **GDPO** | Normalise each reward term within the group before summing them, so that no single term drowns out the others. |
| **LoRA, LoRA expert** | A small trainable add-on to a frozen model. Two LoRA adapters on one base model, picked per task, are the cheapest form of mixture of experts. |
| **Reference-prefix rollout** | Start the model partway through the radiologist's report and let it finish. This is RL-ACRGNet's "finish the last few words first" curriculum, used only where the model fails. |
| **Class-conditional conformal** | Choose one threshold per action class from held-out data, so that at most a fraction α of that class's true cases is missed. It is distribution-free and needs only exchangeable data. |
| **Worst-class guarantee** | The bound holds for every class at once, the worst one included, not just on average. This is your conformal-worst-class repo. |
| **Firewall** | Metrics used in the reward are never the headline metrics. |

---

## 2. Why the plan needs one sharp thesis

### 2.1 Too many parts

Round 4's system has:
- frozen RAD-DINO with four-depth pooling, and 14 finding heads;
- writers of 0.8B, 2B/4B and 26–35B, plus routed LoRA experts;
- ASFT and EAFT for SFT;
- Dr. GRPO/DAPO, GDPO, G²RPO, SC-GRPO, EditGRPO, SPIRE and DeepSeek's fixes for RL;
- CAP abstention and a three-layer conformal gate;
- a tool-calling prescription agent;
- a grounding head, a prior branch, a diffusion-decoder arm, token pruning and risk-sensitive RL.

The notes defend each one. Together they make about fifteen components and an ablation ladder that no single GPU will finish, and a reader will not know which part is the contribution.

### 2.2 The old headline is taken

| Round-4 claim | Already published |
|---|---|
| A calibrated error budget for generated chest X-ray reports | **RadFlag** ([2411.00299](https://arxiv.org/abs/2411.00299)): sentence flags, conformal risk control and report-level abstention. **CONRep** ([2602.03910](https://arxiv.org/abs/2602.03910)): label-level and sentence-level calibration. **SCoRE** ([2603.24704](https://arxiv.org/abs/2603.24704)): general risk control applied to report generation. **A Clinical Evaluation of Conformal Prediction for Chest Radiograph Report Generation** ([2611.10288](https://arxiv.org/abs/2611.10288)). |
| Small model + priors + GRPO | **CXRMate-2** ([2604.18967](https://arxiv.org/abs/2604.18967)): +11.2% GREEN and +24.4% RadGraph-XL over MedGemma 1.5 4B, with a blinded radiologist evaluation. |
| Severity-aware and consistency rewards | **RadHiera** ([2511.10065](https://arxiv.org/abs/2511.10065)): a severity-aware impression reward and findings–impression consistency. **CRIMSON** ([2603.06183](https://arxiv.org/abs/2603.06183)) grades each finding urgent, actionable, non-actionable or benign, but as an evaluator, not a reward. |

### 2.3 What is still open

Searched on 2026-12-08; the queries and results are in the novelty-check note. All 198 papers in the index were also checked.

| Question | Closest work | What it does not do |
|---|---|---|
| Does any model write next-step recommendations from a chest X-ray? | Follow-up *detection* in finished reports (Park et al., LREC 2026, [2511.11867](https://arxiv.org/abs/2511.11867)). GPT-4o standardising follow-up timing in oncologic CT/MRI reports ([Sci. Rep. 2026](https://doi.org/10.1038/s41598-026-40317-9)). One qualitative example in XrayGPT. | None generates from the image, none is trained with RL, and none is scored as a decision. |
| Does any RL reward ask whether the report leads to the right decision? | Finding-label rewards: CheXbert, RadGraph, RadCliQ. CARE-X's GREEN-based reward penalises decision-changing errors, but only indirectly ([2608.03890](https://arxiv.org/abs/2608.03890)). | All of them compare findings; none models the decision. |
| Does any conformal method bound *missed actions*? | The four papers in §2.2. | They bound wrong sentences or wrong findings. |
| Does any work guide decoding with a learned sentence-level critic? | A sentence-level process reward model for radiology reports, used for verification and reranking (AUROC 0.841 at 3B; [2510.23217](https://arxiv.org/abs/2510.23217)). | It is not used during decoding or training. |

The local summariser flagged two papers in the collection as "generates recommendations": CURV and UR²-MLLM. I read both abstracts, and neither does: CURV models uncertainty and reasoning coherence, and UR²-MLLM revisits uncertain regions of the image.

Freebuff's round 5, which ran in parallel, logged ten 2026 systems that do RL on chest X-ray reporting (freebuff Y1–Y10). I read each entry's summary, and none writes next steps or rewards decisions. Their rewards concern findings:
- diagnostic F1 with token weighting (DiTPO);
- evidence-aware TP/FN/FP rewards (ESC-RL's GEAR);
- semantic clinical rewards (MRG-R1);
- spatial boxes (BoxMed-RL);
- multi-agent regions (MARL-Rad);
- grounding (RadVLM + GRPO).

The nearest neighbour for §6 is **ConRad** (Y7). It trains calibrated verbalised confidence per sentence with GRPO; it does not bound missed actions.

---

## 3. The idea

### 3.1 Intuition: a second examiner

RL-ACRGNet's reporting room had three people:
- the junior, who writes;
- the senior, who forecasts how good the report will be;
- the examiner, who checks that the report describes the image.

Add a fourth person: **the ward doctor**. They never see the film; they read the report and must decide what to do next. If the ward doctor would act differently on the junior's report than on the senior radiologist's, the report has failed, however many words it shares with the reference.

This is also where errors do harm. HalluCXR gives its own example ([2605.20469](https://arxiv.org/abs/2605.20469); quote checked in the PDF): "A fabricated pneumothorax on a normal radiograph could trigger an unnecessary chest tube insertion; an omitted pleural effusion could delay drainage." An error matters through the action it triggers.

### 3.2 Worked example: same labels, different decisions

**Reference:** *Endotracheal tube tip 1 cm above the carina. Findings discussed with the ICU team.*

| Candidate | CheXbert label | Words shared with the reference | Decision reader | Right action? |
|---|---|---|---|:-:|
| **A** *Endotracheal tube tip 5 cm above the carina.* | Support Devices: positive | tube, tip, "cm above the carina" | no action | ✗ the malposition is missed |
| **B** *Endotracheal tube terminates just above the carina.* | Support Devices: positive | tube, carina | urgent communication | ✓ |

- **A finding-label reward cannot tell A from B,** because both give the same CheXbert label.
- **Word- and entity-overlap rewards favour A,** which copies more of the reference.
- **Only a reward that reads the decision prefers B.**

The same pattern recurs elsewhere:
- "4 mm nodule, stable since 2019" against "new 15 mm nodule": the same Lung Lesion label, but no action against a CT.
- "small apical pneumothorax, unchanged" against "new large pneumothorax".

This is the same lesson as RL-ACRGNet's own worked example, where the report with the opposite finding scored higher on r<sub>2</sub> ([EXPLAINED §5.4](../../papers/3-rl-acrgnet/EXPLAINED.md)). The table is illustrative; experiment E1b measures it (§8).

### 3.3 The action space

| Class | Examples | Where the written label comes from |
|---|---|---|
| A0 none | normal; stable chronic findings | no recommendation or communication sentence |
| A1 urgent communication | tension or large pneumothorax, misplaced tube or line, free air | "discussed with", "paged", "notified" sentences |
| A2 repeat radiograph (with interval) | after a line is adjusted; resolution of pneumonia | "recommend follow-up radiograph" |
| A3 additional views | PA and lateral, decubitus, expiratory | "recommend … views" |
| A4 CT chest (with protocol) | nodule or mass; suspected PE | "CT is recommended" |
| A5 other imaging | ultrasound for an effusion; echocardiography | "recommend ultrasound" or "echo" |
| A6 tests or clinical correlation | correlate for infection | "clinical correlation" |
| A7 compare with prior | obtain outside films | "comparison with prior … recommended" |
| A8 referral | pulmonology, thoracic surgery | "referral" (expected to be rare) |
| **forbidden** | any medication or treatment | a hard gate: reward 0 |

Each action carries three attributes:
- urgency: now, within 24 h, or routine;
- an interval;
- the sentence of the report it rests on.

**Three label sources, kept apart:**
- **Written (the main source).** The reference report's own recommendation and communication sentences, mapped to this schema by a local LLM. The reader is trained on these. Note that A0 means "nothing written", not "nothing needed".
- **Guideline (a check).** A small rule set applied to the reference findings: tube and line positions, pneumothorax size, nodule work-up. It feeds the next-step module's rule reward, and it measures how often written advice follows guidelines.
- **Realised (evaluation only).** What was actually done next, from MIMIC-IV joins: later imaging by exam name or CPT code, and Radiology or Consults orders (research note L3, see the index).
  - It records one centre's practice, and follow-up done elsewhere is invisible.
  - So it never enters a reward.

### 3.4 The decision-consistency reward

Let ℓ(t) ∈ [0, 1]<sup>8</sup> be the reader's probabilities for the eight actions A1–A8, for report text t after its recommendation and communication sentences are removed (`strip`). A0 is not scored. It is the absence of every other action, so scoring it as a class would count each invented action twice: once as "A0 missed" and once as invented.

The removal is essential. Without it, the writer could earn the reward by appending "CT recommended" instead of describing the nodule properly.

For a generated report ŷ and its reference y, write p = ℓ(strip ŷ) and q = ℓ(strip y). Then:

```
R_dec = 1 − Σ_a w_a · [ κ·(q_a − p_a)⁺ + (1 − κ)·(p_a − q_a)⁺ ]  /  ( κ · Σ_a w_a ),     a ∈ {A1, …, A8}
```

- **(q − p)⁺ is a missed action** and **(p − q)⁺ an invented one.** With κ = 0.75, a miss costs three times as much as an invention.
- **w<sub>a</sub>:** 3 for urgent (A1), 2 for imaging (A2–A5), 1 for the rest (A6–A8), so Σw = 14. These are tuned on `D_design` only.
- **Its properties:** it uses probabilities, not hard labels, so it is dense. It lies in [0, 1], because each bracket is at most κ·w<sub>a</sub>: 0 when every implied action is missed, at least 2/3 when actions are only invented. It is defined for every report, not only those with a written recommendation.
- **Its scale doesn't matter for training.** One missed urgent action lowers R<sub>dec</sub> by only 3/14 ≈ 0.21, because most classes are 0 in both p and q. GDPO divides each term by its spread within the group (§5.1), so that difference still gives a full-size advantage. Dividing by Σw only keeps the logged value in [0, 1].

**Why compare with the reader's view of the reference (q) and not with the written labels?** q exists for every report, while written labels exist only where the radiologist wrote a recommendation. The written labels are used to train ℓ.

**Why this is not CheXbert again.** CheXbert's 14 labels drop size, position, change and urgency, which are exactly the attributes that decide the action (§3.2). E1b tests this directly.

---

## 4. The pipeline

### 4.1 Deployment: what runs on a new study

```mermaid
flowchart TD
  X["Frontal + lateral CXR<br/>+ indication"] --> ENC["Frozen RAD-DINO<br/>patch tokens, cached once"]
  ENC --> HEAD["Image-side action head<br/>(internal only, never shown)"]
  HEAD --> ROUTE{"Routing gate<br/>any action class above<br/>its conformal threshold?"}
  ROUTE -->|"no: certified routine"| SMALL["Small writer<br/>0.6–1B"]
  ROUTE -->|"yes"| MAIN["Main writer<br/>2B VLM + report LoRA expert"]
  SMALL --> DRAFT["Draft: Findings + Impression"]
  MAIN --> DRAFT
  DRAFT --> SIGN["Radiologist edits and signs"]
  SIGN --> NEXT["Next-step adapter<br/>same 2B base, next-step LoRA expert<br/>reads the signed text only"]
  NEXT --> SET{"Action-level conformal layer<br/>one threshold per action class"}
  SET -->|"urgent action in the set"| FLAG["Urgent flag to the radiologist"]
  SET -->|"set too large or conflicting"| DEFER["Defer: the radiologist decides"]
  SET --> OUT["Next steps, each with its evidence sentence,<br/>urgency and interval<br/>→ clinician approves or rejects"]
```

### 4.2 Training: where each signal comes from

```mermaid
flowchart LR
  subgraph W["Writer (policy)"]
    P["2B VLM + LoRA<br/>G = 8 drafts per image"]
  end
  P --> D["Drafts"]
  D --> RC["R_clin: RadGraph-F1<br/>findings"]
  D --> RD["R_dec: frozen decision reader<br/>on stripped text"]
  D --> RI["R_img: image–report match<br/>(RL-ACRGNet's r1)"]
  D --> RL["Length and format guard"]
  RC & RD & RI & RL --> N["GDPO: normalise each term<br/>within the group, then sum"]
  N --> A["Group advantage<br/>(no critic)"]
  A --> P
  F["Group where every draft fails?"] -.->|"restart from a prefix<br/>of the reference report"| P
  H["Held out: GREEN, CRIMSON, RaTEScore,<br/>CheXbert-F1, BLEU/METEOR/ROUGE-L,<br/>evaluation reader"] -.- D
```

### 4.3 What each RL-ACRGNet block becomes

| RL-ACRGNet | Role | CRRGN, this proposal | Evidence |
|---|---|---|---|
| DenseNet (ImageNet), frozen, one pooled 1,536-d vector, cached | sees | RAD-DINO (chest X-ray-pretrained), frozen, patch tokens, cached. DINOv3 ConvNeXt as the "latest CNN" ablation | Frozen RAD-DINO 92.26 against ImageNet DenseNet-121 77.60 macro-AUROC. Pooling loses small lesions: nodule AUC 0.836 from the CLS token, 0.964 from patches [research E2, E3; freebuff V1, V2] |
| Two LSTMs, 1,004-word vocabulary | writes | 2B VLM decoder with LoRA, plus a projector from the cached tokens | Small RL-trained models lead ReXrank [research B; freebuff W1, W5] |
| Reward network r<sub>1</sub>: does the text describe this image? | listener 1 | Kept: the same bidirectional ranking loss, on cached tokens. One reward term of four | the lineage |
| r<sub>2</sub>: BLEU, ROUGE-L, METEOR | grader | Removed from the reward, because it rewarded the flipped report. Replaced by RadGraph-F1 (findings) and R<sub>dec</sub> (decisions) | EXPLAINED §5.4 |
| Value network | forecaster | Training uses the group baseline (no critic). Inference has an optional decision-consensus best-of-N (E5) | The group baseline replaces "another model of comparable size" [freebuff R1] |
| Curriculum: the last words first, then whole reports | exploration | Reference-prefix rollouts, only for images where every sample fails | EditGRPO: constrained GRPO "frequently default[s] to generic 'no finding' statements" (quote checked) [research I1; freebuff S1] |
| Off-policy actor–critic | update | Dr. GRPO or DAPO loss, GDPO per-term normalisation, LoRA | [freebuff R2, R3] |
| Lookahead beam search | infers | Best-of-N: keep the draft whose implied decision agrees with the image-side action head (an ablation) | [freebuff T1–T3] |
| — | — | The next-step adapter, the action-level conformal layer, and a small writer for certified routine studies | this paper |

### 4.4 Stages

| Stage | Work | Gate before moving on |
|---|---|---|
| **S0 Data and labels** | Four-way patient split (train / design / cal / test). Extract action labels from every reference report with the local Qwen3.6-35B, so MIMIC text never leaves the machine. Two annotators hand-label 300 reports. Count positives per class. | Two agreements are reported: between the annotators (κ), and between the extractor and the annotators. If the extractor's agreement is low, fix the extraction first. The guideline rules' precision and recall against the hand labels are also reported. Enough calibration positives per class: with n<sub>a</sub> positives, a miss rate of α<sub>a</sub> is only reachable if n<sub>a</sub> ≥ 1/α<sub>a</sub> − 1 (19 at α = 0.05). `plan_calibration_positive_counts` in `docs/crrgn/code/conformal_decision.py` gives the count for a PAC bound. Merge rare classes if not. |
| **S1 Encoder cache** | As round 4 §2. | — |
| **S2 Decision reader** | Train ℓ on the written labels of `D_train`, on stripped text. A second, different reader is the evaluation reader (the firewall): a zero-shot local LLM given the action schema. | ℓ's per-class accuracy and calibration on the stripped references, against the 300 hand labels, are reported. This is the ceiling: how much decision information the radiologist's own text carries. A class the reader can't infer from findings (likely A6 and A7, which are writing habits) leaves R<sub>dec</sub> but stays in the next-step adapter. E1b: ℓ changes its answer when the deciding attribute flips, and CheXbert does not. |
| **S3 SFT** | The 2B writer and the small writer. Also re-implement RL-ACRGNet on the same split as the baseline (the supervisors' missing details are needed). | Both baselines run end to end. |
| **S4 Writer RL** | Rewards R<sub>clin</sub> + R<sub>dec</sub> + R<sub>img</sub> + guard, GDPO, G = 8, LoRA. Reference-prefix rollouts for groups where every draft fails: the prefixes come from `D_train` references only, and the loss covers only the generated continuation, never the prefix tokens. | The actionability gap shrinks on `D_design` while held-out GREEN and CRIMSON do not fall beyond noise. |
| **S5 Next-step adapter** | A text-only LoRA expert. SFT on the written labels (input: the stripped reference; target: structured next steps), then GRPO on code-checked rewards (§5.2). Also trained on S4 drafts, so it copes with imperfect text. | It beats the rule baseline and the zero-shot LLM. |
| **S6 Conformal layer** | Calibrate on `D_cal` after every model is frozen: the per-class thresholds of the next-step set, and the routing gate on the image-side action head. | A sanity check first: resample `D_design` into pseudo-calibration and pseudo-test halves, and confirm the miss rates hold. The certificate itself is computed on `D_cal` only. |
| **S7 Evaluate once** | `D_test`, opened once; CheXpert Plus as the external test; a small reader study if approved. | Every number in the paper regenerates from a script. |

---

## 5. Rewards and the firewall

### 5.1 The writer

| Term | What it checks | In the reward? |
|---|---|---|
| R<sub>clin</sub> = RadGraph-F1 | findings: entities and relations | yes |
| R<sub>dec</sub> | the same decision as the reference (§3.4) | **yes (new)** |
| R<sub>img</sub> | RL-ACRGNet's r<sub>1</sub>: image–report match | yes (the lineage; ablated) |
| Length and format guard | length ratio; the sections are present | yes (small weight) |
| GREEN, CRIMSON, RaTEScore, CheXbert-F1, the evaluation reader's actionability; BLEU, METEOR and ROUGE-L for comparison with RL-ACRGNet | — | **held out** |

**GDPO, exactly.** For draft i of the G drafts and reward term k:

```
A_i = Σ_k ( r_ik − mean_j r_jk ) / ( std_j r_jk + ε )
```

A term on which every draft scores the same contributes nothing, which is right. Plain GRPO normalises the summed reward instead, which can give different reward mixes the same advantage [freebuff R3].

| How the reward could be gamed | Guard |
|---|---|
| The writer appends advice to earn R<sub>dec</sub> | The reader only sees stripped text. |
| The writer over-calls, with alarming text | The (p − q)⁺ term; R<sub>clin</sub> punishes invented findings; held-out CRIMSON. |
| The writer drifts into phrasing that fools the frozen reader | A different evaluation reader; a KL term or validation-anchored resets; the fluency guard. |
| Length: response length alone predicts hallucination (AUC up to 0.908, HalluCXR; quote checked) | Every metric is also reported at matched length. |

### 5.2 The next-step adapter

| Term | Check | Kind |
|---|---|---|
| Schema | The output parses. | gate |
| Forbidden | No medication or treatment class or wording. | gate (reward 0) |
| Action match | Weighted set-F1 against the written labels; a miss costs 3×. | main |
| Attributes | Urgency, and an interval within tolerance or within the guideline range. | partial |
| Evidence | Each action cites a sentence of the input that supports it: run on that sentence alone, the reader gives the action a probability above 0.5. | partial |
| Guideline rules | Tube and line, pneumothorax and nodule rules, written as unit-tested code. | partial; only where a rule applies |

Abstention is **not** rewarded. Rewarding it invites over-abstaining; abstaining is the conformal layer's job (§6).

Output, for the reference report in §3.2:

```json
{"next_steps": [
  {"action": "urgent_communication", "urgency": "now", "evidence": [1],
   "reason": "endotracheal tube tip 1 cm above the carina"},
  {"action": "repeat_radiograph", "interval": "after repositioning", "evidence": [1]}
 ]}
```

**Deployment rule, carried over from rounds 1–4:** in clinician-facing use, the adapter reads only the **radiologist-signed** text, never the image or the draft.
- The clinician can check every suggestion against text they signed themselves.
- The adapter sees the signed text with its recommendation and communication sentences removed, exactly as in training. The radiologist's own recommendation, if they wrote one, is shown beside the adapter's for comparison. Without this, the adapter would only copy what the radiologist already wrote, and train and deploy inputs would differ.
- It follows the reading of FDA's January 2026 CDS guidance in the notes [research H2; freebuff P7]. This is a research framing, not a regulatory claim.
- In research mode the adapter also runs on drafts. The difference between draft-based and signed-based next steps is itself a result (E3).

---

## 6. The conformal layer: your repo, applied to actions

**Reuse.** `docs/crrgn/code/conformal_decision.py` already takes any (N, K) score matrix with (N, K) labels. So K findings become K actions with no change to the code.

| Module class | Becomes | What it guarantees |
|---|---|---|
| `FindingBands` | **Action bands**: one threshold τ<sub>a</sub> per action class, fitted on the positives of that class in `D_cal`. Scores are the adapter's sampled frequency of action a. | P(a missed \| a needed) ≤ α<sub>a</sub>. Urgent: α small (0.05); routine: larger. |
| `StudyGate` | **Routing gate**: a study goes to the small writer only if no action class except A0 clears its threshold on the image-side action head. | P(sent to the small writer \| the study needs action a) ≤ α<sub>a</sub>, because routing requires s<sub>a</sub> < τ<sub>a</sub>. |
| worst class | The union bound and Bonferroni, as the module already does. Actions co-occur, just as findings do, so the product law and Šidák do not hold [research G]. | All classes at once, with probability ≥ 1 − δ. |
| `ReportGate` | Not needed. The sentence-level version is the part that is already published (§2.2). | — |

**What the guarantee means, as the paper must state it:**
- it is relative to the radiologist-written action labels;
- it holds on data exchangeable with `D_cal`: same hospital, same period. A new site, scanner or protocol needs recalibration on its own labelled sample (E4's shift test shows why);
- every model is frozen before calibration;
- it says nothing about patient outcomes.

**What is new:** the controlled risk is a missed *action*, bounded for each action class and for the worst one, rather than a wrong sentence.

---

## 7. Where each of your requirements lives

| Requirement | Where it lives | How it is tested |
|---|---|---|
| Small models | The 2B writer; a 0.6–1B writer for certified routine studies; the next-step module is an adapter on the same 2B; the reader is a 100–400M encoder | The routed share of studies, against the decision loss on the routed studies (E4) |
| Small models for easy cases | The routing gate (§6) | Its guarantee and its routed share |
| Latest CNN and LLM | Encoder ablation: RAD-DINO against DINOv3 ConvNeXt against RL-ACRGNet's DenseNet. A 2B VLM decoder | E5 |
| MoE | Two LoRA experts (report and next step) on one frozen base. A learned router over four experts as the ablation | Pre-registered: it helps retention and rare-action recall, not average quality. The evidence for MoE in this task is weak [research B, F] |
| Parameter-efficient RL | LoRA-GRPO, with a rank sweep of 1, 8 and 32 | If rank 1 matches, RL changes very few bits. That claim comes from Thinking Machines' blog post "LoRA Without Regret" (2025), which is not peer-reviewed: test it, don't cite it as fact |
| Retention | The worst drop on held-out tasks after RL | [research F3, F4] |
| Conformal decision module | §6 | E4 |
| Prescription | §5.2, with the deployment rule | E3 |

---

## 8. Experiments: each claim and its evidence

| # | Experiment | What it shows |
|---|---|---|
| **E1** | **The actionability gap of existing generators**, with no training: RL-ACRGNet re-implemented, MedGemma-4B, MAIRA-2, CheXagent, CXRMate-2 if released, and our SFT model. | Expected: high RadGraph and GREEN alongside lost urgent actions. Report, per report, the correlation between each standard metric and decision agreement; a weak correlation is the claim in numbers. This is the motivation section, and a workshop paper on its own. |
| **E1b** | **The attribute-flip test.** Take 200 reference reports, flip the attribute that decides the action (tube position, size, new or stable), and score them with CheXbert, RadGraph, GREEN and R<sub>dec</sub>. | A reward that cannot see the flip cannot train the model to get it right. This mirrors RL-ACRGNet's flipped-finding example. |
| **E2** | **The main table:** SFT; SFT with an auxiliary action-classification head (action labels, no R<sub>dec</sub>); GRPO with R<sub>clin</sub> (CXRMate-2-like); + R<sub>dec</sub>; + R<sub>img</sub>; + prefix rollouts. | Held-out clinical metrics, actionability (from the evaluation reader) and urgent-action recall. The auxiliary-head row tells the reward apart from simply adding action labels. |
| **E3** | **Next steps:** a rule baseline (the commonest action per finding); a zero-shot local LLM with a guideline prompt; the image-side action head alone (actions straight from pixels, no report); the SFT adapter; the GRPO adapter. Each text-based one runs on the reference text and on drafts. | The draft-against-reference difference is the actionability of drafts, measured end to end. The image-only head shows whether the report is the bottleneck: if it beats the adapter reading drafts, information is lost in the writing. |
| **E4** | **Conformal:** the per-class miss rate against α over 100 random `D_cal`/`D_test` splits; set size; deferral rate; routed share; decision loss on routed studies. Then a shift test: apply the MIMIC thresholds to CheXpert Plus unchanged. | The guarantee holds and is useful, and the shift test shows what breaks without recalibration. |
| **E5** | **Ablations:** the severity weights; κ; a frozen against a co-trained reader (drift); the reader type (classifier against the next-step adapter itself); LoRA rank; base size; MoE; encoder; decision-consensus best-of-N. | One row per design choice. |
| **E5b** | **Image-ablation control:** rerun the writer with a shuffled or blank image, and measure image-side abnormality recognition before and after RL. | If actionability doesn't drop without the image, the decisions come from text habits, not the film. GRPO can fix the wording without fixing the seeing (freebuff Y6). |
| **E6** | **Retention and efficiency:** parameters, VRAM, seconds per report. | The "small" claim. |

**Hypotheses to pre-register on `D_design`:**
- **H1.** R<sub>dec</sub> shrinks the actionability gap and raises urgent-action recall, without lowering held-out GREEN or CRIMSON beyond noise.
- **H2.** Finding-level rewards alone (R<sub>clin</sub>) leave most of the gap.
- **H3.** Next steps from drafts come within a margin of next steps from signed text. The margin is set on `D_design`.
- **H4.** The per-class miss rate stays at or below α<sub>a</sub> on `D_test`, with a routed share large enough to matter. The target is set on `D_design`.

---

## 9. What is cut, and why

| Round-4 component | This proposal | Why |
|---|---|---|
| 26–35B escalation writer | cut | The thesis doesn't need it, and it is costly. |
| Diffusion-decoder arm | cut (future work) | RL on diffusion language models is nearly unexplored; it is a separate paper. |
| Token pruning | cut | The paper makes no cost-reduction claim beyond routing. |
| G²RPO, SC-GRPO, SPIRE, JANUSPO, MRACL, PAC, CAP, StratCP | cut (future work) | Each add-on needs its own ablation, and all of them are borrowed from maths and code (freebuff MEMO §11). |
| ASFT + EAFT | plain NLL SFT; add EAFT only if forgetting shows | Keep SFT simple. |
| Prior-image branch | prior *report text* as an optional input, ablated | Change since the prior decides many actions (new or stable), and text is cheap. |
| Grounding head | cut (optional later) | It doesn't serve the thesis. |
| Three-layer conformal gate | two layers, on actions | The sentence-level gate is already published. |
| Tool-calling prescription agent | one text-only adapter with structured output | A one-step decision needs no tool loop. Research note L-rl-next-step-advice: a contextual bandit, not multi-step RL. |
| Reward firewall, four-way patient split, worst-drop audit, RL-ACRGNet re-implementation | **kept** | They are what make the results trustworthy. |

**Freebuff's round-5 technique decisions** (`docs/wiki/nodes/technique-integration.md`, written in parallel on 2026-12-08) fit this plan with three exceptions.

- **Keep as they are.** All of its evaluation controls:
  - laterality consistency;
  - representation control (region AUC before and after RL);
  - image sensitivity;
  - the generation-path scoring assert;
  - freeze before fitting;
  - the ten classical baseline rows (Z1–Z10).

  Also keep diagnostic-diversity sampling (Y1) in the RL data loop.
- **Adapt.** GEAR's TP/FN/FP evidence reward (Y2) is a good variant of R<sub>clin</sub> at the finding level. R<sub>dec</sub> plays the same role at the decision level.
- **Defer, against freebuff's "adopt":**
  - VinePPO for the prescription agent (R27). It solves multi-step credit assignment, and a one-step next-step decision has none.
  - The verbalised-confidence channel (Y7). The action-level conformal layer covers the paper's uncertainty claim, so a second confidence output adds an evaluation burden without a claim.
  - RLOO as a second algorithm (R25). Add it only if a reviewer asks.

---

## 10. Risks and open questions

| Risk | What would happen | Mitigation |
|---|---|---|
| Written recommendations are rare for some classes | Too few positives to train or calibrate | Count them in M0 and merge classes. Urgent-communication sentences may be the commonest (unverified until M0). |
| A0 means "nothing written", not "nothing needed" | The reader learns radiologists' writing habits | Guideline labels as a second view; say so in the limitations. |
| The labels reflect one hospital's style | A drop on the external test | CheXpert Plus as the external test. |
| The reader can be fooled | The reward rises while evaluation doesn't | The firewall; a different evaluation reader; a human-labelled subset. |
| Over-calling | Alarm fatigue | Report precision; the (p − q)⁺ term. |
| 2B GRPO doesn't fit in 24 GB | No RL | Measure in week 1; a 1B fallback. |
| A concurrent paper appears | Less novelty | Do E1 first; it stands on its own. |
| MIMIC text sent to a cloud API | A breach of the data use agreement | Local models only. PhysioNet's credentialed agreement forbids sharing the data; check its current guidance on online LLM services before starting. |

**Open questions for you and the supervisors:**
1. The compute budget and the target venue.
2. RL-ACRGNet's missing details: splits, beam size, λ, margin γ, the curriculum schedule.
3. Do you have MIMIC-CXR and MIMIC-IV credentialed access?
4. Can a radiologist label 300 reports (for κ) and rate 100–200 next-step outputs?
5. Should "prescription" stay in the title? I recommend "next-step recommendation" (§1).

---

## 11. Milestones with go/no-go gates

| # | Work | Gate |
|---|---|---|
| M0 (weeks 1–2) | Access, the split, action extraction with the local LLM, 300 hand labels, positive counts | κ reported; enough positives per class |
| M1 (weeks 2–4) | Reader ℓ, E1b, E1 on existing models | ℓ beats CheXbert on E1b, and a gap exists. **Kill criterion:** if existing models already keep the decisions (a small gap), the RL contribution has little room. Then make the conformal next-step module the main contribution. |
| M2 (weeks 4–6) | Encoder cache, SFT writers, RL-ACRGNet re-implementation | The baselines run end to end |
| M3 (weeks 6–9) | Writer RL: R<sub>clin</sub>, then + R<sub>dec</sub>, then + prefix rollouts | H1 holds on `D_design` |
| M4 (weeks 9–11) | Next-step adapter: SFT, then GRPO | It beats the rule and zero-shot baselines |
| M5 (weeks 11–12) | The conformal layer, routing, the small writer | E4 holds in `D_design` simulations |
| M6 (weeks 12–14) | Ablations, retention, external test; open `D_test` once | Every paper number regenerates from a script |
| M7 | Writing; the reader study if approved | — |

---

## 12. Where local AI fits

- **Label extraction** from about 230k reports: local Qwen3.6-35B. This saves cost, and it keeps MIMIC text on the machine.
- **Code:** `ai build` from one spec per stage, then `ai critique` on each diff.
- **Paper triage:** `ai summarize`, as in this round. Its yes/no flags were wrong on both papers that mattered for novelty (CURV, UR²-MLLM), so every claim that the novelty depends on is checked by hand.

---

## 13. Sources found or re-checked for this memo

| Source | How it was checked (2026-12-08) |
|---|---|
| CXRMate-2 [2604.18967](https://arxiv.org/abs/2604.18967); CURV; UR²-MLLM | PDF on disk; abstract read |
| HalluCXR [2605.20469](https://arxiv.org/abs/2605.20469); EditGRPO [2509.22812](https://arxiv.org/abs/2509.22812) | PDF on disk; the quoted sentences found in the full text |
| All 95 PDFs in `docs/crrgn/papers/pdf/` (70, plus 25 from freebuff round 5) | Page 1 checked against the claimed title by script: all match |
| RadFlag [2411.00299](https://arxiv.org/abs/2411.00299); CONRep [2602.03910](https://arxiv.org/abs/2602.03910); [2611.10288](https://arxiv.org/abs/2611.10288); CRIMSON [2603.06183](https://arxiv.org/abs/2603.06183); CARE-X [2608.03890](https://arxiv.org/abs/2608.03890); sentence-level PRM [2510.23217](https://arxiv.org/abs/2510.23217); Park et al. [2511.11867](https://arxiv.org/abs/2511.11867); GPT-4o follow-up ([doi](https://doi.org/10.1038/s41598-026-40317-9)); FiR-Rad ([doi](https://doi.org/10.1109/tmi.2026.3665561)) | Web search results only, not opened: read each before citing |
| SCoRE [2603.24704](https://arxiv.org/abs/2603.24704); RadHiera [2511.10065](https://arxiv.org/abs/2511.10065) | PDF on disk (title check); summary from the local model |
| "LoRA Without Regret" (Thinking Machines, 2025) | From memory; not checked |
| MIMIC-IV-Note and POE joins | Research note L3 (opened by an earlier round) |

Not in either log when this memo was written: **RadFlag**, **FiR-Rad** (IEEE TMI 2026: segment-level GRPO rewards tied to disease-specific findings) and **BLIX-Ray** (J. Imaging Inform. Med. 2026). Add them to the next log round.
