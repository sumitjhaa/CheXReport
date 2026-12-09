# L: RL for next-step advice (follow-up imaging, tests, referrals) after a chest X-ray (2024–2026)

Scope: an RL-trained module that turns the radiologist-signed CXR report into next-step options for a clinician to approve. "Prescription" means this next-step advice (user decision, 2026-12-07). Every kept entry was opened on 2026-12-08. Numbers are copied only from the page or table named. "UNVERIFIED" means the page was not opened. Round-1 items (H1–H9, G1, G3, G5) are cited by ID and not logged again.

### L1 DiagGym / DiagAgent: Evolving Interactive Diagnostic Agents in a Virtual Clinical Environment
- **Ref:** Qiu et al., preprint, 2025 (v2, 10 Feb 2026) · [arXiv:2510.24654](https://arxiv.org/abs/2510.24654) · [github.com/MAGIC-AI4Med/DiagGym](https://github.com/MAGIC-AI4Med/DiagGym) (code only: the paper says the data cannot be open-sourced for licensing reasons; repo not opened)
- **Verified:** Opened the arXiv abstract and the full HTML v2 on 2026-12-08: Sec. 3.1–3.2, 5.2, 6–7; Tables 1, 3, 4; Supplementary Table 4.
- **What it does:** DiagGym is a world model trained on 114,239 MIMIC-IV patient EHRs. Given the patient profile, earlier exam records and a new exam query, it writes that exam's result as free text. DiagAgent is trained inside it with multi-turn GRPO to choose which exams to order and when to commit to a diagnosis. Recommendations are restricted to lab, microbiology and radiology events. The reward has three terms (Eq. 11–14, weights 1 / 0.5 / 1):
  - a binary diagnosis term, with semantic match judged by Qwen2.5-72B;
  - an F1 term on the recommended examinations;
  - 0.1 if the turn limit is respected.

  DiagBench adds 2,257 physician-validated cases and 3,318 physician-written rubrics (Table 3).
- **Key numbers:**
  - MIMIC-IV end-to-end → exam-recommendation precision / recall / F1 = 42.04 / 52.14 / 43.72 for DiagAgent-14B, vs 37.10 / 25.02 / 26.32 for the best baseline, Claude-4-Sonnet (Supplementary Table 4; the same DiagAgent values appear in the Table 4 ablation).
  - DiagGym fidelity → consistency 96.90% vs 88.81% and Wasserstein distance 0.128 vs 1.336, against DeepSeek-v3-671B (Table 1). Physician majority-vote consistency was 95% on 100 sampled instances.
  - Abstract → +11.20% diagnostic accuracy and +17.58% exam-recommendation F1 over the next-best model. This does not match the 17.40-point F1 gap on MIMIC-IV; the aggregation was not reconciled.
- **Size / cost:**
  - Policies: Qwen2.5-Instruct-7B/14B and Llama3.1-Instruct-8B.
  - Cold-start SFT: 8× A100 for 3 epochs over 1,000 cases.
  - RL: 4 nodes × 8 A100, batch 512, 5 rollouts, 200 steps, at most 12 turns.
  - The world model's size was not recorded.
- **Use in our paper:** The reward template for the next-step agent: set-F1 of the proposed next steps against those actually recorded, plus a correctness term and a turn budget. CoRe-RGNet can drop the world model and score a single step against MIMIC labels built from L3, which fits one GPU. Serves the goal: an RL-trained next-step agent with a verifiable reward.
- **Caveats:** The F1 reward imitates recorded practice in an ED/ICU-heavy cohort (the authors flag this bias). The authors call the simulator "a text-based probabilistic model rather than a clearly verified disease mechanism simulator". RL used 32 A100s, far beyond our budget.

### L2 ACR-AC GRPO: Reinforcement Learning for Clinical Reasoning: Aligning LLMs with ACR Imaging Appropriateness Criteria
- **Ref:** Tziakouri et al., preprint, 2025 · [arXiv:2510.05194](https://arxiv.org/abs/2510.05194) · anonymized review repo [anonymous.4open.science/r/agentic-imaging-recommender-iclr-877D](https://anonymous.4open.science/r/agentic-imaging-recommender-iclr-877D) (not opened)
- **Verified:** Opened on 2026-12-08:
  - the arXiv abstract (v1, 6 Oct 2025, the only version);
  - HTML v1: Sec. 3.2–3.3 and 4.2, Tables 3, 4 and 7, Appendix A.1 and A.3.
- **What it does:** Parses the ACR "Narrative and Rating" documents for 30 conditions into about 1,800 (clinical variant, imaging procedure) items. Each item carries the ACR label: Usually Appropriate, May Be Appropriate or Usually Not Appropriate. About 64% are "Usually Not Appropriate"; non-consensus items are dropped, and the split is a stratified 70/30. LLaMA-3.1-8B is trained with LoRA and GRPO to output its reasoning and the label. Four rewards are compared:
  - a binary correct-label reward;
  - a format reward;
  - an LLM-judge score from Qwen1.5-1.8B;
  - "MedReason-Embed": the correct-label indicator times the mean maximum cosine similarity between the generated reasoning and the ACR gold reasoning.

  A separate agent maps diagnoses to ICD codes and retrieves PubMed evidence.
- **Key numbers:** ACR test split → macro-F1 / weighted-F1 (Table 3):

  | Variant | Macro-F1 | Weighted-F1 |
  |---|---|---|
  | Baseline | 33.5 | 37.1 |
  | SFT | 36.7 | 56.2 |
  | LLaMA-405B | 47.0 | 53.7 |
  | Citations | 45.6 | 56.6 |
  | LLM-judge reward | 52.7 | 65.6 |
  | MedReason-Embed | 51.6 | 65.6 |
- **Size / cost:** 8B with LoRA rank 32 and GRPO via Unsloth, on one A100 80 GB, for 200 steps (about 2 epochs; Table 7). The baseline run took about 2 hours, and MedReason-Embed 1.3× that (Table 4).
- **Use in our paper:** The nearest published guideline-verifiable reward for imaging decisions. The label comes from the guideline table, not from a judge, and a run costs GPU-hours. In CoRe-RGNet, `lookup_guideline` returns the ACR rating for a (finding variant, procedure) pair, and the reward checks each proposed procedure against it. Serves the goal: a verifiable guideline reward for the next-step agent.
- **Caveats:**
  - It scores a given (variant, procedure) pair; it does not generate next steps from a report.
  - It has no clinician evaluation and no reward-hacking analysis, and the plain LLM-judge reward did as well as the embedding reward.
  - The text says 2 epochs but the Fig. 5 caption says 4.
  - ACR licensing for a released dataset is not discussed.

### L3 MIMIC-IV-Note radiology + POE: MIMIC-IV-Note: Deidentified free-text clinical notes (radiology, radiology_detail), joined with MIMIC-IV hosp.poe
- **Ref:** Johnson et al., dataset (PhysioNet), v2.2, 2023 · [DOI 10.13026/1n74-ne17](https://physionet.org/content/mimic-iv-note/2.2/) · no code. Schema docs are in [github.com/MIT-LCP/mimic.mit.edu](https://github.com/MIT-LCP/mimic.mit.edu): `docs/iv/modules/note/radiology_detail.md` and `docs/iv/modules/hosp/poe.md`.
- **Verified:** On 2026-12-08:
  - Opened the PhysioNet MIMIC-IV-Note v2.2 page.
  - Read the official docs source for `radiology`, `radiology_detail`, `poe` and `poe_detail` in the MIT-LCP/mimic.mit.edu repo. The mimic.mit.edu pages themselves returned 404.
  - Did not open the MIMIC-IV PhysioNet page itself.
  - The linkage count below comes from the MIMIC-CXR-DB PhysioNet page (Oct 2026), opened the same day.
- **What it does:** Three tables together label "what was done next" after each MIMIC-CXR study: later imaging by exam name or CPT code, and Radiology or Consults orders placed after the study time.
  - `radiology` holds free-text reports for "x-ray, computed tomography, magnetic resonance imaging, ultrasound, and so on", with `charttime` and note types RR (report) and AR (addendum).
  - `radiology_detail` is an entity-attribute-value table that gives `exam_name`, `exam_code`, `cpt_code` and `parent_note_id` for each note.
  - MIMIC-IV `hosp.poe` holds provider orders with `ordertime`, `order_subtype`, `transaction_type` and `order_status`; `poe_detail` holds extra fields. `order_type` is one of: ADT orders, Blood Bank, Cardiology, Consults, Critical Care, General Care, Hemodialysis, IV therapy, Lab, Medications, Neurology, Nutrition, OB, Radiology, Respiratory, TPN.
- **Key numbers:** MIMIC-IV-Note → 2,321,355 radiology reports for 237,427 patients (PhysioNet page). MIMIC-CXR-DB → 146,333 of 377,095 radiographs (38.8%) fall inside an inpatient admission window (PhysioNet page, v1.0, 1 Oct 2026).
- **Size / cost:** n/a. The labels come from SQL joins on a CPU.
- **Use in our paper:** The label source for the reward and for the "agreement with actual orders" evaluation. Join each MIMIC-CXR study to the same patient's later exams (e.g., CT chest within a fixed window) and to Radiology or Consults orders, then split by patient. Serves the supervision goal. This step removes the need for a world model like L1's.
- **Caveats:**
  - The labels record one Boston centre's practice, not guidelines.
  - Follow-up done elsewhere is invisible, so "nothing done" is not a clean negative.
  - Only 38.8% of radiographs fall within an inpatient admission, so many CXRs will lack POE context (inference). The ED coverage of POE was not checked.

### L4 Dense vs outcome rewards for clinical agents: Safe Reinforcement Learning for Multi-Turn Clinical Agents: When Dense Rewards Beat Outcome Rewards
- **Ref:** Murphy et al., preprint, 2026 (v1, 9 Nov 2026) · [arXiv:2611.12728](https://arxiv.org/abs/2611.12728) · [github.com/csbrendan/Safe-Reinforcement-Learning-for-Multi-Turn-Clinical-Agents](https://github.com/csbrendan/Safe-Reinforcement-Learning-for-Multi-Turn-Clinical-Agents) (not opened)
- **Verified:** Opened the arXiv abstract and HTML v1 on 2026-12-08: Sec. 3–6, Tables 1–4, Fig. 3. The last ~32k characters of the HTML were not read.
- **What it does:** Builds three synthetic environments: refill triage, acute diagnostic work-up and dosing titration. Each has:
  - hidden clinical states;
  - a cost of 0.03 per question;
  - deterministic answers;
  - an exact adaptive oracle;
  - a hand-specified utility matrix.

  On each turn the policy emits one JSON action: ask about a finding, or commit. Three training regimes are compared:
  - outcome-only GRPO;
  - GRPO plus an information credit (the drop in posterior entropy over the hidden state, with weight λ);
  - a decoupled explore/exploit variant.

  The paper audits named failure modes: blind commitment, one-question collapse, premature commitment, unsupported escalation, hedging, over-gathering and high-risk regression.
- **Key numbers:** Diagnostics, 3 seeds (Tables 2–3):

  | Metric | Base | Outcome-only GRPO | Credit GRPO (λ = 0.2) |
  |---|---|---|---|
  | Overall value | +0.251 | +0.285 ± 0.027 | +0.313 ± 0.024 |
  | High-risk value | +0.160 | +0.098 ± 0.037 | +0.157 ± 0.057 |
  | High-risk support@12 | 0.50 | 0.33 ± 0.29 | 0.50 ± 0.00 |
  | Mean questions | 2.5 | 1.82 ± 0.11 | 2.08 ± 0.30 |

  Titration → the outcome-only GRPO one-question rate is 0.91 (Table 4).
- **Size / cost:** medgemma-4b-it with LoRA. Training runs on one node with a separate vLLM rollout server; GPU type and count are not stated.
- **Use in our paper:** Direct evidence, at our 4B/LoRA scale, that outcome-only GRPO raises mean reward while losing rare high-risk cases, and outcome-only GRPO is our planned reward shape. The next-step agent should add a per-tool-call information credit and report results by finding risk tier and per seed. Serves the safety and evaluation goals.
- **Caveats:** The environments are stylized, and the utility matrices are the authors' choices, not clinical outcomes. The high-risk subgroups are tiny (2 of 60 cases in diagnostics), and most other cells use one seed.

### L5 ProRubric: Scoring Higher, Answering Worse: Mitigating Reward Hacking in Rubric-Based RL via Protocol-Level Rubrics
- **Ref:** Liu et al., preprint ("Under Review"), 2026 (v1, 30 Sep 2026) · [arXiv:2609.38847](https://arxiv.org/abs/2609.38847) · [github.com/Estrellajer/ProRubric](https://github.com/Estrellajer/ProRubric) (not opened)
- **Verified:** Opened the arXiv abstract and HTML v1 on 2026-12-08: Sec. 1, 2.2, 5.1–5.2 and 7; Tables 2–3. Appendix A.4 (training configuration) was not read.
- **What it does:** The usual rubric reward has an LLM judge score each criterion, then takes a weighted sum of the verdicts. The paper shows this lets criteria compensate for one another: in medical consultation, the policy ticks more rubric items while its answers become less appropriate.
  - ProRubric keeps the same criteria but groups them offline into a few protocol-level dimensions. A dimension scores only if all its criteria hold and its failure clause does not fire. The optimizer is unchanged.
  - Training: rubrics from RubricHub's medical subset, with Doubao-mini as the reward judge.
  - Evaluation: appropriateness is scored on HealthBench physician-consensus criteria held out from training, with DeepSeek-V4-Pro as the judge.
- **Key numbers:** Qwen3-4B, medical (Table 3):

  | Policy | Rubric coverage | Held-out appropriateness |
  |---|---|---|
  | Untrained | 26.6 | 54.1 |
  | Additive rubric RL | 32.1 ± 1.2 | 26.0 ± 2.2 |
  | ProRubric | 35.0 ± 1.4 | 36.8 ± 2.7 |

  - Qwen3-8B → appropriateness 45.8 (ProRubric) vs 29.5 (additive rubric RL) (Sec. 5.2).
  - Seven-benchmark average, ProRubric vs additive rubric RL → 46.9 vs 45.6 at 4B and 52.2 vs 50.4 at 8B (Table 2).
- **Size / cost:** Qwen3-4B and Qwen3-8B in non-thinking mode; compute was not read.
- **Use in our paper:** If a clinician-written rubric enters the next-step reward, aggregate it as all-or-nothing protocol dimensions with failure clauses. Example: "nodule: CT recommended and interval given, and no follow-up for a finding the report calls benign". Always report a held-out physician criterion set that the training judge never saw. Serves the defence against reward hacking.
- **Caveats:** Single-turn, and scored by an LLM judge calibrated against physicians, not by clinicians. Even ProRubric stays well below the untrained model's appropriateness at 4B (36.8 vs 54.1), so in this setup rubric RL is still a net loss on the axis that matters.

### L6 MIMIC-CDM: Evaluation and mitigation of the limitations of large language models in clinical decision-making
- **Ref:** Hager et al., Nature Medicine, 2024 · [DOI 10.1038/s41591-024-03097-1](https://doi.org/10.1038/s41591-024-03097-1) (PMC11405275) · dataset [MIMIC-IV-Ext-CDM v1.1, DOI 10.13026/ztyg-ah64](https://physionet.org/content/mimic-iv-ext-cdm/) · framework github.com/paulhager/MIMIC-Clinical-Decision-Making-Framework (named in search results; UNVERIFIED, not opened)
- **Verified:** Opened the PhysioNet dataset page and the Europe PMC record (title, authors, abstract) on 2026-12-08. nature.com redirected to a login, so the figures were not read.
- **What it does:** The dataset holds 2,400 real MIMIC-IV patients with appendicitis, cholecystitis, diverticulitis or pancreatitis. Each case holds:
  - history and physical exam;
  - first lab values and microbiology;
  - radiology reports (findings only);
  - procedures and the discharge diagnosis.

  The framework is interactive. The model gets the history, requests exams one at a time and receives only what it asks for. It then gives a diagnosis and a treatment plan, which are compared with what physicians did and with guidelines. The abstract reports that current LLMs:
  - diagnose significantly worse than physicians;
  - "follow neither diagnostic nor treatment guidelines";
  - "cannot interpret laboratory results";
  - often fail to follow instructions;
  - are sensitive to the quantity and order of information.
- **Key numbers:** Dataset page:
  - 2,400 patients: 957 appendicitis, 648 cholecystitis, 257 diverticulitis, 538 pancreatitis.
  - 5,959 radiology reports, including 1,728 chest X-ray, 1,836 abdominal CT and 1,325 abdominal ultrasound.
  - 138,788 lab results from 480 tests; 395 unique procedures.
  - Model accuracies were not read.
- **Size / cost:** n/a (dataset and evaluation framework).
- **Use in our paper:** A ready evaluation protocol for ordering behaviour: the model requests only what it wants, and its choices are compared with clinicians' actions and with guidelines. Its 1,728 CXR reports come from abdominal admissions, so they can serve as a specificity stress test: the agent should mostly propose no chest follow-up (inference). Serves the evaluation goal.
- **Caveats:** Abdominal pathologies only, first lab values only, and the models tested date from 2024. The guideline-adherence numbers are in figures that were not read.

### L7 Evidence-seeking RL: Reinforcement Learning for Evidence-Seeking Diagnostic Reasoning with Large Language Models
- **Ref:** Hua et al., preprint, 2026 (v1, 3 Jul 2026) · [arXiv:2607.02983](https://arxiv.org/abs/2607.02983) · no code (the paper promises source-case URLs only; the in-house set is not released)
- **Verified:** Opened the arXiv abstract and HTML v1 on 2026-12-08: Sec. 3.2, 4.1–4.2 and 5.3; Tables 1, 2 and 5; Appendix A.4 and A.6. The last ~32k characters were not read.
- **What it does:** Frames pathology diagnosis as iterative evidence seeking: the model proposes a differential and requests exams, and a retrieval-based simulator answers. The simulator, RAGES, holds more than 24,000 links between 1,629 diseases and 465 IHC markers, and DeepSeek-R1 writes its results. Qwen2.5-7B-Instruct is trained with GRPO, with Qwen2.5-32B as the verifier. The reward has four parts:
  - a rank-weighted diagnosis term;
  - an exam bonus of 0.1, given only when the requested exams discriminate among the candidate diagnoses;
  - a hacking penalty of 0.3 for contradictions or vague "differential-as-mirror" answers;
  - a cost of 0.5 per format violation.
- **Key numbers:**
  - Differential accuracy, overall (Table 1) → RL-7B 64.8 [61.1, 67.0], vs Qwen2.5-72B 62.4, QwQ-32B 63.6, DiagAgent-14B 57.5.
  - Final-diagnosis accuracy (Table 2) → RL-7B 38.2, vs QwQ-32B 48.2 and Qwen2.5-72B 45.0.
  - MedQA-EN zero-shot → 52.5, vs 53.5 for the base model (App. A.4).
  - LLM-judge vs human agreement → Cohen's κ 0.62–0.74.
- **Size / cost:** 7B policy; 8 H100 (4 for training, 4 for the verifier) for about 40 hours, using OpenRLHF.
- **Use in our paper:** Two reward pieces for next-step options:
  - credit an option only if it would discriminate between the diagnoses the report leaves open;
  - penalize detectable hacks explicitly.

  Also its named failure, "thoroughness bias" (redundant exams for every candidate diagnosis), which we should measure as an over-ordering rate. Serves next-step reward design.
- **Caveats:** Pathology (IHC) with Chinese training data, not imaging, and the simulator's plausibility is not evaluated directly. Final-diagnosis accuracy trails larger models.

### L8 Offline-RL reexamination: Position: Reinforcement Learning in Dynamic Treatment Regimes Needs Critical Reexamination
- **Ref:** Luo et al., ICML 2024 (PMLR 235:33432–33465) · [proceedings page](https://proceedings.mlr.press/v235/luo24f.html), [arXiv:2405.18556](https://arxiv.org/abs/2405.18556) · [github.com/GilesLuo/ReassessDTR](https://github.com/GilesLuo/ReassessDTR)
- **Verified:** Opened the PMLR proceedings page (abstract) on 2026-12-08. The arXiv version, titled "...Needs Critical Reassessment", was seen in search results only.
- **What it does:** A position paper on the offline-RL treatment-policy line that began with the AI Clinician (cited here only as a cautionary origin). It names three problems:
  - "inconsistent and potentially inconclusive evaluation metrics";
  - "the absence of naive and supervised learning baselines";
  - the varied RL formulations across studies.

  A case study on a public sepsis dataset backs them up.
- **Key numbers:** Sepsis → "more than 17,000 evaluation experiments". RL results "can significantly vary with changes in evaluation metrics", and RL "can be surpassed by random baselines subjected to policy evaluation methods and reward design" (abstract; tables not read).
- **Size / cost:** n/a.
- **Use in our paper:** The reason not to run multi-step offline RL on MIMIC trajectories. Instead, use one-step rewards (a contextual bandit) against the logged next steps (L3), plus guideline verifiers (L2). Always report naive and supervised baselines: copy the report's own recommendation sentence, the most frequent next exam per finding, and SFT only. Serves experimental design and safety.
- **Caveats:** Sepsis treatment, not imaging follow-up. It shows that evaluation is fragile; it does not show a specific harm to patients.

## Ideas for RL-based next-step advice

### What the evidence says (key questions)
- **Supervision.** Four sources exist; none is CXR-specific and used for RL.
  - Logged next steps: possible from the L3 schema. L1 did the same on MIMIC-IV for labs, microbiology and radiology, with a set-F1 reward. MIMIC-CXR-DB adds no orders (see Checked, not kept). No published MIMIC-CXR → subsequent-imaging label set was found.
  - Recommendations stated in the report: H5, and the LREC 2026 corpus (not kept).
  - Guidelines: no public machine-readable ACR Appropriateness Criteria was found. L2 parsed the narratives for 30 conditions, H7 retrieves ACR text, and Fleischner covers only CT-detected nodules.
  - Simulators: L1 (an EHR world model), L6 (interactive, on real data), L4 (synthetic, with an exact oracle) and L7 (a retrieval simulator, for pathology). DoctorAgent-RL and Doctor-R1 simulate dialogue, not the steps after imaging.
- **Methods.** Every kept 2025–2026 RL paper uses GRPO.
  - Verifiable rewards: a guideline label (L2), set-F1 against logged actions (L1), deterministic outcomes (L4).
  - Judged rewards: L5, and L7's verifier.
  - Multi-step offline RL on EHRs is the cautionary lineage (L8).
  - No Lagrangian or constrained RL for clinical LLM agents was found. L4's "safe" means dense credit plus evaluation by risk tier.
  - No paper trains conformal abstention into a next-step recommender. MedAbstain (not kept) shows LLMs often fail to abstain. G1, G3 and G5 remain the tools.
- **Evaluation and failures.** Metrics in use:
  - P/R/F1 against logged actions (L1);
  - guideline concordance as macro-F1 against ACR labels (L2), or guideline adherence (L6);
  - physician-validated cases and rubrics (L1), and human-rated subsets (L7);
  - risk-tier slices and support@k (L4).

  No kept paper reports a harm-weighted error; L4's utility matrix is the closest. Failures reported:
  - rubric coverage up while appropriateness roughly halves (L5);
  - premature commitment, one-question collapse and high-risk regression under outcome-only GRPO (L4);
  - hallucinated contradictions, vague answers and "thoroughness bias" over-ordering (L7);
  - a small loss of general skill (L7, MedQA 52.5 vs 53.5).
- **Regulation (H2) → rules for what the module learns from and outputs.** Item (c) is an inference; the rest follow H2 directly.
  - (a) Input is radiologist-signed report text only. Train and evaluate on signed MIMIC-CXR reports, never on CoRe-RGNet's generated report or on image features; otherwise Criterion 1 fails and the module is a device.
  - (b) Each displayed option carries its basis: the guideline entry with its version or date, the report span used, and the knowns and unknowns. All of this is machine-checkable, so it can be a reward term.
  - (c) Logged orders (L3) may shape the reward and serve evaluation, but cannot be shown as the basis, because "what clinicians did" is not a reviewable guideline.
  - (d) Time-critical findings stay with the clinician: the module emits a fixed "notify clinician" or defer output, and the reward pays for it.
  - (e) Shown citations increase false reliance (H8), so a clinician study must measure over-acceptance.

### Ranked ideas (feasibility × novelty)
1. **Guideline-verified set reward with provenance (single-step GRPO with tools).** Feasibility high, novelty high: no paper trains RL for next-step advice from CXR reports.
   - *Data:* signed MIMIC-CXR reports, split by patient.
     - The finding extractor yields (finding, attributes).
     - A fixed option catalogue: no follow-up, repeat CXR at an interval, CT chest with or without contrast, CTPA, echo, referral, notify clinician.
     - The reference set comes from a rule table built from ACR Appropriateness Criteria chest variants (L2-style parsing), plus the report's own recommendation sentence (`detect_followup`, H5).
   - *Reward:*
     - set-F1 against the rule engine's option set (deterministic, so it can be recomputed);
     - a provenance term: each option must cite a guideline-table ID with its version and a report span that matches the input exactly (checked by lookup and string match);
     - a penalty for uncited options, and for anything other than "notify clinician" on time-critical findings;
     - ToolRL format, tool-name and argument terms (H6).
   - *Algorithm:* SFT on rule-engine traces, then Dr. GRPO or DAPO with LoRA on Qwen3.5-2B/4B.
   - *Evaluation:*
     - guideline concordance per option class (L2-style macro-F1) on held-out patients;
     - agreement with logged next imaging (L3), reported separately;
     - clinician review of about 200 cases, with a harm-weighted error in which a missed urgent follow-up costs more than an unneeded CT;
     - L8 baselines: the rule engine alone, copying the report's recommendation sentence, and SFT only.
   - *Main risk:* if the rule engine defines the reward, the policy may add nothing over the rules. Gains must show on multi-finding, hedged or paraphrased reports.
   - *16–24 GB:* yes. The outputs are short, and L2 trained an 8B LoRA on one A100 80 GB, with about 2 h for its baseline run.
2. **Logged-next-step bandit reward, filtered by guideline concordance.** Feasibility high, novelty high: no CXR label set like this was found.
   - *Data:* each MIMIC-CXR study → later exams in `radiology_detail` (`exam_name` or CPT, with `charttime`), and `poe` Radiology or Consults orders within a window (L3).
   - *Reward:* one-step set-F1 against the logged next steps (L1-style), used only where the logged action agrees with the rule engine. Discordant cases are held out for analysis. Verified by re-running the SQL.
   - *Algorithm:* single-step GRPO, i.e. a contextual bandit with no value bootstrapping, which avoids L8's failure modes.
   - *Evaluation:* P/R/F1 against logged actions on held-out patients; sensitivity to the window (30, 90 and 365 days); review of the discordant cases.
   - *Main risk:* practice varies, and follow-up outside the system is invisible, which creates false negatives. The concordance filter may also remove exactly the hard cases.
   - *16–24 GB:* yes.
3. **Conformal option sets with a learned defer (two defer types).** Feasibility high, novelty medium-high.
   - *Data:* the labels from Ideas 1–2. The calibration split must be disjoint from RL training (the memo's D_cal fix).
   - *Procedure:* post-hoc split conformal or conformal risk control (G5) on the policy's option scores, so that the guideline-concordant option is in the shown set with probability at least 1−α.
     - If the set exceeds k options, or the finding is time-critical, the module defers.
     - There are two defer labels, following CliniCARE-Bench (see Checked, not kept): "lack of data" and "medically ambiguous".
     - An optional RL term rewards deferring when the rule engine itself is ambiguous.
   - *Evaluation:* empirical coverage, mean set size, defer rate, and harm-weighted error among the outputs not deferred, each per risk tier.
   - *Main risk:* exchangeability breaks across sites and over time, and coverage holds for the label, not for clinical truth.
   - *16–24 GB:* yes; it runs post hoc on a CPU.
4. **Information credit for tool calls, with evaluation by risk tier.** Feasibility medium-high, novelty medium.
   - *Data:* as in Idea 1, but multi-turn with `lookup_guideline`, `detect_followup` and the finding extractor.
   - *Reward:* the terminal Idea-1 reward, plus λ times the change a call makes to the rule engine's candidate set, minus a cost per call. This adapts L4's entropy-reduction credit, and it is verifiable because the tools are deterministic.
   - *Algorithm:* multi-turn GRPO, LoRA on 4B, with at least 3 seeds.
   - *Evaluation:* slices by risk tier (critical, urgent, routine, none); support@k on the high-risk tier; one-call-collapse and over-gathering rates; results per seed (L4).
   - *Main risk:* the policy may spam tools to collect credit, and the tiny high-risk slices give unstable estimates.
   - *16–24 GB:* yes.
5. **Protocol-level clinician rubric with held-out physician criteria.** Feasibility medium, novelty medium.
   - *Data:* 300–500 signed reports. A radiologist writes 5–8 protocol dimensions with failure clauses, plus a separate held-out criterion set for evaluation (L5).
   - *Reward:* all-or-nothing per dimension, checked deterministically where possible and otherwise by a small local judge.
   - *Algorithm:* GRPO, LoRA on 4B.
   - *Evaluation:* the gap between coverage and held-out appropriateness (to detect hacking), plus clinician review.
   - *Main risk:* it is still hackable: L5's best result is 36.8 against 54.1 for the untrained model. It also costs clinician time.
   - *16–24 GB:* yes, if the judge is deterministic or a quantized model of at most 4B. A larger judge needs a second GPU or an API.
6. **DiagGym-lite: simulate the result of the proposed next test.** Feasibility low, novelty medium-high.
   - *Data:* pairs of a CXR report and the same patient's later CT chest report (L3).
   - *Reward:* whether the simulated follow-up resolves the report's uncertainty, as judged through the simulator. This is only weakly verifiable.
   - *Algorithm:* multi-turn GRPO.
   - *Evaluation:* L1's metrics, plus clinician checks of the simulator's fidelity.
   - *Main risk:* simulator fidelity, outcome-only collapse (L4), and compute.
   - *16–24 GB:* no for the full version (L1's RL used 32 A100s). A single-modality toy version might fit.

## Checked, not kept
- MIMIC-CXR-DB (PhysioNet v1.0, 1 Oct 2026, DOI 10.13026/gy0s-e371): opened. It links 146,333 of 377,095 radiographs to inpatient admissions, but has no orders, procedures or subsequent-imaging tables, and its labs have no timestamps.
- MIMIC-Note-Extract (arXiv:2611.04685, ML4H 2026): opened the abstract. It gives structured discharge-summary sections from 300,720 summaries; no imaging follow-up fields are named.
- CliniCARE-Bench (arXiv:2608.07796, Aug 2026): opened the abstract. It asks for audit verdicts with calibrated abstention ("Lack of Data" vs "Medically Ambiguous") over 750 cases, not next-step orders. Its defer taxonomy is reused in Idea 3.
- MedAbstain, "Knowing When to Abstain" (arXiv:2601.12471, EACL 2026): opened the abstract. It covers abstention in medical multiple-choice QA; LLMs often fail to abstain, and explicit abstain options help. The abstract has no numbers and the paper has no code.
- Park et al., follow-up imaging corpus (LREC 2026, DOI 10.63317/5eve2chrhdy5): opened. It has 6,393 reports from 586 patients, inter-annotator F1 0.846 and GPT-4o F1 0.832. The label definition and data availability are not stated, and it overlaps H5.
- DoctorAgent-RL (arXiv:2505.19630): seen in search results only, UNVERIFIED. It learns doctor–patient questioning dialogue, not the steps after imaging.
- Doctor-R1 (arXiv:2510.04284; ICLR 2026 according to a search summary): UNVERIFIED. It covers clinical inquiry dialogue.
- ClinicalGPT-R1 (arXiv:2504.09421): UNVERIFIED. It does diagnosis reasoning with no next-step actions.
- MedAgentGym (arXiv:2506.04405): UNVERIFIED. It is a generic environment for code-based EHR reasoning.
- AgentClinic: UNVERIFIED. It is a dialogue benchmark with simulated patients.
- Rubrics as Rewards (arXiv:2507.17746): UNVERIFIED. It is the origin of rubric RL, superseded for our purposes by L5.
- Reward Hacking in Rubric-Based RL (arXiv:2605.12474; a NeurIPS 2026 poster according to a search listing): UNVERIFIED.
- DobicVLM (arXiv:2607.18988): UNVERIFIED. It uses a report-text reward, which is out of scope; a search snippet says it lists a referral component as future work.

## Gaps
- **No direct precedent.** No 2024–2026 paper, including those from July to December 2026, trains RL to give next-step advice from CXR findings or reports. The closest are L1 (an EHR world model), L2 (ACR narratives), H3 (a chest-CT report agent) and H4 (CXR reasoning).
- **No ready labels.** There is no public, machine-readable ACR Appropriateness Criteria dataset. L2's parsing code sits behind an anonymized link, and ACR licensing is unknown. Fleischner covers CT-detected nodules only, and no rule encoding for CXR-detected nodules was found. Nor was a published MIMIC-CXR → "subsequent imaging performed" label set found; it has to be built from L3.
- **Unchecked data facts.**
  - The MIMIC-IV PhysioNet page was not opened, and POE coverage of ED encounters was not checked.
  - The share of MIMIC-CXR studies followed by a CT within a window is unknown.
  - Whether radiology reports outside an admission have a `hadm_id` was not checked.
- **Missing evidence.** No harm-weighted error metric, no constrained (Lagrangian) clinical LLM RL, and no prospective clinician review of RL next-step advice was found.
- **Not read in full.**
  - Hager et al.'s figures (nature.com required a login; only the abstract was read).
  - DiagGym's world-model size and release licence.
  - ProRubric's compute (Appendix A.4).
  - L4's GPU type.
  - The tail ends of the L4 and L7 HTML pages.
  - All the repos linked from L1, L2, L4 and L5.
