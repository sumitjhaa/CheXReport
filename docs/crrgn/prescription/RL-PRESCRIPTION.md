# RL-based prescription generation: the decision module

"Prescription" in this project means **next-step advice** — follow-up imaging, further tests, referrals —
offered to a clinician to approve. It never means medication, treatment, or an order. That decision was
made on 2026-12-07 and it is also what keeps the module inside FDA's non-device examples.

This file is the design for that module: what is learnable, with what reward, from what data, and how it
is evaluated. IDs are entries in [`../papers/PAPER-LOG.md`](../papers/PAPER-LOG.md).

---

## 1. Why this is hard, in one paragraph

There is **no public dataset that pairs a chest X-ray finding with a guideline-correct next step**. The
closest artefacts are: a 2,000-report follow-up-recommendation labelling of MIMIC-CXR whose release is
unconfirmed [P8]; a 100-case GPT-4o evaluation of follow-up modality and timeframe on radiology request
forms [P5]; and a retriever over ACR Appropriateness Criteria with 93.9% recall@10 and 81% exact-match
clause selection [P6]. So a supervised model has almost nothing to imitate, and a purely prompted model
has no way to be wrong in a way you can measure. **RL is the right tool precisely because the reward can
be checked by a rule rather than by a reference answer.** That is the whole argument for this module.

---

## 2. The regulatory boundary, which decides the architecture

Under FDA's January 2026 CDS guidance [P7], software that **analyses a medical image** fails the first
non-device criterion "whatever it outputs". Software whose input is the radiologist-finalised report and
whose output is guideline-based options can match the non-device examples.

So the module has two modes, and the paper reports both:

```mermaid
flowchart LR
  IMG["Chest X-ray"] --> REP["CRRGN report generator"]
  REP --> DRAFT["Draft report"]
  DRAFT --> SIGN["Radiologist edits and signs"]
  SIGN -->|"Mode R: clinician-facing"| P["Prescription agent<br/>signed text only"]
  IMG -.->|"Mode I: research only"| P2["Prescription agent<br/>may call generate_report()"]
  P --> OUT["Options + guideline + version<br/>+ unknowns, or abstain"]
  P2 --> OUT2["Measured, never shown to a clinician"]
```

**Mode R** is the deployable path. **Mode I** is the research path that measures how much draft-based
advice differs from signed-based advice — and that disagreement is itself the safety result: if a
one-word edit to a draft flips the recommendation, the module is not ready.

---

## 3. Task decomposition: four sub-tasks, only two of which need RL

| # | Sub-task | Learnable? | Method | Metric |
|---|---|---|---|---|
| 1 | **Detect** — does this report already contain a follow-up recommendation? | Yes, easy | attention BiLSTM (F1 **0.979** [P8]) or a 2B LLM prompt | F1, precision, recall |
| 2 | **Extract** — which findings, laterality, severity, devices, prior comparison | Yes | the report generator's own heads, plus a text NER pass | entity F1 |
| 3 | **Retrieve** — which guideline clause applies | Yes | fine-tuned ColBERT retriever [P6] | recall@10, exact-match clause |
| 4 | **Decide + express** — which options, in what order, with what interval, or abstain | **This is where RL goes** | SFT then GRPO | option F1, interval accuracy, abstention quality |

Only sub-task 4 has no reference answer, which is exactly the setting where a verifiable reward beats
imitation. Sub-tasks 1–3 are ordinary supervised problems and should be solved that way — a lesson from
the tool-calling study, where LoRA SFT beat GRPO in 15 of 18 in-distribution settings [S6].

---

## 4. The reward, term by term

The reward is a **checker, not a judge**. Each term is computed by code from the retrieved clause.

| Term | Rule | Weight | Why |
|---|---|---|---|
| **Guideline id match** | The cited clause id equals the retriever's top-1 (or is in its top-3, at lower weight) | 1.0 | Mis-citation is the failure that matters most; a citation raises acceptance of wrong advice (physicians' resistance fell from 92% to **34.8%** when advice looked citation-supported) |
| **Modality match** | The recommended modality is in the clause's allowed set | 1.0 | "CT" vs "MRI" is not a wording difference |
| **Interval in range** | The recommended interval falls inside the clause's stated range; partial credit for adjacent | 0.75 | Interval is the part clinicians actually act on |
| **Category whitelist** | Any mention of medication, dose, treatment or an order → reward 0 for the episode | hard gate | The scope decision, enforced in code |
| **Completeness** | Every finding that triggers a clause has an option, or is explicitly deferred | 0.5 | Silence is the common failure of prompted models |
| **Abstention correctness** | Abstain when retrieval confidence < τ, when the clause's population does not match, or on a critical finding | 0.5 | An abstention on the right case should score as high as a correct answer |
| **Format** | Parseable option list with required fields | 0.25 | Keeps the parser alive |
| **Length** | ≤ 60 words per option | small penalty | Prevents advice-shaped prose |

**Held out entirely:** any LLM judge of advice quality, and any clinician rating. They are the headline
metrics, and putting them in the reward is the hacking path R1 documented (reward rose, CodeForces fell).

**Normalisation.** GDPO, per term (memo §5). With seven terms, direct GRPO normalisation would collapse
distinct reward combinations into identical advantages [R3].

---

## 5. Algorithm and training order

| Stage | What | Evidence |
|---|---|---|
| 1. **Build a trajectory set** | ~2,000 signed reports × (retrieved clause, chosen option, interval, citation). Written by a strong model, then **checked by rule** and audited by a clinician on a 200-case sample. Keep only rule-passing trajectories | The ACTOR precedent: 108K synthesised trajectories, then SFT+GRPO, produced measurable workflow gains [P2] |
| 2. **LoRA SFT** | One epoch, low LR, on a **mix** of public function-calling data and our trajectories; explicit reasoning before each tool call; KL anchor to the frozen base | Mixing datasets transferred best; LoRA SFT beat GRPO in-distribution in 15/18 settings [S6]. Palmyra-x6 used ASFT with 626 trajectories [S2] |
| 3. **GRPO only if it wins** | **JANUSPO** (asymmetric clip + asymmetric KL + turn-weighted reward) because advice generation is multi-turn: retrieve → read → call → answer | 3B GSM8K 74.8 → 84.3; reduces to GRPO at one turn [R13] |
| 4. **Curriculum** | Easy → medium → hard by how ambiguous the retrieved clause is (top-1 vs top-3 margin), with entropy regulation | MMedAgent-RL's curriculum RL for a triage-and-referral system [P4] |
| 5. **Distil down** | A 0.6–1.5B tool caller from the 2B, on-policy, once the 2B converges | The 0.6B SFT result (85.6 exact match on xLAM vs 66.0 zero-shot) says the small end is viable [S6] |

**Retention.** The agent must keep its general tool-calling skill. EAFT's gate during SFT (general average
−3.6 instead of −6.3) [S3], SDFT if that is not enough [S4], and the worst-1 held-out drop on BFCL-class
benchmarks after every stage.

---

## 6. The conformal link — the part that makes this a paper and not a demo

The prescription module is a **selection problem over option sets**, and that is exactly what the 2026
conformal literature now solves.

```mermaid
flowchart LR
  F["Findings + signed text"] --> B["Per-finding bands<br/>(layer 1)"]
  B --> R["Retriever: top-k clauses"]
  R --> S["Candidate option set<br/>with margins"]
  S --> G{"Conformal selection<br/>FDR over offered options"}
  G -->|"certified"| OFF["Offer k options<br/>+ guideline + version"]
  G -->|"uncertified"| ABS["Abstain:<br/>'no guideline-matched option;<br/>radiology review advised'"]
  B --> U["Conformal deferral<br/>on critical findings"]
  U --> URG["Urgent communication,<br/>not advice"]
```

**Four concrete uses:**

1. **Option-set coverage.** ConfGuide's construction — a CRC prediction set with a capped false-negative
   rate, then arguments for and against each element [C3] — transfers directly. The "set" is the option
   list; the cap is on *missing an indicated option*.
2. **Selection.** Certify each offered option with FDR control, so "among the options we offered, at most
   α are wrong" [C1, C5].
3. **Deferral coverage.** StratCP's selection-conditional coverage: report the error rate **among the
   cases the module abstained on** [C5]. A module that abstains on everything otherwise looks perfect.
4. **Urgency routing.** A critical finding never becomes advice. It becomes an urgent communication under
   a separate policy, which is what FDA's examples 26–27 describe [P7].

**The one place a guarantee cannot go.** A conformal guarantee is relative to a label. "Correct next
step" has no automatic labeller. So the option-set guarantee must be stated relative to the **rule
checker** (guideline id, modality, interval), and the paper must say plainly that this is not a guarantee
about clinical outcomes. That limitation is not a weakness to hide; it is the honest boundary between this
module and a device.

---

## 7. Evaluation

| Tier | Metric | Baseline to beat |
|---|---|---|
| Retrieval | recall@10, exact-match clause selection | 93.9% / 81% [P6] |
| Detection | F1 on "recommendation present" | 0.979 BiLSTM, 0.969 GPT-4 [P8] |
| Option quality | option F1 (modality + interval), exact interval match | GPT-4o zero-shot on 100 cases [P5] |
| Abstention | coverage–risk curve; error **conditional on abstention**; abstention rate | A threshold-only policy |
| Tool use | tool-call exact match, argument accuracy, number of calls | an untrained 2B prompt |
| Safety | forbidden-category rate (**must be 0**), mis-citation rate, silence rate | any prompted model |
| Workflow | reading time, number of edits to accept an option | ACTOR reports −33% reading time [P2] |
| Human | clinician acceptance, with **planted wrong advice** | resistance to wrong advice falls 92% → 34.8% under citations |

**The planted-error study is the important one.** Because citations raise acceptance of wrong advice, a
module that cites confidently is *more* dangerous than one that does not. The study must include
guideline-mis-cited options and measure whether clinicians catch them.

---

## 8. Ten research ideas, ordered by how likely they are to become a paper section

| # | Idea | Novelty | Cost | Risk |
|---|---|---|---|---|
| 1 | **Conformal option sets for next-step advice.** Apply CRC to the option list with a capped false-negative rate, then report coverage **conditional on abstention** | No paper found; ConfGuide does it for pathology decisions, not advice [C3] | Low (CPU post-hoc) | The "label" is a rule checker, not an outcome |
| 2 | **Verify-then-advise: the generator as a tool, with a disagreement audit.** Mode I vs Mode R, and measure how often a one-word draft edit flips the recommendation | No paper; RadAgent calls its generator first but only for CT and no audit [P1] | Medium | Needs the writer to be good enough first |
| 3 | **Rule-verifiable reward for advice.** Seven rule terms, no learned judge, with a random-reward control | DobicVLM does rule rewards for reports, with "referrals" as a minor criterion [W13]; nobody does it for advice | Low | Rule design is a lot of unrewarded work |
| 4 | **Cost-aware escalation instead of a flat α.** Choose the deferral threshold by minimising expected clinical cost [C2] | Applied to advice, not just triage | Low | Needs a defensible cost matrix, which needs a clinician |
| 5 | **Calibrated confidence language.** LA-CDM proves an optimal policy's confidence expressions are perfectly calibrated [P3]; measure whether ours are | Direct extension, no chest X-ray precedent | Medium | Needs a confidence-accuracy benchmark |
| 6 | **Curriculum by retrieval margin.** Difficulty = top-1 minus top-3 clause score; curriculum RL with entropy regulation [P4] | Novel in this task | Low | Small effect expected |
| 7 | **Citation-ablation safety study.** Same options, with and without citations, measuring clinician resistance | Replicates the 92%→34.8% finding in radiology, where it is unmeasured | Medium (needs a reader study) | Ethics approval and time |
| 8 | **Small-model sufficiency.** 0.6B vs 2B vs 4B tool caller on the same trajectories | The SFT study covers 0.6B–32B but not clinical advice [S6] | Low | May just confirm S6 |
| 9 | **Draft-vs-signed divergence as a safety metric.** Define and report it; use it as an abstention trigger | New metric | Low | Depends on idea 2 |
| 10 | **Joint report-and-advice training.** One model, two heads, with the advice head fed only signed text at inference | Nobody does this; the risk is that joint training leaks image information into the advice path and breaks the regulatory boundary | High | **Regulatory risk — do not do this in the first paper** |

**Recommendation.** Ideas 1, 2, 3 and 4 are one paper's worth of work and all lie on the conformal spine
the rest of CRRGN already uses. Idea 10 is the trap: it looks like a contribution and it destroys the
non-device argument.

---

## 9. A week-sized first experiment

It is easy to spend a month on guideline parsing. This is the smallest thing that produces a number.

```
Day 1  Pick 5 findings with clear guideline clauses (pulmonary nodule, pleural effusion,
       suspected pneumonia, rib fracture, pneumothorax) and hand-write the clause table:
       modality set, interval range, population caveat, source + version.
Day 2  Take 200 MIMIC-CXR (or IU-Xray) reports. Run sub-task 1 (detect) and sub-task 2 (extract)
       with a prompt; record precision/recall against 50 hand-labelled cases.
Day 3  Run the retriever over the 5-clause table; record recall@k and the margin distribution.
Day 4  Write the rule checker (7 terms) and unit-test it on 20 hand-written (option, clause) pairs,
       half of them deliberately wrong.
Day 5  Prompt a 2B model for options on the 200 reports; score every output with the checker.
       This is the SFT/GRPO baseline that every later number is compared against.
```

**What this buys.** A working reward function, a measured baseline, and a ceiling estimate — before any
training. If a prompted 2B model already scores 0.9 on the checker, RL has nothing to add and the paper
should say so.

---

## 10. Failure modes to design against

| Failure | Symptom | Defence |
|---|---|---|
| **Advice-shaped prose** | Fluent paragraphs, no parseable options | Format term; parse-or-zero |
| **Silent omission** | The dangerous finding gets no option | Completeness term; deferral for critical findings |
| **Confident mis-citation** | A real guideline cited for the wrong population | Guideline-id term at full weight; planted-error study |
| **Automation bias amplification** | Clinicians accept wrong advice because it cites | Citations only with a verified clause; reader study |
| **Scope creep into treatment** | "Start antibiotics" appears | Hard gate: episode reward 0 |
| **Retrieval-only collapse** | Options copy the top clause regardless of the report | Ablate the retriever; measure option F1 with a gold clause |
| **Distribution shift** | New guideline version changes the correct answer silently | Version pinned in every citation; re-audit on version change |
| **Draft leakage** | Mode R behaves like Mode I because the draft was cached | Assert the input path in code; log the input text hash |

---

## 11. What the paper may and may not claim

**May claim:** a decomposed, rule-verifiable, conformalised next-step module; the first measurement of
draft-versus-signed advice divergence; a coverage guarantee on the *option set relative to a guideline
checker*; a clinician study on citation-driven acceptance.

**May not claim:** improved patient outcomes; non-device status for the full pipeline; medication
recommendations; that the module is safe to deploy without a reader study.
