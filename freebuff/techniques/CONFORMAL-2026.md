# Conformal prediction for generation in 2026: selection, abstention, deferral

The project's `conformal-worst-class` repo answers "who does the guarantee leave out?" for
**classification**. Chest X-ray reports are not classification: one image carries several findings, the
output is free text, and "no finding" is a valid answer. This file is the map from 2026 methods to the
three decisions CRRGN has to make.

IDs are entries in [`../papers/PAPER-LOG.md`](../papers/PAPER-LOG.md).

---

## 1. The four problems, and who solves each

| Problem | Question | 2026 answer | Used for |
|---|---|---|---|
| **Coverage** | Does the set contain the truth? | Split CP, Mondrian, Clustered-PAC, CRC | Layer 1: per-finding bands |
| **Selection** | Among the things I produced, which may I trust? | Conformal Alignment, StratCP, SCoRE | Layer 3: certify or escalate |
| **Abstention** | Should I answer at all, and how much? | CAP (learned risk level), IntroConformal (training-free factuality) | Layer 2 and the escalation policy |
| **Deferral** | When I hand off, what do I still owe? | StratCP (coverage *conditional on deferral*), cost-aware deferral | The escalation arm |

The distinction matters because the three have different guarantees, and a paper that reports one while
claiming another is wrong. Selection controls the error **among certified cases**; coverage controls the
error **among all cases**; deferral-conditional coverage controls the error **among the cases you
refused to decide**.

---

## 2. The 2026 state of the art

### 2.1 Conformal selection (the report gate)

| Method | Mechanism | Number |
|---|---|---|
| **Conformal Alignment** [C1] | Train an alignment predictor on `D_design`; set a threshold on `D_cal` so the FDR among selected outputs is ≤ α | Certifies generated MIMIC-CXR reports; realised FDR tight at target; "hundreds of reference data suffice" |
| **StratCP** [C5] | Stratified conformal: per-patient decision on whether a foundation-model prediction may guide care, FDR-controlled, **plus prediction sets with coverage conditional on deferral** | Applies to retinal imaging, H&E histopathology and longitudinal data |
| **SCoRE** [C6] | Selective conformal risk control with e-values, for **any** bounded continuously-valued risk and graded asymmetric errors | Two kinds of guarantee on the risk among trusted cases |

The scoping review [C8] collects the numbers: on MIMIC-CXR, Conformal Alignment reaches EFDR 0.234 at
target 0.2 with power 0.604, and COIN-CP reaches EFDR 0.224 with power 0.844.

**What this means for us.** The report gate is a *selection* problem, so its metric is the realised FDR
among certified drafts plus the certification rate (power). Reporting coverage there would be a category
error.

### 2.2 Learned abstention (CAP)

**CAP** [C4] integrates CP with deep RL to learn a **per-instance** conformal risk level: for each input
the policy chooses point prediction, set prediction, or full abstention, driven by downstream utility.
It introduces **Policy-Calibrated Coverage** so the empirical coverage of the learned policy reliably
estimates its true expected performance, and reports:

- 90% target coverage maintained;
- hallucination-detection AUROC **+22.2%**;
- uncertainty-guided selective generation AUARC **+21.2%**;
- calibration error reduced by **>70%**;
- extends to free-form generation by learning an optimal risk level **per sub-claim**.

**This is the single most relevant 2026 paper for CRRGN**, because it is the only one that puts a
conformal decision inside an RL loop. Our difference: CAP learns one risk level per instance, while the
worst-finding law gives a **per-finding** guarantee. The contribution is "per-finding bands with a
learned per-study operating point", not "a learned risk level".

**And it names the trap.** If the RL policy chooses its own α, the guarantee is conditional on that
choice. Policy-Calibrated Coverage is the fix; any adaptation must report it or the guarantee is void.

### 2.3 Training-free factuality for VLMs

**IntroConformal** [C7] derives conformity scores from the model itself — layer-wise semantic stability
and a verification probability — and applies CRC to response-level non-factual risk, with no external
verifier. `S_prob` discriminated factual from non-factual better than CLIP-based verification, giving
lower abstention at valid coverage.

**Use.** Free features for the alignment predictor, and a second, model-internal signal to compare
against report-text-vs-band conflict. It costs one extra forward pass, not a second model.

### 2.4 Graded and asymmetric risk

**SCoRE** [C6] handles a risk that is not boolean. That matters because "is this report acceptable?" is
graded: a missed pneumothorax, a wrong laterality and a clumsy sentence are not the same error. SCoRE is
the correct tool when the report gate must control a **weighted** error rather than a misclassification
rate, and it handles covariate shift with doubly robust calibration.

### 2.5 Cost-aware deferral

A Scientific Reports 2026 framework [C2] combines calibrated probabilities, split CP, a **Mondrian variant
for group-conditional coverage**, an **importance-weighted variant** for shift, and a **single deferral
threshold chosen to minimise expected clinical cost** on held-out calibration data. On early sepsis
prediction it reduced error on retained cases by **49.6%** in-distribution and **46.7%** out-of-distribution.

**Use.** This is the right way to set the escalation threshold. A flat α is a research convention; a cost
matrix (cost of a missed pneumothorax vs cost of an extra radiologist read) is what a hospital would use,
and it makes the operating point defensible.

### 2.6 The bridge to prescriptions

**ConfGuide** [C3] applies CRC to multi-label pathology prediction on **chest X-ray**, producing a
prediction set with a capped false-negative rate, then uses a VLM to generate arguments **for and
against** each decision, grounded in the risk-controlled set, and presents them to a physician.

**This is the cleanest available precedent for the prescription module.** The same conformal prediction
set that decides what the reporter may say can decide what the prescription agent may recommend, and the
"arguments for and against" is exactly the shape of a clinician-facing option list.

---

## 3. What carries over from `conformal-worst-class`, exactly

The repo's primitives are correct and reusable. The theory is what needs repair.

| Repo function | Multi-label use | Change |
|---|---|---|
| `conformal_quantile(cal_scores, alpha)` | Rule-out threshold from **positives**; rule-in from **negatives** (on `1 − p`) | none |
| `mondrian_quantiles` | Per-finding thresholds | condition on `Y_k = 1` and `Y_k = 0` separately |
| `pac_k`, `kth_quantile`, `mondrian_quantiles_pac` | PAC rule-out per finding | per-finding δ_k = δ/K (Bonferroni) |
| `group_quantiles`, `cluster_classes` | Rare-finding clusters | Bonferroni δ_g = δ/G, not Šidák; clusters on `D_design`; singletons for critical findings |
| `build_sets_grouped` | Becomes three-way bands | return rule-in / rule-out / defer, not a set |
| `worst_class_law` | Worst-**finding** guarantee | union bound by default; product form only with disjoint per-finding calibration sets |
| `n_per_class_needed` | Calibration budget | count positive **patients** per finding |
| `fit_temperature` | Per-finding temperature on `D_design` | matters for pooled scores (clusters, study score), not for a single finding's threshold |
| `aci` | Online threshold updates | study-level gate only, where sign-off feedback is dense |
| `weighted_thresholds`, `bbse_weights`, `label_shift_sets` | Second hospital, ICU vs outpatient | per-finding binary prevalences; SCoRE when co-occurrence shifts |
| `empty_rate_lower_bound` | no direct role | "No Finding" is valid, so empty ≠ abstain |

### 3.1 The two repairs that matter most

**Repair 1: the union bound, not the product.**

The exact worst-class law assumes per-class calibration sets are disjoint and independent, so
`P(min_c C_c ≥ t) = Π_c P(C_c ≥ t)`. In a 14-finding multi-label problem:

- one study is positive for several findings, so calibration sets overlap;
- scores are correlated (a large effusion and a large opacity co-occur);
- the 14 findings do not partition the label space.

So use `P(min_k C_k < t) ≤ Σ_k P(C_k < t)`. It is looser and it is valid under any dependence. Report
both the bound and the empirical worst finding; the gap is itself a result.

**Repair 2: Bonferroni, not Šidák.**

The repo's clustered level is `δ_g = 1 − (1 − δ)^(1/G)`, exact when group events are independent. In
multi-label they are not: co-occurring findings put the same study in several clusters. `δ_g = δ/G` is
valid regardless. At δ = 0.1, G = 5: 0.0200 vs 0.0209 — a 4% difference in the per-group budget, which
matters mainly because it is *correct*.

### 3.2 The critical finding rule

Pneumothorax, misplaced lines and rib fractures are the findings where a miss is catastrophic. For these:
**always a singleton threshold**, never a cluster, and if the positive count is below
`n_per_class_needed`, the band is **"always defer"**, which the draft states explicitly. A model that
says "I cannot exclude pneumothorax" is behaving correctly when it has nine calibration positives.

At α = 0.1, a finding with fewer than **9** positive calibration cases gets an infinite threshold — which
in a naive implementation *rules out everything*. The code guards this by returning "never rule out"
instead. This is a real bug class; the notes flagged it and the implementation fixes it.

---

## 4. Validity rule, and the one consequence round 1 missed

```
D_train   → SFT and RL
D_design  → every tuning decision: reward weights, temperatures, clusters,
            alignment predictor, band monitors, Interp-Q τ
D_cal     → thresholds ONLY, one study per patient
D_test    → opened once
```

**The consequence.** If the conformal bands are part of the RL reward, they influence the writer. If the
report gate is then calibrated on the same `D_cal`, the guarantee is void — the writer has seen the
thresholds. So:

1. bands used **in the reward** are fitted on `D_design`;
2. the writer is then frozen;
3. bands used **for certification and routing** are refitted on `D_cal`.

The code implements this as two separate fits, and the test suite asserts that the reward-time bands and
the certification-time bands are different objects.

---

## 5. Reported metrics

| Layer | Metrics |
|---|---|
| Per-finding bands | Sensitivity of the rule-out band on positives vs `1 − α_k`; specificity of the rule-in band on negatives vs `1 − β_k`; defer rate per finding |
| Worst-finding | Empirical worst-finding miss rate vs the union-bound prediction; `FracBelow50%`; `UnderCovGap`; failure rate over 100 patient-level calibration splits |
| Triage gate | `P(routed small | abnormal study)` vs `α_A`; share routed small; cost saved per 1,000 studies |
| Report gate | Realised FDR among certified drafts vs target; certification rate (power) |
| Deferral | Coverage **conditional on deferral** (StratCP's metric); escalation rate; time-to-final-report |
| Policy | Policy-Calibrated Coverage if any risk level is learned |

**And the honest caveat that must appear in the paper:** every guarantee is relative to the labels used,
and CheXbert agreement has **no positive association** with radiologist admissibility (ρ = −0.126) while
GREEN reaches ρ = 0.700. A guarantee about CheXbert labels is not a guarantee about clinical truth.
