# Reproduction: what was run, what passed, what could not run

Two things are reproducible without the datasets, and both were run on 2026-12-08:

1. **The architecture of both predecessor papers** — parameter counts, tensor shapes, the six
   MultiFusionNet variants, the ELM closed form, the ICA search. [`../code/check_repro.py`](../code/check_repro.py).
2. **The conformal decision module** — every guarantee the paper claims, on synthetic data where the
   truth is known. [`../code/test_conformal_decision.py`](../code/test_conformal_decision.py).

The papers' *accuracies* are not reproduced here. They need Kaggle data and, for CRRGN, MIMIC-CXR
credentialing. That is the boundary of this document, and it is stated in every place a number appears.

---

## 1. Environment

| | |
|---|---|
| Python | 3.12.16 (conda env `chexrepro`) |
| torch | 2.15.0 |
| keras | 3.16.0, backend `torch` |
| pytest | 9.2.0 |
| scikit-learn | present (used only inside the checks) |
| `conformal-worst-class` | cloned to `/tmp/cwc/repo`, `CONFORMAL_REPO` points at it |

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate chexrepro
git clone --depth 1 https://github.com/sumitjhaa/conformal-worst-class /tmp/cwc/repo
export CONFORMAL_REPO=/tmp/cwc/repo

cd ~/Desktop/CheXReport
python -m pytest docs/crrgn/code/test_conformal_decision.py -q          # 17 passed
KERAS_BACKEND=torch SMOKE=1 python docs/crrgn/code/check_repro.py       # 29/29 checks passed
```

The repository's own suite also passes in this environment (11 tests, `reproduce/tests`), which is the
baseline the new checks sit beside.

---

## 2. MultiFusionNet: 15 checks, all pass

| Check | Result | Detail |
|---|---|---|
| Total parameters | **PASS** | 61,393,699 — matches the paper exactly |
| Trainable parameters | **PASS** | 16,011,011 — matches the paper exactly |
| FDSFM output shapes | **PASS** | `(7, 7, 3968)` and `(5, 5, 3584)` |
| ResNet depth-concat width | **PASS** | 128 + 256 + 512 + 1024 + 2048 = 3968 |
| Six variants build with two inputs | **PASS** | all six |
| M4 is the largest head | **PASS** | 16,026,115 vs M1 8,669,699, M2 7,881,731 |
| M3 differs from M4 | **PASS** | M3 uses final maps only (the paper does not detail it) |
| The three final-map variants share a head size | **PASS** | TL-R50V2 = TL-IncV3 = M3 = 525,315 |
| Fused and single-branch heads all differ | **PASS** | M1, M2, M4 distinct |
| Unknown variant raises | **PASS** | `ValueError` |

**What this establishes.** The re-implementation is the paper's architecture, not an approximation:
the two headline parameter counts are exact, which is only possible if the FDSFM concatenation, the
1×1 conv branches, and the head are all the right width. It also confirms two structural facts worth
putting in the third paper:

- **The three final-map variants have identical parameter counts** (525,315). TL-R50V2, TL-IncV3 and
  M3 differ only in *which* 2,048-channel map they pool, so the ablation isolates the encoder's features,
  not capacity. That is a clean comparison the paper does not make explicit.
- **M4's trainable head is larger than the whole frozen-backbone trainable count suggests.** M4 =
  16,026,115 trainable head parameters on top of a 61.4M frozen model, versus 8.67M for M1 — i.e. the
  fusion head is roughly 1.85× the single-branch head. That is the block CRRGN replaces with attention
  pooling over RAD-DINO depths (memo §2).

---

## 3. CNN-O-ELMNet: 14 checks, all pass

| Check | Result | Detail |
|---|---|---|
| ELM fits exactly when hidden units ≥ samples | **PASS** | MSE 1.86e-13 |
| ELM equals the minimum-norm least-squares solution | **PASS** | max abs difference 1.78e-05 |
| ELM underfits when samples exceed hidden units | **PASS** | MSE 0.211 |
| Ridge approaches ELM as λ shrinks | **PASS** | relative difference 0.0090 |
| Large λ shrinks the weights | **PASS** | ‖C‖ 1.159 → 0.059 |
| ICA best cost never increases | **PASS** | 0.8500 → 0.8262 over 8 iterations |
| ICA beats its best random start | **PASS** | 2.8% lower training MSE |
| ICA returns a finite weight vector | **PASS** | 104 dimensions |
| ICA rejects imperialists ≥ countries | **PASS** | `ValueError` |
| Metrics: sensitivity / precision / accuracy | **PASS** | 0.667 / 0.667 / 0.750 |
| Metrics: MCC matches sklearn | **PASS** | 0.4667 |
| The paper's TB ICA budget is stated, not run | **PASS** | 11,750 ELM fits per seed |

**Two findings that matter for the third paper.**

1. **The exact-fit regime is the paper's own trap, and the check demonstrates it.** With hidden units ≥
   training samples the ELM interpolates (MSE 1.9e-13), the training error stops depending on the random
   weights, and the ICA's objective becomes flat. CNN-O-ELMNet's own numbers put it here: 1,200 hidden
   units against ~980 balanced training images. The reproduction in `reproduce/` documents this and turns
   balancing off for that reason. The check now asserts both regimes, so the trap is visible in code.
2. **ICA does optimise, but modestly.** 2.8% lower training MSE on a 104-dimensional weight vector in 8
   iterations. The paper's headline "O-ELM beats S-ELM" therefore rests on a small training-objective
   improvement producing a larger held-out gap — plausible with 50 iterations and 250 countries, but it
   means the *mechanism* is a weak optimiser on a degenerate objective, not a strong one. That is worth
   one honest sentence in the third paper when we compare against it.

**Why ridge is checked in the over-determined regime.** At 6 samples and 12 hidden units the system is
rank deficient, and λ = 1e-8 there amplifies float32 error by 10⁸ — the first version of this check
returned a difference of 40.8 and taught nothing. Ridge is now checked where the system is well
conditioned (80 × 8), with a monotone-shrinkage check as the second property.

---

## 4. The conformal decision module: 17 tests, all pass

| Test | Property asserted |
|---|---|
| `test_rule_out_bound_holds_per_finding` | P(rule-out \| finding present) ≤ α + 0.03 for every finding with enough positives |
| `test_rule_in_bound_holds_per_finding` | P(rule-in \| finding absent) ≤ β + 0.03 |
| `test_three_way_decisions_are_all_used` | all of −1 / 0 / +1 occur, defer rate strictly inside (0, 1) |
| `test_rare_finding_never_rules_out` | a finding with 4 positives is marked always-defer and is never ruled out |
| `test_pac_is_stricter_than_plain` | the Bonferroni variant rules out and rules in *fewer* findings |
| `test_clustered_findings_share_a_threshold` | clustered findings share one threshold; at least 2 clusters form |
| `test_union_bound_covers_the_empirical_worst_finding` | empirical worst finding ≤ Σ α_k |
| `test_study_gate_bounds_missed_abnormals` | P(routed small \| abnormal) ≤ α_A + 0.03, and the gate saves something |
| `test_study_gate_refuses_with_too_few_abnormals` | with 3 abnormal studies, τ = −∞ and nothing is routed small |
| `test_study_gate_rejects_a_clean_calibration_set` | raises rather than fitting a gate with no abnormal study |
| `test_report_gate_controls_fdr` | realised FDR among certified drafts ≤ α + 0.05, and power > 0 |
| `test_report_gate_refuses_uninformative_scores` | with noise as the alignment score, λ = ∞ and nothing is certified |
| `test_reward_bands_must_not_be_the_certification_bands` | the validity rule is enforced, same object rejected |
| `test_identical_thresholds_are_rejected` | refitting on the same data is caught |
| `test_splits_must_be_disjoint` | overlapping patient splits raise |
| `test_calibration_plan_flags_the_rare_finding` | the size rule puts a 4-positive finding in cluster / always-defer |
| `test_audit_reports_every_field` | every reported metric is present and in range |

**Two bugs the tests found, both real and both in the module, not the tests.**

1. **The conformal quantile was used in the wrong direction.** `conformal_quantile(scores, α)` returns the
   **(1−α)** quantile, because a conformity score is small when it conforms. The first version passed the
   raw probability of positives and got a *missed-abnormal rate of 0.900 against a 0.10 budget* — off by
   a factor of nine in the wrong direction. The fix is the standard nonconformity mapping, now documented
   in `_q`: rule-out uses `1 − p` on positives, rule-in uses `p` on negatives, the study gate uses
   `1 − max(p)` on abnormal studies. **This is the single most likely bug in any hand-rolled conformal
   layer, and it fails silently in the safe-looking direction only by accident.**
2. **PAC direction.** With the correct mapping, a simultaneous guarantee produces a *smaller* rule-out
   threshold, not a larger one. The test asserted the opposite and was corrected alongside the module —
   then extended to check both bands, since a stricter rule-out alone would have hidden a lax rule-in.

**One behaviour worth knowing.** On well-separated synthetic data the two thresholds cross
(rule-out above rule-in) and the defer band is empty. That is not a bug: it means the classifier is good
enough at α = β = 0.05 that no study needs the middle answer. Rule-out is checked first, so both bounds
still hold — the docstring claims this and the crossing case is the reason it is written that way. The
practical consequence for CRRGN is that a *useful* defer rate on real data is itself a measurement of
how hard the task is, and it should be reported per finding rather than as one number.

---

## 5. What was not run, and what would be needed

| Not run | Why | What it needs |
|---|---|---|
| MultiFusionNet Table 3 accuracies | the merged Cov-Pneum set was never published; the rebuild needs two Kaggle downloads | Kaggle account, GPU, 1–2 h per seed |
| MultiFusionNet external DarkCovid-Net test | third-party GitHub download | internet in the notebook |
| CNN-O-ELMNet Tables II–III | TB data (NIAID agreement for the full 3,500) and SIIM-ACR pneumothorax | Kaggle + competition rules acceptance |
| CNN-O-ELMNet LIDC-IDRI (CT) and BrixIA | separate access agreements | TCIA, BrixIA research agreement |
| CRRGN R0 (RL-ACRGNet re-implemented) | MIMIC-CXR is credentialed | PhysioNet credentialing + CITI training + DUA |
| Any CRRGN training | no data, no GPUs measured yet | M0–M2 in the memo |

The notebooks in `reproduce/` carry a `SMOKE=1` mode for exactly this: a CPU run on synthetic data that
exercises every code path. **Smoke tests check code paths, not accuracies** — that distinction is the
honest summary of this document.

---

## 6. Why this belongs in the third paper

The CRRGN ablation ladder starts at **R0 = RL-ACRGNet re-implemented**, and R1 replaces the two
predecessors' encoder and head blocks. A paper that claims to beat the group's own previous work has to
show it can rebuild that work. What is verifiable without data is:

- the architecture (parameter counts, shapes, variant structure) — **verified here, exactly**;
- the numerical machinery (ELM closed form, ICA search, metrics) — **verified here, including the regime
  where the paper's own method degenerates**;
- the new paper's guarantees (coverage, selection, deferral) — **verified here on synthetic data**.

What is not verifiable without data is every accuracy. The paper must say so, and Table 1 of the
reproduction should be labelled "structural verification, not replication".
