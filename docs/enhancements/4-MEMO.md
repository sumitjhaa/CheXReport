# Memo: the third paper after this round

Short, so the next session does not re-read 48 papers. Facts are in `1-GAP-AUDIT.md` and
`2-RESEARCH-LOG.md`; this file is the decisions.

---

## 1. The thesis, in one sentence

**At equal data and equal free hardware, a report writer under 1B parameters trained with a 2026 reward
and a 2026 RL objective matches 2–8B published models on clinical metrics, and the gain can be shown to
come from seeing, not from wording.**

That sentence survives this round, but the gap is narrower than written here. **CORRECTION (round 9,
`8-ROUND-9.md`): a sub-1B RL report generator does exist.** CXRMate-RRG24 (0.2B, SCST with a RadGraph
reward) reports CheXbert-F1 59.18 and RadGraph-F1 29.46, and CXRMate-ED (0.2B, SCST) reports GREEN 0.327.
What is still untested is the **2025–26 group-RL family under 1B**: every GRPO-era system is 3B–7B. The
claim is therefore "the newer objectives and rewards have never been tried at 0.2–1B", not "no RL exists
below 1B". Table 1 must include the CXRMate rows.

## 2. What changed in this round

| # | Change | Because |
|---|---|---|
| 1 | The reward's main term becomes a **set distance**, not token/entity F1 | `SDR` 2606.00440: +6.80 BERTScore, +7.82 RadGraph, +4.45 CheXbert relative, and exact-match GRPO scored *below SFT* at 2B |
| 2 | The baseline is a **design choice**: add a shrinkage baseline | 2511.03710, 2511.23310. At 360M–1.7B, variance is the dominant error |
| 3 | **GDPO is not the end** of multi-reward aggregation | `DARA` 2610.00574, `SA-MRPO` 2608.16072, `RDPO` 2605.13641 |
| 4 | **Length becomes a reported covariate** with a dual-variable controller | `QGLAS`, `LACONIC`, `GR³`; length alone predicts hallucination risk |
| 5 | **DoRA** replaces plain LoRA as the default adapter | 2512.23165: DoRA beats LoRA under RLVR, and SVD-initialised LoRA collapses |
| 6 | A **retention audit** becomes mandatory, reported as worst-1 drop | 2607.12048 found report-generation forgetting up to 1.00 (total); means hide it |
| 7 | Conformal claims gain a **per-site audit** | 2608.18193: 7 of 12 organs exceed α after site transfer; 2606.20115: 40% of institutions violate pooled CRC |
| 8 | Any decision claim needs an **"appropriate next step" metric** | `DobicVLM` 2607.18988: referral quality fell under GRPO |

## 3. What the paper may claim, and what it may not

| May claim | May not claim |
|---|---|
| A controlled comparison of seven RL objectives at <1B with clinical rewards | "The first RL for report generation" — the line starts at SCST and RL-ACRGNet |
| A set-distance reward beats token F1 at this scale, measured | "A novel clinical reward" — `ESC-RL`, `SDR`, `DiTPO`, `RadHiera` all precede it |
| RL changes wording more than seeing, measured per cell | "RL improves perception" — the opposite is the published finding |
| Cost per GPU-hour on hardware anyone can get free | "Cheaper than a 7B" without stating the accuracy point it is compared at |
| Routed experts help **retention**, as an ablation | "MoE is better" — `EMGKT`'s gain is +1.4 GREEN, and the one MoE leaderboard entry is negative |

## 4. How the user's objective list maps onto this paper

| Objective | Where it lives now | Status |
|---|---|---|
| Smaller models | 360M / 600M / 1.7B decoder curve | designed, not run |
| Latest architecture | frozen RAD-DINO, projector, decoder + DoRA | designed; DoRA is new this round |
| Smaller + MoE + better + retention | routed LoRA experts, retention audit | MoE is an ablation; retention audit is new and mandatory |
| Small models for trivial tasks | view/quality/lines-tubes heads on cached tokens | designed only |
| Conformal worst-class | `docs/crrgn/code/conformal_decision.py` | code exists and is tested; not connected to the study; needs a per-site audit |
| Decision module / prescription | `docs/crrgn/prescription/RL-PRESCRIPTION.md` | design only; belongs to paper 2 |
| Report generator as a prescription tool | same | research-mode design only |
| Latest RL training techniques | 7 objectives + 6 repairs | 7 exist in code; the repairs do not |
| "Same patterns as sir" | frozen encoder, cached features, idea above the backbone | held: `smallrl` does exactly this |
| 30+ papers, memo | this folder | done: 48 logged |

## 5. What is still unproven, and the one experiment that settles it

**Unproven:** that RL beats SFT at under 1B on clinical metrics with a clinical reward.

There are two published signs that it may not:

- `S-GRPO` (2504.20834): full-token GRPO under LoRA **failed to beat the base model** at 1.5B.
- `Plasticity vs Rigidity` (2601.06677): a specialised Qwen3-0.6B **collapsed** under RL.

So the first run is not a formality. **One SFT run + one RL run on IU-Xray is the go/no-go.** If RL does
not beat SFT on a clinical metric there, switch the first contribution to the negative result plus the
cost curve, which is still publishable, or move to 1.7B before spending the remaining GPU-hours.

## 6. Venue

Unchanged from `PROGRESS.md`: IEEE Access or a MICCAI/MIDL workshop with IU-Xray alone; a top journal
needs MIMIC-CXR, which needs the PhysioNet access that is still unconfirmed.

## 6b. Round-7 addendum (2026-12-09)

The second sweep (`6-ROUND-7.md`) adds four changes and one warning.

| # | Change | Because |
|---|---|---|
| 9 | **Reward-hacking monitoring is mandatory**: training reward, held-out judge, length, entity count, per step | RadGraph-F1 alone drove length 207 → 93 and CheXbert 49.0 → 34.1 in a published run; CheXpert-F1 collapsed another; a rubric reward rose while the gold judge fell 3–22 points |
| 10 | **DPO and KTO become baseline rows** | KTO beat DPO 0.341 vs 0.285 in one study, DPO collapsed 0.390 vs 0.607 in another. Without these rows the claim is "RL is good", not "RL beats preference optimisation" |
| 11 | **CheXbert leaves the headline**; a QA-style metric takes its place | CheXbert is misaligned with expert error counts (RadEval); QAScore correlates 0.387 vs RadGraph 0.174 |
| 12 | **The T4 probe also tests NF4 weights and Liger/Unsloth flags** | QeRL fits 7B in 5.9 GB; Unsloth ran Qwen3-4B GRPO on a T4 at 13 GiB. This can add a 1.7B point to the size curve |

The warning: the "no RL under 1B" claim needs one caveat. **CPVB-RG** (2610.28289) reaches F1RadGraph
0.2847 with an **82M decoder**, beating MAIRA-2 7B — but it uses prior studies, which the IU-Xray R2Gen
split does not have. Quote it in the introduction and name the setting difference in the same sentence.

## 6c. Round-8 addendum (2026-12-09): the statistics question

The third sweep (`7-ROUND-8.md`) found one thing that outranks every technique in this memo.

**At 1.5B and under, the difference between RL objectives is smaller than seed noise.** A 30-run,
10-seed-per-method study found "run-to-run variation exceeded differences between method means", and a
single KL choice moved one seed by 30 points. A random reward gave +21.4 points in another study. Our
plan is 7 methods × 3 seeds.

| # | Change | Because |
|---|---|---|
| 13 | **Random-reward control becomes mandatory** | A random reward gave +21.4 points on MATH-500. Without this row, no gain is believable |
| 14 | **3 methods × 10 seeds for the ranking**, 7 methods × 1–3 seeds only for screening | 30-run study; 12 matched seeds were needed to show no effect in another |
| 15 | **RFT and one self-distillation baseline** | One pre-registered study gives RL +10.9 pp over a 27-run-tuned RFT; others give self-distillation at 1 GPU-hour vs 6–10. The reader will ask |
| 16 | **One inference arm**: plain vs contrastive decoding with section forcing | +17% RadGraph-F1 for CCD, +3.9 for CWCD, training-free. The last free points |
| 17 | **Adapter merge or checkpoint soup at the end** | RL-trained adapters lose 7.1% when merged against 19% for SFT; merging is cheaper than retraining |
| 18 | **RA-RRG as a baseline row** | SOTA CheXbert on IU-Xray with 18 GPU-hours of training. If we do not measure it, the "cheap" claim is untested |

The paper's honest headline becomes: *what moves a sub-1B report writer is the reward, the decoding and the
data, not which 2026 RL objective you pick.* That is a stronger contribution than a ranking that seed
noise can overturn, and it is the finding the newest literature already reports at 1.5B.

## 7. The three sentences to say to a supervisor

1. The gap is confirmed: nobody has run the 2025–26 RL family under 1B on chest X-ray reports.
2. The design now has a modern reward, a modern baseline, a modern adapter and a retention audit, all of
   which are cheap changes to code that already exists.
3. The blocker is one Kaggle probe run: precision on the T4 decides the whole budget.
