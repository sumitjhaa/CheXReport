# Technique matrix: what lands where, and the test that proves it

Every row answers four questions: where the technique comes from, where it lands in our code, whether we
take it, and **how we know it worked**. A technique with no test is a citation, not a contribution.

Files named are real paths in this repo. Function names in `research/smallrl/smallrl.py` are real:
`group_advantages`, `loss_denominator`, `policy_loss`, `combine_rewards`, `train_rl`, `seeing_checks`,
`evaluate`, `floor_reports`.
The conformal module is `docs/crrgn/code/conformal_decision.py`; its tests are
`docs/crrgn/code/test_conformal_decision.py`.

---

## 1. The core RL loop: seven objectives, six 2026 repairs

The seven objectives already in `ALGOS` are `scst, rloo, grpo, drgrpo, dapo, gspo, cispo`. That is the
main comparison, and it is the paper's first contribution. Do not add more algorithms to that table; add
the repairs as **flags over the best objective**, so the table stays readable.

| # | Technique | Source | Where it lands | Verdict | Test |
|---|---|---|---|---|---|
| R1 | Shrinkage baseline for the group mean | 2511.03710 | `group_advantages`, new `base="shrink"` | **adopt** | On one seed, the advantage variance must fall and the median absolute advantage must not collapse; report both. |
| R2 | Density-aware multi-reward aggregation | 2610.00574 | `combine_rewards`, after the GDPO step | **adopt** | Feed three synthetic rewards with a 10:1 activity imbalance; GDPO must give the rare term ~0 gradient and DARA must not. That is a unit test, not a training run. |
| R3 | Length as a controlled variable, not a penalty | 2609.34718, 2602.14468 | new `length_control` block in `train_rl` | **adopt one, cite both** | Every headline metric reported at matched mean length, plus the length trajectory per method. If matched-length scores equal raw scores, the length term is inert and must be removed. |
| R4 | DoRA / AdaLoRA instead of LoRA | 2512.23165 | `build_writer` adapter config | **adopt** | One cell: LoRA vs DoRA at r=16, same budget. Report both; DoRA is allowed to win. |
| R5 | Replay buffer for rollouts | 2604.08706 | `kaggle_job.py` RL stage | **test** | Report GPU-hours to the same reward for with/without replay. Adopt only if the saving is >20% and the reward curve does not wobble. |
| R6 | Adaptive rollout reallocation | 2602.14338 | `keep_informative` caller | **test** | Count dropped zero-variance groups per epoch. It is currently "drop"; AERO is "refill". |
| R7 | Risk-seeking advantage early | already in the draft (`rsgrpo2026`) | `group_advantages` | **test** | The normal-collapse control: the share of "no acute cardiopulmonary process" outputs over training. |
| R8 | Factorised / token-weighted credit | 2601.03321, 2603.04022 | `policy_loss` mask weights | **test** | Weight tokens by whether they carry a finding label. Report per-token gradient share before/after. |
| R9 | Partial-token optimisation under LoRA | 2504.20834 | `loss_denominator` | **defer** | Only if R4 and the SFT warm start both fail to move the reward. |

**Why R2 and R3 come first.** They are unit-testable without a GPU run, and they fix two known defects in
the current code: `combine_rewards` normalises with GDPO and stops there, and the length term is a fixed
penalty.

---

## 2. The reward: from token F1 to a set-distance composite

| # | Term | Source | Verdict | Test |
|---|---|---|---|---|
| W1 | **Set distance** (Chamfer/Hausdorff over frozen sentence embeddings) | 2606.00440 | **replace** the token-F1 term | On 20 hand-written pairs, a paraphrase with the same findings must score ≥ the current RadGraph term, and a flipped finding must score lower. `SDR` reports exact-match GRPO can fall below SFT at 2B; this test is how we avoid that. |
| W2 | Three-way evidence reward (TP grounding, FN recovery, FP suppression) | 2604.13598 | **adapt** the single asymmetric term | Flip one finding in 100 references and confirm the FN term moves more than the FP term. |
| W3 | Severity weight per finding | 2511.10065 (RadHiera) | **adopt** | The critical-finding subset must move more than the incidental subset. |
| W4 | Precision/recall λ at inference | 2606.21447 | **adopt** | One λ sweep, no retraining. Plot clinical F1 against λ. |
| W5 | Diagnostic-diversity sampling | 2603.04022 | **adopt** | Report label coverage per epoch: distinct 14-label vectors seen. |
| W6 | Sample screening for label noise | `TOOL-CURE` (in `freebuff` log) | **adopt** | Drop studies where the report and the CheXbert label disagree on ≥1 critical finding; report the dropped count. |

**The firewall is unchanged.** CheXbert and RadGraph stay in the reward, so they are secondary rows only.
Headline metrics: GREEN, RaTEScore, CRIMSON. That ordering must be stated in the table caption.

---

## 3. Small models, MoE and retention

| # | Technique | Source | Verdict | Test |
|---|---|---|---|---|
| S1 | Size curve 0.36B / 0.6B / 1.7B | design | **adopt** | Accuracy against GPU-hours, not accuracy alone. This is the paper's cost claim. |
| S2 | Routed LoRA experts | 2604.01310, 2610.11303 | **ablation, with a negative result allowed** | Retention table: forgetting with and without routed experts. `EMGKT` shows a small gain even when it works, so it cannot be a headline. |
| S3 | Retention audit (worst-1 / worst-3 drop) | 2607.12048, 2601.06677 | **mandatory** | A held-out general-text NLL plus a fixed instruction set, measured after SFT and after RL. The mean hides the collapse; report the worst. |
| S4 | Adapter-scale sweep at the end | `docs/crrgn/MEMO.md` §8 | **adopt** | One λ sweep 0.5–1.0, evaluation only. Cheapest retention fix. |
| S5 | Fisher-consolidated LoRA (CADRE) | 2606.23487 | **defer** | Only if S3 shows >10% worst drop. |
| S6 | Higher adapter rank for specialists | 2601.06677 | **test** | The same 0.6B model at r=16 and r=256. The paper's claim is that specialised small models collapse; if ours does too, that is a result. |
| S7 | Lesion-aware visual token selection | 2607.06909 | **defer** | Only if the encoder is shown to be the bottleneck (visual-benefit check). |

**"Use smaller things for trivial tasks."** The cheap, defensible version is a **view/quality/lines-tubes
head** on the cached tokens, not a second model: three small classifiers that cost seconds. A second
*generative* model for normal studies is the `freebuff` router, and it needs the conformal gate to be safe.
Put the heads in paper 3; put the router in the paper that owns the conformal guarantee.

---

## 4. Conformal and decision support

| # | Technique | Source | Verdict | Test |
|---|---|---|---|---|
| C1 | Per-class miss control on cached scores | `conformal_decision.py` (`FindingBands`) | **port** | The module's own tests must pass on real scores, not synthetic ones. |
| C2 | Per-site audit of the guarantee | 2608.18193, 2606.20115 | **mandatory** | Split the test set by acquisition or period and report the worst-class miss rate per site. The two papers show the pooled number hides a violation; our paper must not repeat that mistake. |
| C3 | Graded risk with e-values | 2603.24704 | **adopt** | Calibrate on 100 reports and check the realised risk stays under target. |
| C4 | Report the rejection/deferral share, not only validity | 2603.00924 | **mandatory** | Validity plus the share of studies the gate refuses. A gate that rejects everything is valid and useless. |
| C5 | Learned abstention | `CAP` (in `freebuff` log) | **defer** | Static bands first. |
| C6 | Next-step module with rule-checkable rewards | `docs/crrgn/prescription/RL-PRESCRIPTION.md` | **paper 2, not paper 3** | Needs an annotated set. Do not put it in the study paper. |
| C7 | Explicit "appropriate next step" metric | 2607.18988 | **required if any decision claim is made** | `DobicVLM`'s referral quality fell under GRPO. Without this metric the decision claim is unsupported. |

---

## 5. Evaluation: the three 2026 controls that are not optional

These are cheap and they answer the strongest objections.

| # | Control | Source | What it proves |
|---|---|---|---|
| V1 | **Representation control**: region-level abnormality recognition before and after RL | 2611.29783 | Whether the gain is seeing or wording. Already partly in `seeing_checks` (visual benefit, label flip, blank image). |
| V2 | **Generation-path assert**: score the token ids the model actually produced | 2609.31450 | Removes a whole class of silent bugs, and it is what the audit found wrong in prior work. |
| V3 | **Matched-length reporting** | 2609.31450, hallucination benchmark | Stops a length gain from looking like a quality gain. |

---

## 6. What is rejected, and why

| Technique | Source | Why rejected |
|---|---|---|
| Self-generated preference data in the reward | 2604.13598, `SPL` | An unaudited learned/self-made reward is the known hacking vector. DeepSeek-R1 reports reward rising while the real score fell. |
| Region-agent decomposition | 2603.16876 | 500+ lines and a second training regime for a citation. Take the laterality metric, not the architecture. |
| Multi-teacher distillation as a headline | DeepSeek-V4 | Strong, but it needs teachers we do not have at this budget. Keep as the 0.8B writer's method, not a claim. |
| Sequence-level ratios (GSPO) as the default | 2601.06677 vs ScaleRL | Evidence is mixed and ScaleRL saw it diverge. Keep it as one row of the seven. |
| A new backbone MoE | `docs/crrgn/techniques/SMALL-MOE-2026.md` | Cannot be trained on a T4. Routed adapters only. |

---

## 7. Round 7 additions: guards, baselines and cheap memory

Detail and sources: [`6-ROUND-7.md`](6-ROUND-7.md).

| # | Technique | Source | Where it lands | Verdict | Test |
|---|---|---|---|---|---|
| G1 | **Entity-stuffing guard** for the RadGraph term | 2607.10147 | `reward_components` | **adopt** | A report with repeated entities and incoherent text must score *lower* than a correct short report. This is a unit test. |
| G2 | **Three-curve hacking monitor**: training reward, held-out judge, length, entity count | 2605.12474, 2608.11669, 2512.10691 | `train_rl` logging | **mandatory** | Reward up with the judge flat is a hack, and the log must show it. Recycled reward without a body. Also reported per run. |
| G3 | **DPO and KTO baseline rows** on AI-feedback pairs | 2410.07025, 2601.03321 | new `STAGE=dpo` in `kaggle_job.py` | **adopt** | Two runs. If group RL does not beat them, the paper's claim changes. |
| G4 | **Omission-aware labels**: an omitted critical finding is *unlabelled*, not 0 | 2608.05341 | label loader | **adopt** | Count relabelled studies (paper reports 11.3–43.8% omission). |
| G5 | **BoN with two selectors**, N=4/8/16 | 2605.30131, 2606.00440 | evaluation only | **adopt** | Perplexity BoN must be shown *below* plain sampling, as the 2026 papers report. |
| G6 | **QA-style primary metric**, CheXbert demoted | 2606.15037, 2509.18030 | `evaluate` | **adopt** | Report CheXbert only as a secondary row, with the reason in the caption. |
| G7 | NF4/quantised weights + Liger/Unsloth memory flags | 2510.11696, 2601.10079 | `fp16_probe.py` | **test** | One probe run: which precision and which decoder fit. It may add a 1.7B point to the size curve. |
| G8 | Per-subgroup and unique-report reporting | 2603.00777, 2603.01625 | evaluation | **adopt** | One table row: CheXbert and length by recorded sex and age band, plus the unique-report share. |
| G9 | Prior-study branch | 2610.28289, 2602.02963 | not in this paper | **reject for paper 3** | IU-Xray has no priors. Cite CPVB-RG (82M) in the introduction and name the setting difference. |

## 8. Round 8 additions: statistics, simple baselines, inference, merging

Detail and sources: [`7-ROUND-8.md`](7-ROUND-8.md).

| # | Technique | Source | Where it lands | Verdict | Test |
|---|---|---|---|---|---|
| X1 | **Random-reward control** | 2506.10947 | `smallrl.py` `REWARD` loader, new `random` component | **mandatory** | A random reward must produce a near-zero gain on the clinical metric, or the metric is measuring nothing. This is the single cheapest credibility check. |
| X2 | **Seed budget rebalanced**: 3 methods × 10 seeds for the ranking, 7 × 1–3 for screening | 2612.04560, 2609.06107 | `kaggle_job.py` job list | **adopt** | Report the seed s.d. next to every mean, and a minimum detectable effect. A difference below it is not claimed. |
| X3 | **RFT and one self-distillation baseline** | 2610.25812, 2607.13643, 2601.18734 | new `STAGE=rft` | **adopt** | Two rows. If RFT matches RL on the clinical metric, say so: the 30-run study predicts exactly this at small scale. |
| X4 | **Contrastive decoding + section forcing** as one inference arm | 2509.23379, 2604.10410, 2507.17234 | `write_reports`, evaluation | **adopt** | Same checkpoint, two decoding settings. It separates a model gain from a decoding gain. |
| X5 | **Adapter merge / checkpoint soup** (simple average or TIES) | 2607.22039, 2511.21437 | `save_writer` caller | **adopt** | Retention table row. Use averaging or TIES; DARE hurt in the medical comparison. |
| X6 | **RA-RRG retrieval baseline** | 2504.07415 | Table 1 | **adopt** | Its 18-GPU-hour training cost makes it the honest cheap competitor. |
| X7 | One diverging-divergence objective (GPPO KL-atomic) | 2610.13015, 2610.13020 | `policy_loss` | **test one, cite the family** | One run against DAPO. Do not expand the seven. |
| X8 | Diffusion / non-autoregressive decoder | 2608.24105, 2604.09450 | new decoder | **defer** | CheXbert-F1 0.549 with a smaller decoder is tempting, but RL on a diffusion decoder is unexplored; leave for a later paper. |

## The counting rule

Paper 3's contribution list must be exactly what the ablation ladder can prove:

1. the seven-objective comparison at fixed data, model and budget (R1–R9 excluded);
2. the set-distance composite reward against token F1 (W1–W6);
3. the seeing-vs-wording controls on every cell (V1–V3);
4. the cost curve per GPU-hour (S1);
5. a retention audit with a worst-case number (S3, S4).

Anything else is a related-work sentence.
