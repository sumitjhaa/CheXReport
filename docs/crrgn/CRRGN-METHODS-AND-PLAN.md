# CRRGN — every paper, method, code path and the build plan

**What this file is.** One document that replaces the four separate technique notes for reading purposes.
It has four parts:

| Part | What it answers | Sections |
|---|---|---|
| **I. The plan** | How to actually build the RL-based Chest Radiology Report Generation Network, stage by stage, with gates | §1–§4 |
| **II. The papers** | All 149 logged papers plus the three predecessors, each with intuition, the method and architecture as the paper states it, the numbers, the code, how it is used in this research, and its caveat | §7 (7.0–7.16), §16–§18 |
| **III. Code, ablations, evaluation** | Copy-pasteable reward / SFT / RL / conformal code, the ablation ladder R0–R9 plus R1b–R6b, metrics, threats, a twelve-week schedule | §8–§12 |
| **IV. The folder and the PDFs** | What was downloaded, what was not and why, which file is authoritative, and the five decisions | §13–§15 |
| **V. Round 5** | The ten direct competitors, the ten classical baselines, the five base-algorithm sources, the **technique integration matrix**, the table plan, the code lift/write/skip comparison, and twenty small judgements | §16–§22 |

**Sources this file consolidates.** `MEMO.md` (the design), `papers/PAPER-LOG.md` (the 149 entries),
`techniques/*.md` (SFT, RL, small/MoE, conformal), `prescription/RL-PRESCRIPTION.md`,
`reproduce/REPRODUCE.md`, `code/conformal_decision.py`. Where they disagree, the newer text wins and the
disagreement is named.

**The PDFs.** `papers/pdf/` holds the 70 papers of the 100 in `papers.bib` that could be fetched without a paywall, plus `papers/pdf/MANIFEST.md` listing every file, its source, and every miss with the identifier that was tried. `papers/fetch_pdfs.py` re-runs the fetch. Nothing here is a substitute for reading the paper it cites: numbers below are copied from tables, and a number quoted with the wrong protocol is worse than no number.

**Two rules, binding through every section.**

1. **`D_design` tunes, `D_cal` sets thresholds, `D_test` is opened once.** This is the validity rule of
   `conformal-worst-class` and it binds the reward weights, not only the thresholds.
2. **A number is quoted with its source and its protocol.** BLEU-4 from a paper's own split is not
   comparable with BLEU-4 from ReXrank. Every table below says which it is.

---

# Part I — the plan

## 1. What is being built, in one screen

CRRGN is the supervisors' recipe from **RL-ACRGNet** with every block rebuilt from 2026 components, plus
the two modules their paper does not have: one that decides what the model may **not** say, and one that
turns a signed report into **next-step options**.

```
image ─► frozen RAD-DINO ─► cached tokens ─► attention pooling ─► 14 finding heads
                                                              │
                              ┌───────────────────────────────┴─────────────┐
                              ▼                                             ▼
                   conformal bands (per finding)              visual tokens (32)
                              │                                             │
                 ┌────────────┴────────────┐                                │
                 ▼                         ▼                                ▼
        all ruled out            abnormal / defer             0.8B writer  |  2B/4B writer
                 └──────────┬─────────────┘                    (distilled) |  (LoRA + RL)
                            ▼                                             │
                    draft report ◄──────────────────────────────────────────┘
                            │
                            ▼
              conformal selection gate (FDR ≤ α) ──uncertified──► escalate / radiologist
                            │ certified
                            ▼
                  radiologist edits and signs
                            ▼
        prescription agent (signed TEXT only, tool calling, rule-checked reward)
                            ▼
        options: imaging / tests / referrals + guideline id + version, or abstain
```

**Four claims, in the order they must be defended.**

- **C1 — a small writer with a stated error budget beats a larger one without one.** Encoder frozen,
  2–4B decoder, LoRA, group RL; the error budget is the conformal module.
- **C2 — the budget is provable.** Per-finding rule-out/rule-in bounds, a study-level bound on missed
  abnormals, an FDR-controlled report gate — each with a named split discipline.
- **C3 — routing is measurable.** Most studies are normal, and normal is the easy *and* the highest-risk
  stratum; a conformal gate can send the easy ones to a 0.8B writer without stealing a safety margin.
- **C4 — advice can be RL-trained without expert traces.** Detect → retrieve → decide, with a reward that
  is a rule checker rather than a judge.

**What is deliberately not claimed:** patient outcomes, non-device status for the pipeline, medication
advice, and any improvement over RL-ACRGNet that a word-overlap metric is asked to demonstrate
(RL-ACRGNet's MIMIC BLEU-2, 0.258, already equals the 2026 leaders at 0.259–0.271).

## 2. The build plan — stages, code, gates

Eleven stages. Each names what it produces, the files it touches, the code that does the work, and a gate
that can fail. Do not start a stage whose gate depends on a stage that has not passed: the whole point of
the ladder is that a negative result is publishable and an unmeasured claim is not.

### Stage S0 — data, splits, harness (M0)

| | |
|---|---|
| **Produces** | Four disjoint patient splits, a metric harness, R0 running end to end |
| **Data** | MIMIC-CXR-JPG (credentialed), CheXpert Plus as extra/external, IU-Xray, ReXGradient-160K's 140k training studies |
| **Why four splits** | `D_train` (SFT/RL), `D_design` (all tuning), `D_cal` (thresholds only), `D_test` (once) |
| **Code** | `make_splits.py` asserting disjointness by `subject_id`, not by study; RadEval for every metric |
| **Gate** | R0 (RL-ACRGNet re-implemented) trains and evaluates; every gap to its published numbers is written down |

```python
# splits.py — the one assert that must never be removed
import pandas as pd
SPLITS = ("train", "design", "cal", "test")
df = pd.read_csv("mimic_cxr_split.csv")          # subject_id, study_id, split
seen = {}
for s in SPLITS:
    seen[s] = set(df.loc[df.split == s, "subject_id"])
for i, a in enumerate(SPLITS):
    for b in SPLITS[i + 1:]:
        overlap = seen[a] & seen[b]
        assert not overlap, f"{a}/{b} share {len(overlap)} patients"
# and: every study of a patient is in that patient's split
assert df.groupby("subject_id").split.nunique().max() == 1
```

The harness is `RadEval` (N2) plus CRIMSON and LC-GREEN, so every table regenerates from a script. Write
`results/numbers.tex` from those scripts from day one; a number typed into LaTeX by hand is a number
nobody can defend at review time.

### Stage S1 — encoder, cache, heads (M1)

| | |
|---|---|
| **Produces** | Frozen RAD-DINO tokens for every study, 14 finding heads, view/quality/device heads |
| **Why** | Frozen RAD-DINO macro-AUROC 92.26 beats a fully fine-tuned ImageNet DenseNet-121 (88.35) [V1]; pooling to one vector destroys small findings — nodule AUC 0.836 from CLS vs 0.964 from lesion patches [V2] |
| **Code** | `encode_cache.py` (one pass, fp16, 46×768 per view), `pool_heads.py` (14 finding queries + 32 visual queries, frontal attends to lateral) |
| **Gate** | Pooled heads beat GAP-DenseNet heads on `D_design` macro-AUROC; per-finding, not only mean |

```python
import torch, torch.nn as nn
from transformers import AutoModel

class DepthPool(nn.Module):
    """Attention-pool four depths of a frozen ViT into finding queries + visual tokens."""
    def __init__(self, d=768, depths=(3, 6, 9, 12), n_find=14, n_vis=32):
        super().__init__()
        self.depths = depths
        self.q_find = nn.Parameter(torch.randn(n_find, d) * 0.02)
        self.q_vis = nn.Parameter(torch.randn(n_vis, d) * 0.02)
        self.kv = nn.ModuleList([nn.Linear(d, d) for _ in depths])
        self.scale = d ** -0.5

    def forward(self, hs):                     # hs: list of (B, N, d) at the four depths
        pooled = []
        for q in (self.q_find, self.q_vis):
            acc = 0
            for lin, h in zip(self.kv, hs):
                w = torch.softmax(q @ lin(h).transpose(-1, -2) * self.scale, dim=-1)
                acc = acc + w @ h
            pooled.append(acc / len(hs))
        return pooled[0], pooled[1]           # (B,14,d) finding tokens, (B,32,d) visual tokens

# one encoder pass per study, both views through the same weights
vit = AutoModel.from_pretrained("microsoft/rad-dino").eval()
for p in vit.parameters():
    p.requires_grad_(False)
```

**Cache two or three augmented views**, not one: cached features cannot be augmented after the fact, and
this is the only augmentation the frozen encoder allows.

### Stage S2 — the conformal decision module on cached scores (M6)

This is the one stage that runs entirely on CPU and is already implemented and tested.

| | |
|---|---|
| **Produces** | Per-finding three-way bands, a study gate, a report gate, an audit table |
| **Code** | `docs/crrgn/code/conformal_decision.py`; 17 tests in `test_conformal_decision.py` |
| **Gate** | Every bound holds on `D_design` simulations across 100 random calibration splits, **before** `D_test` exists |

```python
from conformal_decision import FindingBands, StudyGate, ReportGate, audit, cluster_findings
from conformal_decision import assert_reward_and_certification_split, assert_splits_disjoint

assert_splits_disjoint(train_ids, design_ids, cal_ids, test_ids)

# layer 1 — three-way bands, fitted on D_design (reward-time object)
clusters = cluster_findings(design_scores, design_labels, n_clusters=4)
bands_design = FindingBands.fit(design_scores, design_labels, alpha=0.05, beta=0.05,
                                clusters=clusters, pac_delta=0.1)   # Bonferroni over 14 findings
dec = bands_design.classify(design_scores)      # -1 rule-out, 0 defer, +1 rule-in
print(audit(bands_design, design_scores, design_labels))

# layer 2 — study gate: P(small writer | abnormal study) <= alpha_A
gate = StudyGate.fit(design_scores.max(1), design_labels.any(1), alpha=0.05, pac_delta=0.1)
small = gate.route_small(design_scores.max(1))

# layer 3 — report gate, cal only, writer frozen
# bands for CERTIFICATION are a different object from bands for the REWARD:
bands_cal = FindingBands.fit(cal_scores, cal_labels, alpha=0.05, beta=0.05, clusters=clusters)
assert_reward_and_certification_split(bands_design, bands_cal)
report_gate = ReportGate.fit(cal_align, cal_aligned, alpha=0.1)
certified = report_gate.certify(test_align)
```

Three failure modes this module was written to avoid, each now a test: the conformal quantile used in
the wrong direction (`1 − p` on positives for rule-out), a rare finding with too few positives silently
ruling *everything* out, and the reward-time bands being reused as certification-time bands.

**Rare-finding rule.** A finding below `n_per_class_needed` gets **always-defer**, never a threshold.
At α = 0.1 that is fewer than 9 positive calibration patients. Pneumothorax, lines/tubes and rib
fractures are **always singletons**, never clustered.

### Stage S3 — SFT of the writer (M2, M4)

| | |
|---|---|
| **Produces** | 0.8B, 2B and 4B writers, aligned projector + LoRA, measured step time and VRAM |
| **Decision rule** | Align with NLL → measure mean token probability p̄ of 500 held-out reports → p̄ > 0.7 ASFT, 0.4–0.7 ASFT-LoRA, < 0.3 NLL |
| **Why** | DFT lifts maths 18.01→31.58 but falls below the untuned model on medical QA (25.97 vs 31.38); ASFT (DFT + KL anchor) gives 42.03 vs SFT 33.44 and the lead survives DAPO (44.10 vs 40.24) [S2, S5, S8] |
| **Code** | `sft.py` below; no TRL flag exists for ASFT or EAFT — each is a 10–20 line `compute_loss` |
| **Gate** | 4B fits 24 GB in LoRA bf16, or the plan switches to 2B and says so |

### Stage S4 — the reward, unit-tested before any RL

| | |
|---|---|
| **Produces** | A 7-term composite reward with a firewall, plus its tests |
| **Gate** | The flipped-finding report scores **lower** than a correct rephrasing — the exact case where RL-ACRGNet's `r₂` scores the wrong report higher (0.865 vs 0.810 in its own worked example) |

Reward terms, weights and the held-out list are in §8.2. Two properties matter more than the weights: no
learned judge inside the reward, and length as a penalised, reported covariate.

### Stage S5 — group RL (M3)

| | |
|---|---|
| **Produces** | R2–R3: group RL instead of actor–critic, firewalled composite instead of r₁+r₂ |
| **Code** | TRL `GRPOConfig` (below) plus three additions: G²RPO granule bonus, SC-GRPO weight, EditGRPO mixed groups |
| **Gate** | Held-out CRIMSON and GREEN improve over SFT **and** over SCST at matched length; a random-reward control run is reported |

```python
from trl import GRPOConfig, GRPOTrainer
cfg = GRPOConfig(
    loss_type="dr_grpo",                 # mean-only baseline; or "dapo" + epsilon_high=0.28
    beta=0.0,                            # no reference model in memory
    num_generations=8,                   # G; add images before adding samples per image
    multi_objective_aggregation="normalize_then_sum",   # GDPO: per-term normalisation
    scale_rewards="batch",
    epsilon_high=0.28,
    mask_truncated_completions=True,     # keeps the length guard honest
    max_completion_length=256,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
)
trainer = GRPOTrainer(model=writer, reward_funcs=[composite_reward], args=cfg,
                      train_dataset=train_ds, peft_config=lora_r32)
trainer.train()
```

**Zero-variance filtering** is mandatory here: a group whose 8 rollouts all score identically contributes
no gradient and costs the most expensive part of the loop. On a corpus that is 60–70% normal, most groups
start that way — which is why EditGRPO's mixed groups are in from the first run, not added later.

### Stage S6 — the 2026 RL additions (M4)

| Addition | Where | Cost |
|---|---|---|
| **G²RPO granule bonus** — `c / (count of the mode this report belongs to)` added to each advantage, mode = CheXbert 14-label vector | advantage computation, ~20 lines | free |
| **SC-GRPO weight** — multiply the gradient by the KL between the unconditioned policy and the policy shown its own successful report | ~30 lines, one extra forward per group | one forward pass |
| **EditGRPO mixed group** — replace 1–2 of 8 rollouts with sentence-edited copies toward the reference, similarity-matched, then **shuffle** | ~80 lines | rollout cost only |
| **SPIRE segment-wise prefix IS** — only if rollouts are replayed or come from a separate vLLM process | replace the per-token clip | free |
| **Keep Sampling Mask / off-policy masking** — only if rollouts are stale or async | trainer flags | free |

**Gate.** Each addition must beat its predecessor on the deciding metric **per GPU-hour**, not per step.

### Stage S7 — the routing system, measured end to end (M7)

| | |
|---|---|
| **Produces** | Share of studies routed small, cost per 1,000 studies, worst-finding audit on the small route, 0.8B distilled writer |
| **Why it can work** | MedGemma's reports were equal or better than the original in **68% of normal** vs **49% of abnormal** studies [W8]; CXRMate-RRG24 at 0.2B beats MAIRA-2 at 7B on 1/RadCliQ (0.887 vs 0.694) [W5] |
| **Code** | Distil with **weighted** on-policy distillation (AdaOPD-style), never plain OPD — plain OPD collapses into repetition within a few steps on report distillation |
| **Gate** | `P(routed small | abnormal study) ≤ α_A` on `D_cal`; and the cost–quality curve is better than "2B for everything" at the same worst-finding miss rate |

### Stage S8 — retention audit (M5)

| | |
|---|---|
| **Produces** | Worst-1 / worst-3 held-out drop after every phase, forward-KL monitor, adapter-scale sweep |
| **Why** | GRPO on medical VQA cut one held-out benchmark of a 2B VLM by **67.4%** while the suite average stayed flat [R19]; SFT drops IFEval 27.8 points where GRPO drops 3.4 [R18] |
| **Gate** | No held-out suite below a 10% worst-1 drop; if it is, CFA during RL (+11% step time) or routed LoRA experts [M6] |

### Stage S9 — the prescription agent (M8)

| | |
|---|---|
| **Produces** | Detect → retrieve → decide, with a rule-verifiable reward, on signed text only |
| **Why RL here** | There is no public finding→next-step dataset; the reward can be checked by a rule (guideline id, modality, interval), so RL works where imitation cannot |
| **Code** | Day-scale experiment in `prescription/RL-PRESCRIPTION.md` §9; the reward is 7 rule terms, no judge |
| **Gate** | A prompted 2B model scores < 0.9 on the checker; if it already scores 0.9, RL has nothing to add and the paper says so |

### Stage S10 — evaluation, once (M9)

Open `D_test` once. Report: CRIMSON, GREEN with its detection/reasoning split, RaTEScore, RadGraph F1
(with RadGraph-5 and RadGraph-XL named), CheXbert micro/macro-14/5 with precision and recall separated,
1/RadCliQ-v1 for leaderboard comparability, BLEU-4/METEOR/ROUGE-L for continuity, **all at matched
length**, plus per-severity hallucination on the normal cohort. Then submit to ReXrank.

## 3. Compute, honestly

| Configuration | Estimate | Source |
|---|---|---|
| 3B LoRA GRPO, 1 × 24 GB | feasible | EasyR1 benchmark |
| 4.66B LoRA GRPO, 16-bit | ≈19 GB by the "4× params" rule; at the edge | arithmetic |
| 2B LoRA GRPO + colocated vLLM | comfortable on 16–24 GB | inference |
| 4B RL at published scale | 4×A100 ~5 days / 1,000 steps (EditGRPO); 81 GPU-hours (GRASP) | [S1, S7] |
| 0.8B distillation from a 4B teacher | 4B bf16 ≈8 GB + 0.8B ≈1.6 GB, fits | estimate |

**Nothing in that table was measured on this machine.** M2 is the milestone that measures it, and the
default is 2B until it does.

## 4. Reading order for the paper-by-paper part

If you read only five entries, read these: **L1** (CXRMate-2 — the closest competitor, and the paper this
one must be positioned against), **S1** (EditGRPO — the only paper that fixes the exact failure this
writer will have), **C4** (CAP — the only 2026 paper with conformal inside an RL loop), **N1** (HalluCXR —
the confound that would sink the headline metric), **R8** (G²RPO — the diversity guard for
collapse-to-normal).

Then: **V1–V3** for the encoder, **R2/R3/R12** for the RL mechanics, **C1/C5/C6** for the guarantees,
**P1–P8** for the prescription module, **K1/K2** for the decoder arm, **U1/U2** for grounding, **N2/N3**
for the metrics.

---

# Part II — the papers, one entry each

**Format.** Every entry has the same six fields, so any two can be compared without re-reading them:

- **Intuition** — the idea in one or two sentences, in plain language.
- **Method & architecture** — what the paper actually does, in the paper's own terms.
- **Numbers** — copied from the named table/abstract; the protocol is named when it matters.
- **Code** — where the mechanic is implemented, or the few lines that capture it.
- **In CRRGN** — which stage of §2 it changes, and what it decides.
- **Caveat** — the reason not to trust it too far.

**Trust levels.** Entries assembled from abstracts and arXiv HTML in Dec 2026. Anything the earlier rounds
marked **UNVERIFIED** is flagged in the caveat. A number here is a pointer, not a citation: open the PDF in
`papers/pdf/` before it enters a table of your own.

---

## 7.0 The three predecessors — what CRRGN inherits and replaces

These are not background. The paper's R0 rung is RL-ACRGNet re-implemented, and R1–R4 replace exactly the
blocks the two classification papers built. Structural facts below were verified by
`docs/crrgn/code/check_repro.py` (29/29 checks, `reproduce/REPRODUCE.md`).

### P0a · MultiFusionNet (2024) — the multi-depth fusion head
- **Ref:** Agarwal, Arya, Meena, *Soft Computing* 28(19):11535–11551, DOI 10.1007/s00500-024-09901-x; preprint arXiv:2401.00728. Code in `papers/1-multifusionnet/code/`.
- **Intuition:** one CNN sees one scale. A chest X-ray finding may be a 3 mm nodule or a whole-lung opacity, so fuse several depths and several backbones before deciding.
- **Method & architecture:** two ImageNet backbones (ResNet50V2, InceptionV3) run in parallel. Each is tapped at five depths; each depth's feature map is reduced by a 1×1 convolution and **concatenated into a single "FDSFM" feature map** — width 128+256+512+1024+2048 = **3968** for ResNet50V2 (7×7), 3584 for InceptionV3 (5×5). Global average pooling, then a dense head. Six variants: TL-R50V2, TL-IncV3, M1 (single branch), M2, M3 (final maps only), M4 (two-branch fusion).
- **Numbers:** **61,393,699** total parameters, **16,011,011** trainable — both reproduced exactly. M4's head is 16,026,115 trainable on top of a 61.4M frozen model, ≈1.85× the single-branch head (M1, 8,669,699).
- **Code:** `MultifusionNet.py` in `papers/1-multifusionnet/code/`; the check re-derives both parameter counts and all six variant head sizes.
- **In CRRGN:** the FDSFM concat **is** the block replaced in stage S1 by attention pooling over four RAD-DINO depths. The clean finding to reuse: the three final-map variants (TL-R50V2, TL-IncV3, M3) have **identical** head size (525,315), so their ablation isolates encoder features, not capacity.
- **Caveat:** released code's dropout never ran (reproduced: parameter counts match, behaviour may not). Classification only, no text.

### P0b · CNN-O-ELMNet (2024) — the classifier that needs no backprop
- **Ref:** Agarwal, Arya, Meena, *IEEE TMI* 43(12):4200–4210, DOI 10.1109/TMI.2024.3416744.
- **Intuition:** if the last layer is a linear system, its solution is closed-form — so spend the compute on the features and the *feature selection* instead of on gradient descent.
- **Method & architecture:** CNN feature extractor → **Extreme Learning Machine** head, `C = pinv(H) @ T` (minimum-norm least squares) → **Imperialist Competitive Algorithm** searching the ELM's input weights per class (250 countries, 50 iterations ⇒ ≈11,750 ELM fits per seed) → severity grading.
- **Numbers:** the reproduction establishes three regimes: exact fit when hidden units ≥ samples (MSE 1.9e-13), underfit when samples exceed units (0.211), ridge → ELM as λ → 0 (relative difference 0.009). ICA lowers training MSE 2.8% on a 104-d weight vector in 8 iterations.
- **Code:** `check_repro.py` sections 2–3; `papers/2-cnn-o-elmnet/EXPLAINED.md`.
- **In CRRGN:** two uses. (a) The **heads** analogy: a cheap closed-form classifier is the right baseline for "small models for trivial tasks" (view, quality, devices). (b) A warning: the paper's own 1,200 hidden units against ~980 balanced training images puts it in the **interpolation regime**, where the training objective goes flat — an honest sentence for the related-work comparison.
- **Caveat:** the ICA is a weak optimiser on a degenerate objective; "O-ELM beats S-ELM" rests on a small training-objective gain producing a larger held-out gap.

### P0c · RL-ACRGNet (2026) — the system being extended
- **Ref:** Meena, Agarwal, Arya, arXiv **2606.02035** (supervisors' paper; code and splits requested at M0).
- **Intuition:** report generation is a sequence decision problem, so optimise the *clinical* outcome directly with RL instead of only imitating reports.
- **Method & architecture:** frozen ImageNet **DenseNet-121**, global-average-pooled to a **single 1,536-d vector** → **two-layer LSTM** decoder → **actor–critic** RL with two rewards, `r₁` (lexical/temporal) + `r₂` (clinical), **lookahead beam** decoding, and a **word-level curriculum** (generate the last few words first, then longer prefixes).
- **Numbers:** MIMIC BLEU-4 **0.124**, ROUGE-L **0.274**, BLEU-2 **0.258** — i.e. BLEU-2 already equals the 2026 leaders (0.259–0.271), which is why word overlap cannot demonstrate progress.
- **Code:** `papers/3-rl-acrgnet/` (EXPLAINED.md + paper.pdf). R0 in `reproduce/` re-implements it.
- **In CRRGN:** the skeleton kept (frozen encoder, cached features, imitate-then-reinforce, novelty above the backbone) and the design **inherited by rejection**: the single GAP vector goes (V2), the actor–critic goes (R1's group baseline removes the critic), the word-level curriculum becomes finding-level (a 2-layer LSTM cannot plan; a 2B transformer can), and `r₂`'s scaling bug becomes the reward unit test.
- **Caveat:** its `r₂` scores a report with the **opposite** finding higher than a correct rephrasing (0.865 vs 0.810 in its own worked example). Every composite reward in this project must be tested against exactly that case.

---

## 7.1 V — vision encoders (4 entries)

### V1 · RAD-DINO
- **Ref:** Pérez-García et al., *Radiology: AI*, weights `microsoft/rad-dino` (MIT), 2024–2026.
- **Intuition:** a model that has seen 800k chest X-rays organises its features around lungs, not ImageNet textures.
- **Method & architecture:** DINOv2 self-supervised pretraining on ~800k chest X-rays; **ViT-B/14, 86.6M parameters**, 518 px input → 37×37 patch grid; CLS token + patch tokens.
- **Numbers:** frozen linear probe macro-AUROC **92.26** on adults vs **77.60** for a frozen ImageNet DenseNet-121, **79.19 vs 56.11** on children; a *fully fine-tuned* DenseNet-121 reaches only **88.35**.
- **Code:** `AutoModel.from_pretrained("microsoft/rad-dino")`, forward once, cache; see the `DepthPool` sketch in §2/S1.
- **In CRRGN:** **the encoder** (stage S1). Replaces RL-ACRGNet's pooled ImageNet vector. Freezing is not a compromise — it beats fine-tuning a CNN.
- **Caveat:** no image–text alignment, so it cannot carry a contrastive image–text loss on its own; MedSigLIP-448 is the alternative where text alignment pays.

### V2 · Pooling destroys small findings
- **Ref:** round-1 probing study (note E3), on RAD-DINO.
- **Intuition:** averaging a 37×37 grid into one vector averages a 3 mm nodule out of existence.
- **Method & architecture:** compare CLS-token, global-average-pooled and lesion-box patch features for finding detection, plus a controlled-perturbation panel where the only signal is a small localised change.
- **Numbers:** nodule AUC **0.836** from CLS vs **0.964** from patch tokens inside the lesion box; on the perturbation panel CLS sits at chance (**0.500–0.524**).
- **Code:** no new code — it is the justification for the 32 visual tokens and the 14 finding queries in `DepthPool`.
- **In CRRGN:** decides the interface to the writer: **tokens, not a vector**. Every downstream cost (longer prompts, token pruning in Q1–Q5) follows from this choice.
- **Caveat:** measured on classification AUC, not on downstream report quality; the mapping from "tokens help detection" to "tokens help writing" is an assumption worth an ablation.

### V3 · Learned multi-depth pooling is the modern MultiFusionNet
- **Ref:** round-1 note E4.
- **Intuition:** let the model choose which depth to read for which finding, instead of hand-concatenating five depths.
- **Method & architecture:** attention-pool four depths of frozen RAD-DINO into **14 finding queries**, versus a linear head on CLS.
- **Numbers:** ≈**0.864** mean AUROC vs ≈**0.816** for the CLS linear head. Layer choice barely matters: blocks 9–12 ≈0.865, blocks 3/6/9/12 ≈0.864 — so read four depths for free.
- **Code:** the `DepthPool` module in §2/S1 is this, plus a second query set for the writer.
- **In CRRGN:** stage S1 and the direct successor to MultiFusionNet's FDSFM concat; also the argument that depth selection is not where the remaining gains are.
- **Caveat:** higher mean accuracy did not reliably shrink subgroup gaps — subgroup audits are required, not optional.

### V4 · Small chest X-ray-pretrained encoders (EVA-X)
- **Ref:** round-1 note E6.
- **Intuition:** if the task is nearly trivial (view, quality, device present), a 22M model trained on chest X-rays beats a big ImageNet ensemble.
- **Method & architecture:** chest X-ray pretraining at **6M** and **22M** parameters; evaluated as frozen and fine-tuned probes.
- **Numbers:** EVA-X-S (22M) macro-AUROC **0.828 vs 0.814** for a five-model ImageNet ensemble, at ≈**7.8×** less latency.
- **Code:** a head, not a model: in CRRGN the trivial sub-tasks are heads on the cached RAD-DINO grid, with EVA-X-S as the fallback if a head underfits.
- **In CRRGN:** supports "small models for trivial tasks" (claim C3) and gives the fallback path.
- **Caveat:** classification only; no generative evidence.

---

## 7.2 W — report-generation systems (15 entries)

These are the people to beat. Read W5 and L1 first; they are the same family as this paper.

### W1 · CARE-X
- **Ref:** ReXrank leaderboard, 2026 — SigLIP2-so400M + Phi-4-mini 3.8B.
- **Intuition:** classifier heads give the writer a finding prior, and RL sharpens the wording on top.
- **Method & architecture:** ≈4.2B VLM with **auxiliary classifier heads** plus RL.
- **Numbers:** 1/RadCliQ-v1 **1.213**, GREEN **0.388**, RaTEScore 0.607, RadGraph 0.283, BLEU-2 0.267 — best open-architecture entry.
- **Code:** the auxiliary-head idea is reused (stage S1 heads + S3 auxiliary label loss); weights are closed.
- **In CRRGN:** the **stretch target** and the precedent that heads plus RL beat raw scale.
- **Caveat:** closed weights; leaderboard-only numbers with no ablation, so nothing is attributable.

### W2 · REVA-PO
- **Ref:** Li et al., arXiv **2607.10147** v2, Sep 2026; code `LiGuo12/REVA_PO`.
- **Intuition:** GRPO's KL anchor is a moving target that gets gamed; reset the reference to the best validation checkpoint instead.
- **Method & architecture:** two fixes — **RER** (per-response KL weights driven by advantage and reference entropy) and **VAPR** (periodic reset of reference *and* current policy to the best validation checkpoint) — in a three-stage pipeline: warm-up → classifier-guided SFT → RL, LoRA on Qwen2.5-VL 3B/7B.
- **Numbers:** MIMIC-CXR CheXpert precision **0.569**, CheXpert F1 **0.506**, RadGraph F1 **0.246**; BLEU-4 +5.1% MIMIC, +3.6% IU-Xray; CheXpert F1 +4.5%, RadGraph F1 +12.8% over prior leaders (RadGraph 0.218 → 0.246 over STREAM). Two RTX 4090s.
- **Code:** stage S5's `beta=0.0` plus validation-anchored resets is this paper's discipline, in ~15 lines around the trainer loop.
- **In CRRGN:** the reference discipline (resets, not an EMA KL anchor) and a **like-for-like baseline** — same datasets, same metrics as RL-ACRGNet. Also a warning: its BLEU-4 reward beat its RadGraph reward on CheXpert F1 (0.506 vs 0.480), so reward weights cannot be assumed, only tuned on `D_design`.
- **Caveat:** LoRA on 3B/7B needs 2×4090-class cards; its own reward comparison undercuts the "clinical reward always wins" story.

### W3 · UniRG-CXR
- **Ref:** arXiv **2601.17151** v2, 2026; open weights, 9B.
- **Intuition:** one RL recipe with several reward families (rules + model + LLM) can cover four datasets and both generation settings.
- **Method & architecture:** GRPO with **composite rule-based, model-based and LLM-based rewards**; conditions on image, indication and optional priors.
- **Numbers:** 1/RadCliQ-v1 **1.18**, RadGraph 0.268, GREEN 0.36, RaTEScore 0.602, BLEU-2 0.259 — SOTA on the Feb 2026 ReXrank snapshot across four datasets.
- **Code:** its reward composition is the closest published analogue of the 7-term composite; read it before fixing weights.
- **In CRRGN:** the strongest open baseline and the **teacher for distillation** (REVA-PO's own teacher is UniRG-CXR-8B).
- **Caveat:** trained on IU-Xray too, so its IU numbers are partly in-domain; 9B does not fit the 24 GB budget as a student.

### W4 · CXRG-SVLM
- **Ref:** *Scientific Reports*, Oct 2026.
- **Intuition:** a 2B VLM with 1.9% of its weights trained can be competitive if the task is narrowed to the Findings section.
- **Method & architecture:** QLoRA-tuned small VLM, multi-view input, Findings-section generation, rule-based entity evaluation.
- **Numbers:** **1.99B** loaded, **38.1M trainable (1.91%)**; IU-Xray ROUGE-L **0.3527**, METEOR **0.2744**; **5.27 s** per report on one GPU. Strongest F1 for normal descriptors; measurable agreement for effusion, pneumothorax, mediastinum.
- **Code:** the training configuration is the budget proof point for stage S3.
- **In CRRGN:** evidence that the 2B + LoRA regime is publishable at this venue level, plus the **latency benchmark** for the cost table.
- **Caveat:** rule-based entity matching, not RadGraph/GREEN — its numbers are not comparable with ReXrank and must not be put in the same column.

### W5 · CXRMate-RRG24 / CXRMate-2
- **Ref:** ReXrank entry + round-1 notes A4/B5; public weights.
- **Intuition:** a tiny encoder–decoder with a *clinical* reward can beat a 7B model with a lexical one.
- **Method & architecture:** CXRMate-RRG24: 0.2B encoder–decoder, **SCST with a RadGraph reward**. CXRMate-2: 3B decoder on frozen RAD-DINO, **conditioned on the prior study**.
- **Numbers:** RRG24 1/RadCliQ-v1 **0.887**, RadGraph 0.22, GREEN 0.338, RaTEScore 0.521, BLEU-2 0.198. CXRMate-2: BLEU-4 0.245, ROUGE-L 0.421, RadGraph-XL 40.3, CheXbert 48.3, GREEN 46.6, RaTEScore 67.6.
- **Code:** SCST is the pre-GRPO baseline in the ladder; the encoder+decoder split is the shape CRRGN keeps.
- **In CRRGN:** **the single most important comparison.** It is RL-ACRGNet's family with a clinical reward, at 0.2B, beating MAIRA-2 (0.694). The paper's claim cannot be "small + RL"; it must be the guarantee.
- **Caveat:** CXRMate-2 uses priors, so its numbers belong in a separate column; RRG24's 0.887 is on the RRG24 split, not MIMIC test.

### W6 · MAIRA-2
- **Ref:** Microsoft, 2024–2026; research licence, 7B.
- **Intuition:** grounding, frontal+lateral, prior and indication are all inputs a radiologist uses; a 7B VLM can take all of them.
- **Method & architecture:** 7B medical VLM with grounding (findings + boxes), two views, prior study, indication text.
- **Numbers:** own official test (2,461 findings reports): BLEU-4 **0.234**, METEOR 0.419, ROUGE-L 0.384, RadGraph F1 **0.346**, CheXbert micro-14 0.585 / macro-14 0.427. On ReXrank: 1/RadCliQ-v1 **0.694**, RadGraph 0.131, GREEN 0.224.
- **Code:** its grounding format (finding text + box) is the input format adopted for the grounding head in stage S3.
- **In CRRGN:** the "official test" reference and the **clearest evidence that protocols are not interchangeable** — 0.384 ROUGE-L on its own split vs 0.694 1/RadCliQ on ReXrank.
- **Caveat:** research licence; number cannot be moved between protocols.

### W7 · CheXOne-R1
- **Ref:** ReXrank entry, 2026; open weights, Qwen2.5-VL-3B already GRPO-trained.
- **Intuition:** start from a model that has already had the RL stage, and see how much SFT is left to do.
- **Method & architecture:** GRPO-tuned 3B chest X-ray reporter.
- **Numbers:** 1/RadCliQ-v1 **1.023** (best open at ≤3B), RadGraph 0.234, GREEN 0.314, RaTEScore 0.519, **CRIMSON 0.080**, BLEU-2 0.215.
- **Code:** the starting checkpoint for S5 if SFT is skipped; also the prompt format.
- **In CRRGN:** the **skip-most-of-SFT** option and the cautionary case for single-metric ranking: fifth on 1/RadCliQ, worst-but-two on CRIMSON (0.080).
- **Caveat:** CRIMSON 0.080 is the whole argument for reporting CRIMSON beside GREEN.

### W8 · MedGemma evaluation
- **Ref:** *Nature Medicine*, Oct 2026.
- **Intuition:** a medically tuned 4B can be 500× cheaper than the most expensive comparator at competitive accuracy — and it is *better on normal studies* than on abnormal ones.
- **Method & architecture:** systematic evaluation of MedGemma across tasks against general and medical models, with a **compute-normalised** comparison.
- **Numbers:** "medically specialized models such as MedGemma exhibited a distinct performance-efficiency advantage"; **500-fold** compute difference vs the most expensive comparator; generated reports equal or better than the original in **68% of normal** vs **49% of abnormal** studies.
- **Code:** none; it is the empirical basis for the routing decision in stage S7.
- **In CRRGN:** the **"normal is easy"** evidence behind the triage gate, and the cost argument. The gate's queue is both the biggest and the easiest part of the workload.
- **Caveat:** the 68/49 figure is a study-level statistic on one dataset, not a guarantee; a population with more subtle disease moves it.

### W9 · CheXalign
- **Ref:** ACL 2025 long, `2025.acl-long.1342`.
- **Intuition:** preference pairs can be generated automatically from clinical metrics, so alignment needs no human annotators.
- **Method & architecture:** automated preference-pair generation for chest X-ray VLMs, then **offline DPO or KTO**; evaluated on CheXagent (8B) and CheXagent-2.
- **Numbers:** KTO moved GREEN **0.249 → 0.328** with **no alignment tax on six other chest X-ray tasks**. Under a GREEN-only objective reports ran **2.51×** longer than the reference; with length control, **1.23×**.
- **Code:** the length-controlled objective is the pattern for stage S4's length term and for checkpoint selection (select with LC-GREEN, not GREEN).
- **In CRRGN:** the **length-hacking evidence** and the offline-preference alternative to a reward model.
- **Caveat:** offline DPO cannot optimise a metric the pairs were not built from.

### W10 · CLARIFID
- **Ref:** *Expert Systems with Applications*, Mar 2026, S0957417425042484.
- **Intuition:** the Impression is what clinicians read; give it its own reward.
- **Method & architecture:** section-aware pretraining (Findings → Impression), then **PPO with the CheXbert F1 of the Impression as reward**, controlled decoding that completes Findings first, ViT multi-view encoder, next-token forcing plus report-level re-ranking at inference.
- **Numbers:** claims SOTA clinical efficacy on MIMIC-CXR; the abstract read gave no digits.
- **Code:** a PPO baseline against group RL; the "Findings first, then Impression" decoding constraint is cheap and worth copying.
- **In CRRGN:** the strongest argument that the **Impression deserves its own reward term**, and the controlled-decoding trick.
- **Caveat:** an Impression-only CheXbert reward is exactly the over-reporting risk OraPO showed (precision 0.24 vs recall 0.83): report precision and recall separately.

### W11 · GRAIL
- **Ref:** Findings of EMNLP 2026, `2026.findings-emnlp.536`.
- **Intuition:** an independent expert can rank your candidate reports by image consistency, and that ranking can be a reward without narrowing what the model may say.
- **Method & architecture:** frozen expert's anatomical/label priors **rank candidate reports by image consistency**, combined with textual and clinical rewards; LoRA r=16, α=32 on decoder self-attention and MLP.
- **Numbers:** covered-label F1 **55.8 → 57.2**; uncovered-label F1 **42.1 → 42.4** — no degradation outside the expert's label space (−0.3). 80 GB A100, batch 8, 3 epochs.
- **Code:** the reranker is a reward term; the coverage metric is an audit on the reward's label space.
- **In CRRGN:** the template for a **reward that does not narrow the output space**, plus the coverage metric that answers "does the reward bias what can be said?"
- **Caveat:** the expert's label space is CheXpert's top-5, narrower than the 14 findings used here.

### W12 · UR²-MLLM
- **Ref:** Findings of EMNLP 2026, `2026.findings-emnlp.696`.
- **Intuition:** make uncertainty a training signal rather than a post-hoc gate.
- **Method & architecture:** three stages — uncertainty-aware perception, grounded multimodal reasoning, clinically faithful generation via RL — plus a pipeline of uncertainty-aware reasoning trajectories.
- **Numbers:** not extracted from the excerpt read.
- **Code:** none yet; its trajectory format is a candidate for the SFT data mix.
- **In CRRGN:** the closest precedent for uncertainty *inside* training, hence a direct competitor to the claim that conformal bands belong in the reward.
- **Caveat:** no numbers captured; read the tables before citing, and do not claim priority over it without checking its dates.

### W13 · DobicVLM
- **Ref:** arXiv **2607.18988**, 2026.
- **Intuition:** with 1,000 image–report pairs you cannot train a reward model, but you can write rules.
- **Method & architecture:** SFT on MedGemma-4B, then GRPO with **rule-based rewards**: structural verification, an anatomical checklist, semantic similarity, length constraints — **no neural reward model**.
- **Numbers:** 1,000 image–report pairs (private), blinded expert review on **69** held-out cases; best impression accuracy **27.2%**, medical terminology **86.5%**, beating Gemini 2.5 Flash and the MedGemma-4B baseline on most criteria, with minor losses in completeness and referrals.
- **Code:** the rule set is a template for §8.2's composite, especially the "referrals" criterion.
- **In CRRGN:** the best evidence that **rule-based rewards suffice at small data scale**, and a precedent for scoring referrals — directly relevant to the prescription module.
- **Caveat:** private data, 69 cases, no public split; a design precedent only, never a comparable number.

### W14 · CURV
- **Ref:** NeurIPS 2025.
- **Intuition:** a report that states its confidence is safer than one that sounds certain everywhere.
- **Method & architecture:** uncertainty modelling + a structured reasoning module + **coherence-driven RL**, so the report expresses diagnostic confidence.
- **Numbers:** qualitative claims of interpretability and clinical accuracy; no digits in the excerpt.
- **Code:** none; the coherence reward is not a formal control.
- **In CRRGN:** the "confidence in text" prior art. The difference: here confidence is **calibrated with a guarantee**, not merely expressed.
- **Caveat:** coherence-driven RL is not risk control; do not describe it as one.

### W15 · Phrase-grounded APO
- **Ref:** CVPR 2026.
- **Intuition:** preference optimisation over phrase-level clinical facts transfers across generators, so it can be applied to both the 0.8B and the 2B writer with one recipe.
- **Method & architecture:** phrase-grounded automatic preference optimisation, evaluated across RGRG, XrayGPT, GPT4-inhouse, R2GenGPT, CV2DisGPT2 and four datasets (MIMIC-CXR, CheXpert, VinDr, Chest ImaGenome Gold).
- **Numbers:** improvements **8–42%** on the main datasets, **13.5–78.29%** (mean 39.98%) on Chest ImaGenome Gold.
- **Code:** a model-agnostic preference stage, usable after RL or instead of it.
- **In CRRGN:** supports applying the same reward across model sizes; a candidate "after RL" stage if RL alone plateaus.
- **Caveat:** gains are metric-specific and the baselines are weaker than 2026 leaders.

---

## 7.3 S — supervised objectives and SFT/RL hybrids (9 entries)

The SFT stage is no longer "cross-entropy". Stage S3 chooses the loss from the model's own prior.

### S1 · EditGRPO
- **Ref:** Zhang et al., IJCNLP-AACL 2025, arXiv **2509.22812**, code `taokz/EditGRPO`.
- **Intuition:** when the model writes "no acute cardiopulmonary process" eight ways, the group has zero reward variance and no gradient. Inject a *better* sample by editing toward the reference.
- **Method & architecture:** mixed-policy GRPO. Inside each group of G rollouts, replace 1–2 with **minimally edited copies** of the model's own output — sentences conflicting with the reference deleted or replaced, similarity-matched — then recompute log-probs and advantages. Built on Dr. GRPO, reward = unweighted sum of clinical metrics.
- **Numbers:** Qwen2.5-VL-3B, MIMIC-CXR, mean over 7 clinical metrics: SFT (ep3) **0.4401**, GRPO without SFT **0.1735**, SFT+GRPO 0.4228, SFT+Dr. GRPO 0.4528, **SFT+EditGRPO 0.4716**; paragraph-level edits 0.4380. RadGraph F1 slightly lower (0.2841 vs 0.2959). OOD: IU-Xray 0.4348 vs 0.4160; PadChest-GR **0.2595** vs 0.1926. 4×A100 80 GB, ~5 days for 1,000 steps.
- **Code:** the group builder in §8.3; **shuffle the group** after editing, or the model learns the position rather than the content.
- **In CRRGN:** the default RL stage shape (S5). It is the only paper that fixes the exact failure this writer will have.
- **Caveat:** LoRA not stated, no forgetting measurement, RadGraph F1 regresses — report it separately.

### S2 · ASFT (anchored SFT)
- **Ref:** Zhu et al., ICLR 2026, arXiv **2509.23753**, code `zhuchichi56/ASFT`.
- **Intuition:** DFT's reweighting is right about the gradient and too aggressive about unlikely tokens; a light KL to the reference holds it in place.
- **Method & architecture:** reads DFT as reward-weighted regression, keeps its token-probability weights, adds **KL to the reference model**; LoRA variant is the recommended one.
- **Numbers:** LLaMA-2-7B medical: base 31.38, SFT 33.44, DFT **25.97**, iw-SFT 33.04, **ASFT 42.03**, GRPO 32.53, DAPO 42.25, SFT→DAPO 40.24, **ASFT→DAPO 44.10**. Cost with LoRA: 0.594 h / 40.70 GB vs SFT 0.524 h / 38.96 GB; DAPO 21.6 h / 488 GB.
- **Code:** §8.1; ASFT is not in TRL — ~10 lines in `compute_loss`.
- **In CRRGN:** the writer's SFT loss (S3), the single biggest cheap gain in the plan (12.4% relative SFT, 9.6% after RL).
- **Caveat:** multiple-choice medical QA on a 2023 text model, not long reports or VLMs; the KL weight is not recorded — tune on `D_design`.

### S3 · EAFT (entropy-adaptive fine-tuning)
- **Ref:** Diao et al., 2026, arXiv **2601.02151**, code `PRIS-CV/EAFT`.
- **Intuition:** the tokens that wreck general skill are the ones the model is *confident and wrong* about; damp those, keep the rest.
- **Method & architecture:** traces SFT forgetting to "confident conflicts" and scales each token's loss by the normalised **entropy of its prediction**.
- **Numbers:** Qwen3-4B-Thinking medical: medical average SFT 73.6 vs EAFT 73.7; general average SFT **81.3 (−4.8)** vs EAFT **84.5 (−1.6)**. Tool calls: BFCL v3 61.4 vs 60.8, general **74.8 (−6.3)** vs **77.5 (−3.6)**.
- **Code:** three lines after the loss: normalise entropy, multiply by `sigmoid(h_norm)`.
- **In CRRGN:** **always on** as a gate over ASFT (S3), for both writer and agent (§8.1).
- **Caveat:** improves retention, not target accuracy; text only; effect on a later RL stage untested.

### S4 · SDFT (self-distillation)
- **Ref:** Shenfeld et al., 2026, arXiv **2601.19897**; in TRL as `trl.experimental.sdft.SDFTTrainer`.
- **Intuition:** the same model, shown the demonstration in its context, knows a better next token than it produced — that gap is a dense signal with no reward function.
- **Method & architecture:** student generates from the plain prompt; teacher = same weights with the demonstration in context, scoring the student's own tokens (on-policy, dense).
- **Numbers:** Qwen2.5-7B new-task/six-benchmark average — medical: SFT 35.5/60.2, DFT 36.2/64.0, **SDFT 40.2/65.4**, base 30.1/65.5; tool use: SFT 63.2/56.0, **SDFT 70.6/65.4**. Answer-only supervision, Olmo-3-7B: base 31.2, SFT 23.5, **SDFT 43.7**. ≈2.5× FLOPs, 4× wall clock.
- **Code:** the trainer exists; use it only when the agent's general skills drop.
- **In CRRGN:** the prescription agent's SFT (few expert trajectories, must keep tool skill); an ablation for the writer.
- **Caveat:** needs the model to exploit in-context demonstrations; untested on VLMs and reports.

### S5 · Beyond log-likelihood
- **Ref:** Li et al., ICML 2026, arXiv **2510.00526**.
- **Intuition:** which SFT objective wins depends on how well the base model already predicts the target text — measure that, then choose.
- **Method & architecture:** compares NLL against −p-family objectives across 8 backbones, 27 benchmarks, 7 domains; the predictor is the **mean predicted probability of training tokens before fine-tuning**.
- **Numbers:** p̄ = 0.76–0.81 (maths, model-strong), 0.50–0.59 (medical, intermediate), 0.01–0.07 (puzzles, weak). Medical accuracy NLL vs −p: Qwen2.5-1.5B 35.13 vs 35.02; LLaMA-3.1-8B 47.23 vs 45.89. Puzzles exact match: NLL 35.20 vs **−p 0.00**.
- **Code:** `p_bar = (logits.softmax(-1).gather(-1, y).mean())` over ~500 held-out reports — one pass, stage S3 step 2.
- **In CRRGN:** the **decision rule** for the SFT loss; without it, the choice is folklore.
- **Caveat:** text-only QA; for a VLM the prior also depends on projector alignment, so measure after alignment.

### S6 · SFT or RL for tool-calling agents
- **Ref:** Laskar et al., REALM @ EMNLP 2026, arXiv **2609.17848**.
- **Intuition:** for a small model with a well-specified task, imitation usually wins; RL wins when the data moves.
- **Method & architecture:** controlled comparison of LoRA SFT, GRPO and SFT→GRPO on six Qwen3 models (0.6B–32B), three function-calling datasets plus their mix, in-distribution and cross-dataset.
- **Numbers:** LoRA SFT best in-distribution in **15 of 18** settings; GRPO wins **29 of 54** cross-dataset settings by <1 point on average; SFT→GRPO "rarely strongest". Qwen3-4B on xLAM: SFT 88.0, GRPO 83.3, SFT→GRPO 84.2 (zero-shot 76.6); Qwen3-0.6B: 85.6 / 79.2 / 81.1 (66.0).
- **Code:** the training order for both writer and agent; also the 0.6B result that makes S7's distillation credible.
- **In CRRGN:** the **agent's training order** — SFT is the main stage, GRPO is a tested add-on — and the counterweight to "RL everywhere".
- **Caveat:** SFT→GRPO split data in half, handicapping it; generic function calling, not clinical advice.

### S7 · GRASP
- **Ref:** Dong et al., 2026, arXiv **2610.34561**, code `sea-comet/GRASP-MedVQA`.
- **Intuition:** why throw away a rollout group where all answers are wrong (or all right)? The reference still teaches on those groups.
- **Method & architecture:** every update applies RL (GSPO-style) to the model's own reasoning **and** an SFT branch on the gold answer weighted by **group accuracy**, so all-correct and all-wrong groups still teach.
- **Numbers:** Qwen3-VL-8B LoRA exact match (in-domain / OOD open / OOD all): zero-shot 51.9/15.9/25.6; SFT 62.5/22.9/21.2; GSPO 60.4/22.8/28.0; staged SFT→GSPO 63.9/23.0/27.0; HPT switch 68.7/24.2/29.8; **GRASP 71.9/25.5/28.6**. Rank-32 LoRA 102.7M trainable (1.17%); 4×A100 80 GB, 20 h (81 GPU-hours).
- **Code:** add `nll(gold) * (1 - group_mean_reward)` to the RL loss — cheaper than EditGRPO (~20 lines).
- **In CRRGN:** the **cheap alternative** to EditGRPO for the writer; both are R6 rungs, pick by GPU-hour.
- **Caveat:** short-answer VQA, not long reports; with a continuous reward the group-accuracy weight must be redefined (use group std).

### S8 · DFT
- **Ref:** Wu et al., ICLR 2026, arXiv **2508.05629**; in TRL as `SFTConfig(loss_type="dft")`.
- **Intuition:** the SFT gradient is a policy gradient whose implicit reward is inverse to the model's probability of the expert action — so up-weight the unlikely tokens.
- **Method & architecture:** multiplies each token's NLL by the model's probability of that token (stop-grad). One-line change.
- **Numbers:** Average@16 maths: Qwen2.5-Math-1.5B base 15.92, SFT 18.01, **DFT 31.58**; LoRA 16.87 vs **32.90**. Qwen2.5-VL-3B MathVerse 35.66 vs 37.54. **Medical QA: 25.97, below base 31.38 and SFT 33.44.**
- **Code:** `loss = (p.detach() * nll).mean()`; it is the weight function inside ASFT.
- **In CRRGN:** the **ingredient**, never the whole loss on medical text.
- **Caveat:** collapses where the model is weak (−p exact match 0.00); gains live where knowledge already exists.

### S9 · On-policy distillation and teacher choice
- **Ref:** round-1 notes F7/F8.
- **Intuition:** RL's on-policy data with SFT's dense signal — the teacher scores the student's own tokens instead of the student mimicking the teacher's.
- **Method & architecture:** student writes, teacher scores every token; F8 isolates what the *teacher* contributes to what the student keeps.
- **Numbers:** **74.4%** AIME'24 for **1,800** GPU-hours vs 67.6% for **17,920** with RL. Students of an RL-trained teacher keep OOD skills (relative OOD-change **0.131** vs **1.998** for a base teacher).
- **Code:** the distillation loop in §8.4, with AdaOPD-style weighting.
- **In CRRGN:** the 4B→0.8B distillation (S7) and the rule **distil from the RL teacher, never an SFT-only one**.
- **Caveat:** plain OPD collapses into repetition on report distillation — the weighted variant is required.

---

## 7.4 R — RL algorithms (23 entries)

The base and its repairs. The one-line summary: group RL won because it deletes the critic; everything since
is bias correction, multi-reward arithmetic, and stability.

### R1 · GRPO
- **Ref:** Shao et al. (DeepSeekMath), 2024; round-1 note C1.
- **Intuition:** use the other samples of the same image as the baseline, so no critic is needed.
- **Method & architecture:** sample G outputs per prompt; advantage = (reward − group mean) / group std; PPO-style clipped ratio; no value network.
- **Numbers:** removes "another model of comparable size as the policy model" from memory; under the same reward, matches or beats SCST (GREEN **41.7** vs 41.5 with LoRA).
- **Code:** `GRPOConfig` in §2/S5, with the 2025–2026 corrections on top.
- **In CRRGN:** the base algorithm (S5).
- **Caveat:** the 2024 loss has length and difficulty biases; use R2's fixes, not vanilla.

### R2 · DAPO and Dr. GRPO
- **Ref:** round-1 notes C2 (DAPO), C3 (Dr. GRPO).
- **Intuition:** two normalisations in GRPO are silently wrong — dividing by length rewards length, dividing by std rewards difficulty.
- **Method & architecture:** DAPO — **token-level loss** averaging plus **clip-higher** (ε_low 0.2, ε_high 0.28). Dr. GRPO — drop length and std normalisation, keep the mean baseline.
- **Numbers:** DAPO's fixes took a 32B model from **30 to 50** on AIME; TRL labels GRPO's std normalisation "not recommended".
- **Code:** `loss_type="dr_grpo"` or `"dapo"` + `epsilon_high=0.28`.
- **In CRRGN:** the loss (S5). Use Dr. GRPO as the default, DAPO as the arm.
- **Caveat:** no VLM-with-long-text evidence; tuned on maths.

### R3 · GDPO
- **Ref:** Liu et al., PMLR **v306**, 2026; round-1 note C4.
- **Intuition:** if you sum five rewards *then* normalise, five different reward combinations collapse to the same advantage; normalise each term first.
- **Method & architecture:** decoupled per-reward normalisation before summing; the paper shows direct GRPO normalisation destroys signal resolution and can fail early.
- **Numbers:** consistently beats GRPO on tool calling, maths and coding, on both correctness and constraint-adherence.
- **Code:** `multi_objective_aggregation="normalize_then_sum"` — one flag, but verify it is applied per term.
- **In CRRGN:** **required**, because the reward has 6–7 terms (S4/S5).
- **Caveat:** text-only evidence; report-like rewards untested.

### R4 · CISPO and the ScaleRL study
- **Ref:** round-1 note C5; MiniMax ScaleRL, ~400,000 GPU-hours.
- **Intuition:** a hard clip can zero a token's gradient entirely; clip the importance weight so every token still learns.
- **Method & architecture:** CISPO clips importance weights rather than the objective; ScaleRL compares recipes at scale and recommends CISPO, **FP32 logits at the LM head**, and **zero-variance filtering**.
- **Numbers:** 400k GPU-hours; GSPO diverged in their runs and the MoE run did not recover.
- **Code:** three free settings in the trainer config; log FP32 at the head.
- **In CRRGN:** the robustness check and three free settings (S5/S6).
- **Caveat:** their scale is ~100× this one; only the cheap recommendations transfer.

### R5 · GSPO and SAPO
- **Ref:** round-1 note C6; Qwen's SAPO note for Qwen3-VL.
- **Intuition:** do the ratio at sequence level (GSPO) or replace the hard clip with a soft gate (SAPO).
- **Method & architecture:** GSPO — one sequence-level probability ratio per report, claimed to stabilise MoE RL; SAPO — smooth importance gating.
- **Numbers:** GSPO's MoE stability claim is **contested** by R4, which saw it diverge.
- **Code:** an ablation arm alongside the MoE arms, not the default.
- **In CRRGN:** ablation only, tied to the routed-experts arms (S6/S8).
- **Caveat:** if used, report the divergence check, not only the final score.

### R6 · VAPO
- **Ref:** round-1 "checked, not kept".
- **Intuition:** a modern value-based PPO — better than GRPO if you can afford a critic.
- **Method & architecture:** value-augmented PPO variant with a trained critic.
- **Numbers:** SPIRE reports VAPO keeping an advantage on Qwen2.5-7B AIME-2024 (60.4 vs 58.6) at the cost of a separate critic.
- **Code:** none in the 24 GB plan.
- **In CRRGN:** cluster-tier upper bound only.
- **Caveat:** the critic is exactly what group RL removed; irrelevant on one GPU.

### R7 · C-GRPO
- **Ref:** NeurIPS 2026 (round-1 C-list).
- **Intuition:** decide when to stop sampling with a conformal stopping rule that has a finite-sample guarantee.
- **Method & architecture:** conformal stopping for adaptive rollout budgets.
- **Numbers:** not extracted.
- **Code:** a budget controller around the rollout loop.
- **In CRRGN:** the only prior art for **conformal inside the RL loop** other than C4; a cheaper alternative to a fixed G.
- **Caveat:** controls the *stopping* decision, not the output's correctness — do not conflate with the report gate.

### R8 · G²RPO
- **Ref:** Rad et al., PMLR **v306**, 2026.
- **Intuition:** GRPO is a flow on the simplex that pushes probability onto one mode; add a bonus for under-represented *correct* modes.
- **Method & architecture:** formalises GRPO's collision field, then adds an advantage bonus **inverse to each mode's probability**.
- **Numbers:** GRPO loses up to **57%** of active correct modes; G²RPO raises coverage **172–205%**, reduces single-mode concentration, prevents late entropy crash, pass@1 **+1.4 to +7.9**.
- **Code:** ~20 lines in the advantage computation; **mode = CheXbert 14-label vector** (two reports with the same findings are the same mode).
- **In CRRGN:** the **diversity guard** against collapse into "no acute cardiopulmonary process" (S6).
- **Caveat:** "mode" is defined for maths answers; the finding-vector instantiation is an untested adaptation — state it.

### R9 · GTPO and GRPO-S
- **Ref:** Tan et al., PMLR **v306**, 2026.
- **Intuition:** spread the reward across tokens in proportion to policy entropy, so tokens that are still undecided get the learning signal.
- **Method & architecture:** entropy-weighted reward at token (GTPO) or sequence (GRPO-S) level.
- **Numbers:** new SOTA on AIME and MATH-500 against prior entropy-guided baselines.
- **Code:** alternative to the G²RPO bonus — try **one**, not both.
- **In CRRGN:** a variant arm if the entropy trace collapses.
- **Caveat:** entropy-weighted rewards interact with the length guard; measure length ratio alongside.

### R10 · MRPO
- **Ref:** Han et al., PMLR **v306**, 2026.
- **Intuition:** constrain the *size* of policy updates with an L1 budget instead of a KL, which is what suppresses small perturbations.
- **Method & architecture:** L1 constraint with a TRPO-style monotone-improvement bound; sparse updates.
- **Numbers:** doubles GRPO's preference-alignment gain; beats DAPO on maths; beats offline DPO using only binary rewards.
- **Code:** candidate for the offline preference stage, not the online loop.
- **In CRRGN:** interesting for an offline stage; not the main loop.
- **Caveat:** no vision or generation evidence.

### R11 · SDPO (RL via self-distillation)
- **Ref:** Hübotter et al., PMLR **v306**, 2026.
- **Intuition:** show the model the *feedback* and ask it what it would do now — then distil that into the unconditioned policy.
- **Method & architecture:** tokenised feedback conditions a self-teacher; its next-token predictions are distilled into the policy; works from scalar feedback by treating successful rollouts as implicit feedback for failures.
- **Numbers:** improves sample efficiency and final accuracy over strong RLVR baselines on scientific reasoning, tool use, LiveCodeBench v6.
- **Code:** one extra conditioned forward pass per rollout.
- **In CRRGN:** the principled version of EditGRPO for the writer (the "feedback" is the reference report). **Pick one** of S1/S4/R11/R12.
- **Caveat:** needs feedback text; overlaps R12 and S4.

### R12 · SC-GRPO
- **Ref:** Findings of EMNLP 2026, `2026.findings-emnlp.1766`.
- **Intuition:** when a group has several good reports with different wording, weight the gradient by how much showing the model its own *verified* answer changes its distribution.
- **Method & architecture:** condition the model on its own verified trajectory, measure per-token KL to the unconditioned policy, use that KL as a **multiplicative weight** on the GRPO gradient (not as a distillation target — the paper proves the weighted-average solution is infeasible).
- **Numbers:** **+8.1%** over GRPO, **+5.9%** over DAPO across five benchmarks, stronger OOD, beats OPD.
- **Code:** ~30 lines plus one forward pass per group (§8.3).
- **In CRRGN:** credit assignment for exactly the multi-valid-report case (S6).
- **Caveat:** needs a reliable reward: with a noisy reward the "verified" set is wrong.

### R13 · JANUSPO
- **Ref:** AACL 2026 long, `2026.aacl-long.200`.
- **Intuition:** asymmetric trust — allow bigger downward than upward updates, and let the negative side carry more KL.
- **Method & architecture:** asymmetric PPO clipping (ε⁺ < ε⁻), asymmetric KL (β_pos < β_neg, doubling as an entropy regulator), and **turn-weighted terminal-reward decomposition** for multi-turn rollouts.
- **Numbers:** Qwen2.5-3B GSM8K 74.8 → **84.3 ± 0.2** across 14 ablations; 7B 85.3 → **93.6** with no retuning; reduces exactly to GRPO at n = 1.
- **Code:** the agent's RL config (S9); two constants and a turn-weight.
- **In CRRGN:** the **prescription agent**, whose rollouts are multi-turn tool calls.
- **Caveat:** single-turn text evidence; no VLM test.

### R14 · SPIRE
- **Ref:** EMNLP 2026 main, `2026.emnlp-main.1613`.
- **Intuition:** if rollouts are replayed or asynchronous, the per-token ratio is computed over a mismatched prefix — do it per segment with a variance-aware clip.
- **Method & architecture:** segment-wise prefix importance sampling with a Rényi-2 clip per segment; replaces the per-token PPO clip, plus a 5-line online variance update.
- **Numbers:** best in **13 of 15** controlled cells; Llama-3.1-8B **+4.9** MATH-500, **+5.2** AIME-2024 over GRPO, largest gains where the off-policy fraction is largest; 6.8k GPU-hours.
- **Code:** drop-in clip replacement.
- **In CRRGN:** required when rollouts come from a separate vLLM process, which is the normal single-GPU setup (S6).
- **Caveat:** tuned for long CoTs; report lengths differ.

### R15 · OWPO
- **Ref:** Yang et al., PMLR **v306**, 2026.
- **Intuition:** separate *direction* (from the verifier) from *magnitude* (from the reference): push harder where you lag, lock gains where you lead.
- **Method & architecture:** asymmetric reweighting against the reference with iterative reference updates (a ratchet).
- **Numbers:** beats DAPO, OPD and MOPD; removes the fixed-prior bottleneck with no external reference model.
- **Code:** a second-stage option once a learned-judge term exists.
- **In CRRGN:** strong candidate for stage S6, untested on VLMs.
- **Caveat:** brand-new, text-only, no replication.

### R16 · DeepSeek-V3.2
- **Ref:** arXiv **2512.02556**; MIT weights, no RL code.
- **Intuition:** four small mismatches between rollout engine and trainer, each of which quietly biases the gradient.
- **Method & architecture:** **unbiased KL** (K3 × π_θ/π_old), **off-policy sequence masking** (drop a sequence when advantage < 0 and mean log-ratio > δ), **Keep Routing** (replay the inference engine's expert choices), **Keep Sampling Mask** (apply the rollout's top-p/top-k mask to π_θ).
- **Numbers:** post-training budget >10% of pretraining; >1,800 agentic environments, 85,000 prompts; no ablations for the four fixes.
- **Code:** the sampling-mask and staleness-mask flags; Keep Routing only for the MoE arms.
- **In CRRGN:** defaults for async/replay (S6), and the MoE ablation's stability fix.
- **Caveat:** descriptive, from a 685B MoE; on one on-policy update per batch the masks may do nothing. Not verified that TRL/verl/vLLM expose sampling masks or routing indices.

### R17 · DeepSeek-R1
- **Ref:** DeepSeek-AI, *Nature* **645**:633–638, 2025; arXiv **2501.12948**.
- **Intuition:** rule-based rewards plus scale produced reasoning without an SFT cold start; and a learned judge in the reward is how you get hacked.
- **Method & architecture:** R1-Zero (GRPO, accuracy + format rewards only, no SFT), then R1 with SFT and two RL stages. The Nature version adds hyper-parameters, cost, a reward-hacking case and a language-consistency ablation.
- **Numbers:** R1-Zero LR 3e-6, KL 0.001, 16 samples/question, 32k→64k length; 147K H800 GPU-hours total (R1-Zero 101K). **Reward hacking:** with a helpful reward model, reward rises while CodeForces falls (Suppl. B.5). Distilled 32B beats Qwen2.5-32B-Zero everywhere.
- **Code:** none (weights only); the three rules below are design, not code.
- **In CRRGN:** three rules — rule-based main reward + an independent hacking monitor; expect any style term to cost accuracy; **distil before RL** (and distil from the RL teacher).
- **Caveat:** ε = 10 and 64k lengths are not settings for short LoRA reports.

### R18 · SFT forgets more than RL
- **Ref:** round-1 note F3.
- **Intuition:** off-policy imitation drags the whole distribution; on-policy updates only move where the data is.
- **Method & architecture:** compare forgetting after SFT and after GRPO at similar target gains; test data regeneration per epoch.
- **Numbers:** Llama-3.1-8B IFEval **−27.8** (SFT) vs **−3.4** (GRPO); Qwen-2.5-7B MMLU −14.6 vs −0.2. Protection comes from **on-policy data**, not the KL term.
- **Code:** the retention suite (S8) and the choice to regenerate SFT data every epoch.
- **In CRRGN:** the retention strategy's foundation.
- **Caveat:** text models only; no report-generation measurement.

### R19 · CFA
- **Ref:** round-1 note F4.
- **Intuition:** protect the weights that matter for held-out skills, measured by a Gauss–Newton approximation to the loss curvature.
- **Method & architecture:** EWC generalised, applied **during RL**; measured by worst-k held-out drop.
- **Numbers:** GRPO on medical VQA cut one held-out benchmark of a 2B VLM by **67.4%** (−36.0% with KL) while the suite average stayed flat; CFA held it to **−0.3%**. Across nine domain×scale cells, worst drop 0.1–9.1% where every baseline lost ≥36% somewhere; ≈**11%** extra time per step.
- **Code:** a penalty added to the RL loss; implement only if the S8 gate fails.
- **In CRRGN:** the retention intervention when any held-out drop exceeds ~10%.
- **Caveat:** unreplicated preprint; the 10% threshold is this project's choice, not the paper's.

### R20 · Forward KL predicts forgetting
- **Ref:** round-1 note F2.
- **Intuition:** if the tuned model's distribution drifts far from the base on new-task inputs, other skills are going too.
- **Method & architecture:** label-free monitor: forward KL between tuned and base policy on the new task's inputs.
- **Numbers:** R² **0.96** on a toy task, **0.71** for LLMs.
- **Code:** free under LoRA (adapter off = the base); log per step.
- **In CRRGN:** the per-step forgetting monitor (S8).
- **Caveat:** a monitor, not a guarantee; weaker for LLMs than toys.

### R21 · StepRS-GRPO
- **Ref:** arXiv **2610.00661** v2, Oct 2026.
- **Intuition:** in a diffusion LM the "state" is the denoising step, so the risk coefficient should vary across steps.
- **Method & architecture:** varies the group-advantage risk coefficient across denoising states; for binary rewards this is a state-dependent rescaling of centred advantages.
- **Numbers:** improves pass@1 and pass@k coverage over centred GRPO with more diversity, across several dLLM backbones.
- **Code:** same trainer, different advantage function.
- **In CRRGN:** not now; relevant only if the decoder arm (K1/K2) becomes the main writer.
- **Caveat:** diffusion LMs only.

### R22 · DeepSeek-V4
- **Ref:** arXiv **2606.19348**, 2026; MIT weights, no training code.
- **Intuition:** train per-domain specialists, then merge them by distilling into one student on the student's own trajectories.
- **Method & architecture:** per-domain specialists (SFT then GRPO), a generative rubric judge where "the actor network natively functions as the GRM", and **multi-teacher on-policy distillation** minimising `Σ_i w_i · KL(π_θ ‖ π_E_i)` on student trajectories.
- **Numbers:** V4-Pro 1.6T total / 49B active; V4-Flash 284B / 13B; >32T pretraining tokens; at 1M context, 27% of V3.2's per-token FLOPs.
- **Code:** the LoRA-specialist merge recipe and the weighted OPD objective (§8.4).
- **In CRRGN:** the 0.8B distillation recipe and merging separately trained LoRA specialists (S7).
- **Caveat:** a model that judges its own output can collude with itself — keep a frozen judge for monitoring.

### R23 · DeepSeek-V4.1-Flash
- **Ref:** arXiv **2609.19969**, Sep 2026; MIT weights.
- **Intuition:** fold each 3×3 pixel neighbourhood into channels — 9× fewer visual tokens for free.
- **Method & architecture:** multimodal MoE (552B, 16B active) with cross-layer KV reuse, FP4 cache, and a **3×3 pixel-unshuffle** before the projector. Documents two async-RL problems: **length bias** (short rollouts finish first, dominate early batches) and **stale tokens** (bound the off-policy ratio, mask stale tokens).
- **Numbers:** global KV cache 890 bytes/token (≈1/4 of V4-Flash); 45T multimodal pretraining tokens.
- **Code:** `x.unfold(2,3,3).unfold(3,3,3).reshape(...)` on the 37×37 grid; ~10 lines.
- **In CRRGN:** the pixel-unshuffle (S1, cheap and 9× fewer visual tokens) and "keep rollouts synchronous" on one GPU (S5).
- **Caveat:** infrastructure description, no ablations; a 9× token cut on chest X-ray is untested — measure per-finding recall, not just RadGraph.

---

## 7.5 D — decoders (3 entries)

### D1 · Qwen3.5 family
- **Ref:** model cards, 2026, Apache-2.0; **no technical report**.
- **Intuition:** a hybrid decoder that keeps a constant-size recurrent state for most layers and full attention for a few gives long-context behaviour at short-context cost.
- **Method & architecture:** **Gated DeltaNet** layers interleaved with gated full-attention; sizes 0.8B / 2B / 4B / 9B dense plus 35B-A3B (Qwen3.6-35B-A3B: 35.95B total, 3B active, 256 experts, 8 routed + 1 shared).
- **Numbers:** 4B card reports MMMU 77.6, SLAKE 76.1, MedXpertQA-MM 42.9 — above Qwen3-VL-30B-A3B (68.8 on SLAKE). **Self-reported.** Dense sizes: 4.66B (4B), 2.27B (2B).
- **Code:** the writer. Feed external visual embeddings through a trained projector; LoRA on linear layers.
- **In CRRGN:** the main writer (S3). Its size is the paper's "small" claim.
- **Caveat:** no technical report; **LoRA and RL tooling for Gated DeltaNet layers was not verified**; feeding RAD-DINO tokens into it is untested — do it in week one, not month three.

### D2 · MedGemma 2 family
- **Ref:** model cards, Dec 2026.
- **Intuition:** medical tuning at 4B, and a 26B MoE as the escalation model.
- **Method & architecture:** medical VLMs on Gemma 4 — **E4B** (8.0B stored / 4.5B effective) and **26B-A4B** (25.2B / 3.8B active), gated weights.
- **Numbers:** the 26B MoE beats its 4B on CheXpert macro-F1, **51.2 vs 48.8**; reports equal-or-better than the original in **68% normal / 49% abnormal**.
- **Code:** escalation path in 4-bit as a separate batched pass (a 4-bit 26B does not co-reside with a 4B writer comfortably).
- **In CRRGN:** the **escalation writer** (S7) and the E4B as a decoder ablation (S5).
- **Caveat:** days old at research time; no report-generation metric on its card.

### D3 · Gemma 4 E4B
- **Ref:** model release, 2026, Apache-2.0.
- **Intuition:** the open route to the MedGemma 2 architecture, to measure what medical tuning actually buys.
- **Method & architecture:** same family, general pretraining.
- **Numbers:** MIMIC top-5 macro-F1 **74.2** vs **86.3** for MedGemma 2 4B — general weights lose ~12 points on chest X-ray classification.
- **Code:** the control arm, not the main model.
- **In CRRGN:** the **"a general model is not a substitute for a tuned one"** control.
- **Caveat:** classification, not generation — the gap may differ for writing.

---

## 7.6 M — MoE and parameter-efficient routing (7 entries)

The honest summary: MoE in the backbone has **one negative** ReXrank entry and no positive one; routed
**adapters** have real retention numbers. So MoE is an ablation about retention, never a headline claim.

### M1 · DeepSeekMoE
- **Ref:** round-1 note D6.
- **Intuition:** many small experts plus one always-on shared expert gives specialisation without losing common knowledge.
- **Method & architecture:** fine-grained routed experts + **shared expert**, loss-free load balancing.
- **Numbers:** DeepSeekMoE 16B matches LLaMA2 7B at about **40%** of the compute.
- **Code:** the routing pattern borrowed for the routed-LoRA ablation (frozen base = shared expert).
- **In CRRGN:** the design pattern for R8 (S6/S8).
- **Caveat:** a pretraining-time design; only the pattern transfers.

### M2 · MedLiT
- **Ref:** *Redefining lightweight vision models for healthcare AI*, PMC13267714, May 2026.
- **Intuition:** at 2M parameters, routing beats scaling for narrow medical vision tasks.
- **Method & architecture:** streamlined MoE with SwiGLU FFNs, grouped-query attention, depth-wise scaling; MAE pretraining on ImageNet + MedMNIST, fine-tuned on 12 MedMNIST 2D subsets.
- **Numbers:** MedLiT-seed best AUC on 4 subsets, second-best on 2, beating models with **10–20×** more parameters; MedLiT-nano matches or beats ResNet-18/AutoML. Increasing **embedding size** helped more than **expert count**.
- **Code:** none directly; a lesson for the adapter width in R8.
- **In CRRGN:** "small models for trivial tasks" and the embedding-vs-experts lesson.
- **Caveat:** MedMNIST-scale; multi-label performance is a stated limitation.

### M3 · MoE-style adapters (LoRAMoE, MixLoRA, HydraLoRA, MoLE)
- **Ref:** round-1 D/F lists.
- **Intuition:** route between LoRA adapters instead of adding experts to the backbone — the only MoE a 24 GB budget allows.
- **Method & architecture:** k adapters of rank r with a learned router; LoRAMoE kept world knowledge as SFT data grew; CoPre-MoE used shared-and-private experts for continual instruction tuning.
- **Numbers:** no RL evidence, no VLM report-generation test.
- **Code:** the design space for R8; superseded by M6's retention number.
- **In CRRGN:** the ablation's design space (S6/S8).
- **Caveat:** SFT-era retention evidence only.

### M4 · MoPET
- **Ref:** arXiv **2607.29462**, Aug 2026.
- **Intuition:** a learned router over a *heterogeneous* pool of PEFT experts (LoRA + BOFT) beats per-domain adapters, without needing modality labels.
- **Method & architecture:** router over LoRA/BOFT experts, dynamic minimum-size sampler for scale imbalance, per-dataset heads for disjoint label spaces.
- **Numbers:** across 12 medical datasets, PEFT beat full end-to-end updates; the mixture beat isolated per-domain adapters on four heterogeneous datasets; auxiliary datasets boosted performance.
- **Code:** the router implementation is adapter-scale, so 24 GB-friendly.
- **In CRRGN:** evidence that a learned router over PEFT experts is trainable at this budget (R8).
- **Caveat:** classification only; no generation, no RL.

### M5 · MoE-ViE
- **Ref:** ECCV 2026.
- **Intuition:** a fine-grained MoE vision encoder can match a bigger dense one at lower latency.
- **Method & architecture:** MoE vision encoder with kernel optimisation and magnitude-aware loss-free balancing.
- **Numbers:** largest model comparable to a SOTA dense encoder **1.7× larger** at **76% of its latency**; beats dense and prior MoE encoders at all scales.
- **Code:** not implementable in this project (pretraining-time).
- **In CRRGN:** the only clean evidence that MoE buys efficiency at matched quality in vision.
- **Caveat:** natural images/video, not radiographs.

### M6 · MedQwen / Sparse Spectral LoRA
- **Ref:** CVPR 2026.
- **Intuition:** initialise each routed expert from a different SVD segment of the pretrained weight, so experts start specialised instead of random.
- **Method & architecture:** non-overlapping SVD segments per routed expert, residual compensation, scaling for stable routing under shift.
- **Numbers:** across **23 medical datasets** (VQA, report generation, radiology classification, hallucination mitigation): approaches full fine-tuning on zero-shot classification with **339× fewer trainable parameters**; sequential forgetting **~5%** where strong baselines degrade **>20–50%**.
- **Code:** the expert initialisation is ~30 lines on top of any LoRA stack.
- **In CRRGN:** the retention mechanism for claim C4 and the routed-experts arm (S8).
- **Caveat:** the forgetting metric is classification-focused; report-generation retention is not separately reported.

### M7 · Generalist vs specialist medical VLMs
- **Ref:** arXiv **2506.17337** v4, Mar 2026; code `ubc-tea/MedVLMBench`.
- **Intuition:** specialists start ahead, but light fine-tuning of a generalist closes the gap and transfers better.
- **Method & architecture:** first systematic paired comparison across imaging domains, in- and out-of-distribution.
- **Numbers:** specialists better off-the-shelf in-distribution, but "lightweight fine-tuning enabled generalist VLMs to match or exceed specialist performance across most ID tasks", with **stronger OOD**; specialists often degraded on transfer.
- **Code:** none; it is the justification for the base-model choice.
- **In CRRGN:** why a tuned Qwen3.5 is defensible over a medical specialist.
- **Caveat:** benchmark coverage, not report generation.

---

## 7.7 C — conformal prediction (8 entries)

The paper's first novelty claim. The distinction that matters: **selection** controls error among certified
cases, **coverage** among all cases, **deferral-conditional coverage** among the cases you refused.

### C1 · Conformal Alignment
- **Ref:** round-1 note G1.
- **Intuition:** train a cheap predictor of "is this output aligned?", set its threshold on calibration data, and certify only while the estimated false discovery rate stays under α.
- **Method & architecture:** conformal **selection** — alignment predictor on `D_design`, threshold on `D_cal`, FDR control among certified outputs.
- **Numbers:** certifies generated MIMIC-CXR reports with realised FDR tight at target; "hundreds of reference data suffice". In the scoping review: EFDR **0.234** at target 0.2, power **0.604** on MIMIC-CXR.
- **Code:** `ReportGate` in `conformal_decision.py` is this construction.
- **In CRRGN:** layer 3, the report gate (S2).
- **Caveat:** the definition of "aligned" decides what the guarantee means (see C8's ρ finding).

### C2 · Cost-aware conformal deferral
- **Ref:** Kwon & Kim, *Scientific Reports* **16**:10016, Feb 2026.
- **Intuition:** the deferral threshold should minimise expected clinical cost, not match a convention like α = 0.05.
- **Method & architecture:** calibrated probabilities, split CP, a **Mondrian variant** for group-conditional coverage, importance weighting for shift, one deferral threshold by expected cost.
- **Numbers:** early sepsis: error on retained cases −**49.6%** in-distribution, −**46.7%** out-of-distribution; 8,401 accesses.
- **Code:** the escalation policy's operating point (S7) — a cost matrix, not a flat α.
- **In CRRGN:** replaces "α = 0.05" with a defensible operating point.
- **Caveat:** single-label binary outcome, not 14 co-occurring findings; the cost matrix needs a clinician.

### C3 · ConfGuide
- **Ref:** arXiv **2604.14980** v2, 2026.
- **Intuition:** give the physician a risk-controlled *set*, then arguments for and against each element.
- **Method & architecture:** finetuning-free: multi-label pathology model → **CRC prediction set with a capped false-negative rate** → a VLM generates arguments for and against each alternative, grounded in the set.
- **Numbers:** preliminary multi-label chest X-ray evaluation; contribution is the pipeline and argument structure, not a metric win.
- **Code:** the "set → option list" bridge; a prompt template plus the CRC set.
- **In CRRGN:** the bridge between layer 1 and the prescription module (S9).
- **Caveat:** preliminary; guidance quality not quantitatively benchmarked.

### C4 · CAP (conformalized abstention policy)
- **Ref:** Tayebati et al., PMLR **v304**, Apr 2026.
- **Intuition:** learn the risk level per instance instead of fixing it globally, then prove the learned policy's coverage is estimable.
- **Method & architecture:** CP + deep RL; the policy chooses point prediction, set prediction or full abstention by downstream utility; introduces **Policy-Calibrated Coverage**; per-sub-claim risk levels for free-form generation.
- **Numbers:** holds **90%** coverage; hallucination-detection AUROC **+22.2%**; selective-generation AUARC **+21.2%**; calibration error **>70%** lower.
- **Code:** a learned operating point on top of static bands (S6/S7); must report Policy-Calibrated Coverage.
- **In CRRGN:** the **closest prior art** for conformal-inside-RL. The difference: CAP learns one risk level per instance; the worst-finding law gives **per-finding** guarantees.
- **Caveat:** the guarantee is conditional on the learned α — hence their metric; any adaptation must report it.

### C5 · StratCP
- **Ref:** Moon et al., medRxiv, Oct 2026 (DOI 10.64898/2026.02.23.26346927).
- **Intuition:** decide per patient whether the model may guide care, and report the error rate *among those you deferred*.
- **Method & architecture:** stratified CP with FDR control, on top of conformal selection plus **selection-conditional CP**; prediction sets with coverage conditional on deferral.
- **Numbers:** retinal imaging, H&E histopathology, longitudinal data; no single headline metric in the excerpt.
- **Code:** the two-arm design and the deferral-conditional metric (S2/S7).
- **In CRRGN:** the two-arm triage gate and the metric the paper **must** report.
- **Caveat:** preprint; single-label disease status per patient.

### C6 · SCoRE
- **Ref:** arXiv **2603.24704**, 2026.
- **Intuition:** "acceptable" is graded and asymmetric, so control a general bounded risk with e-values instead of a misclassification rate.
- **Method & architecture:** selective CP with **e-values** for any bounded, continuous risk; two guarantee types on the risk among trusted cases; doubly robust calibration under covariate shift.
- **Numbers:** general framework; graded asymmetric risks supported.
- **Code:** the report gate when the error is weighted (missed pneumothorax ≠ clumsy sentence) (S2).
- **In CRRGN:** graded risk control, and the second-hospital calibration.
- **Caveat:** needs a risk function clinicians agree with — a study of its own.

### C7 · IntroConformal
- **Ref:** EMNLP 2026 main, `2026.emnlp-main.2585`.
- **Intuition:** the model already contains a factuality signal; extract it instead of training a verifier.
- **Method & architecture:** training-free; **layer-wise semantic stability** + a **verification probability** as conformity scores, CRC on response-level non-factual risk.
- **Numbers:** `S_prob` discriminates factual from non-factual better than CLIP-based verification and generation-time confidence, giving **lower abstention at valid coverage**.
- **Code:** one extra forward pass; feed as a feature to the alignment predictor (S2).
- **In CRRGN:** free features for `ReportGate`'s alignment predictor.
- **Caveat:** response-level, not finding-level.

### C8 · Conformal methods for LLMs: scoping review
- **Ref:** *Phil. Trans. R. Soc. A* **384**(2327):20260061, Aug 2026.
- **Intuition:** one table of which selection method controls what, with worked examples.
- **Method & architecture:** surveys conformalised selection, tabulates FDR-controlling methods, works through selection, deferral and abstention.
- **Numbers:** Conformal Alignment **EFDR 0.214** (mean over 2 LLMs × 2 datasets), **0.234 on MIMIC-CXR**, power 0.890 / 0.604; COIN-CP EFDR 0.224, power 0.844.
- **Code:** none; it is the reference table for choosing a method.
- **In CRRGN:** source of like-for-like FDR numbers (S2), and the ρ = −0.126 finding that CheXbert agreement does not track radiologist admissibility (GREEN does, ρ = 0.700) — quote it in the limitations.
- **Caveat:** a review; the numbers come from the primary papers.

---

## 7.8 P — prescription, decisions and agents (8 entries)

"Prescription" here means **next-step advice** — follow-up imaging, tests, referrals — never medication or
an order. That scope decision is also what keeps the module inside FDA's non-device examples.

### P1 · RadAgent
- **Ref:** arXiv **2604.15231** (v2), 2026.
- **Intuition:** generate a draft, then verify it item by item against a checklist with tools, instead of trusting one pass.
- **Method & architecture:** **14B agent trained with GRPO** orchestrating ten chest-CT tools: calls a 3D VLM (CT-Chat) for a draft, then traverses a clinician-reviewed checklist, verifying and refining.
- **Numbers:** large accuracy gains over CT-Chat on internal and external benchmarks, more robust under adversarial conditions; **37.0%** on a faithfulness metric (unnormalised).
- **Code:** the loop shape for S9: `draft → for item in checklist: verify(item)`.
- **In CRRGN:** the blueprint for "call the generator first, then verify" (research mode only — see the FDA boundary).
- **Caveat:** chest CT, 14B, needs a cluster; this version must run at ≤4B.

### P2 · ACTOR
- **Ref:** EMNLP 2026 main, `2026.emnlp-main.2402`.
- **Intuition:** if every intermediate state is a human-readable image operation, the agent's reasoning is auditable and its reward is checkable.
- **Method & architecture:** agentic CT reasoning where each state maps to a PACS operation; **ActiveCTR-Bench** (7 tasks, 7,112 vision-verified items), **108K** synthesised multi-turn trajectories, 7B model, SFT + GRPO.
- **Numbers:** **73.2%** closed-ended accuracy, **44.2** LLM-J; RL increases measurement intensity; radiologist study **+11.0 LLM-J** and **−33% reading time**.
- **Code:** the trajectory synthesis pipeline is the template for S9 stage 1.
- **In CRRGN:** evidence that synthesised trajectories + GRPO produce **workflow** outcomes, not just scores.
- **Caveat:** CT; the reading-time result is from a small protocol.

### P3 · LA-CDM
- **Ref:** ICLR 2026.
- **Intuition:** learn *how confident to sound*, not just what to say.
- **Method & architecture:** two agents sharing weights — a **hypothesis agent** (SFT for hypotheses, RL for uncertainty awareness) and a **decision agent** (RL for decisions); proves an optimal policy under their reward has **perfectly calibrated confidence expressions**.
- **Numbers:** theoretical calibration result plus clinical decision-making results; numbers not extracted.
- **Code:** the abstention-wording policy for S9; a calibration check on the expressed confidence.
- **In CRRGN:** the strongest precedent for **learning** calibrated confidence language rather than post-hoc calibrating it.
- **Caveat:** no numbers captured; read the tables.

### P4 · MMedAgent-RL
- **Ref:** ICLR 2026.
- **Intuition:** mimic a triage-and-referral workflow (GP → specialist → GP) and train it with curriculum RL.
- **Method & architecture:** multi-agent medical collaboration with **curriculum RL** (easy → medium → hard) and entropy regulation; format and accuracy rewards (0/0.5, 0/1).
- **Numbers:** strong results across several medical VQA datasets; sizes not extracted.
- **Code:** the curriculum schedule and the "noisy conflicting specialist input" robustness test.
- **In CRRGN:** the curriculum for S9, and the workflow shape.
- **Caveat:** VQA, not generation; "specialists" are simulated.

### P5 · GPT-4o for follow-up determination
- **Ref:** *Scientific Reports*, Apr 2026 (`s41598-026-40317-9`).
- **Intuition:** the task can be specified precisely — exact timeframe + modality — and measured against a reference standard.
- **Method & architecture:** zero-shot prompting of GPT-4o on radiology request forms, 100 test cases across four subspecialties; prompt refined over 10 cycles on 4 cases × 5 repeats.
- **Numbers:** 100-case test set; accuracies not in the excerpt read.
- **Code:** the evaluation template (exact modality + timeframe) for S9's non-RL baseline.
- **In CRRGN:** the **evaluation template** and the baseline to beat.
- **Caveat:** small; read the results table before citing a number.

### P6 · Guideline retrieval over ACR Appropriateness Criteria
- **Ref:** round-1 note H7.
- **Intuition:** retrieve the clause, then select the option — retrieval is a solved-enough sub-problem.
- **Method & architecture:** fine-tuned ColBERT-style retriever over ACR Appropriateness Criteria, retrieve-then-select.
- **Numbers:** recall@10 **93.9%**, exact-match clause selection **81%**.
- **Code:** the `lookup_guideline` tool (S9).
- **In CRRGN:** the retriever, and the reason the module must abstain rather than guess: **19% of clause selections are already wrong at the ceiling**.
- **Caveat:** US guideline corpus; other health systems need their own.

### P7 · FDA CDS guidance, January 2026
- **Ref:** US FDA guidance on clinical decision support, Jan 2026; round-1 note H2.
- **Intuition:** a device that analyses an image is a device whatever it outputs; advice from a signed report can be non-device software.
- **Method & architecture:** criteria for non-device CDS; software that **analyses a medical image** fails the first criterion; the non-device examples start from a radiologist's findings.
- **Numbers:** not applicable — a regulatory document.
- **Code:** an assertion in the pipeline: the prescription agent's input is the **signed text**, and Mode I (image access) is research-only and never shown to a clinician.
- **In CRRGN:** decides the architecture of S9 and forbids calling the full pipeline "non-device CDS".
- **Caveat:** US-only, non-binding; EU MDR Rule 11 classification is **UNVERIFIED**.

### P8 · Follow-up recommendation detection
- **Ref:** round-1 note H5.
- **Intuition:** "does this impression already recommend follow-up?" is an easy classifier, so it should not be part of the RL problem.
- **Method & architecture:** attention BiLSTM vs GPT-4 baselines on impressions.
- **Numbers:** BiLSTM **F1 0.979**; GPT-4 **0.969** on 2,000 MIMIC-CXR reports.
- **Code:** sub-task 1 of S9 — a head, not a model.
- **In CRRGN:** the cheapest sub-task, and the argument for decomposing the module.
- **Caveat:** retrieval of those labels is unconfirmed; the task is easier than "which follow-up", which is the hard part.

---

## 7.9 T — test-time compute and verifiers (6 entries)

Free gains that would otherwise be attributed to RL. Every RL result needs an inference-time-selection
baseline beside it, or a reviewer will ask whether best-of-N alone explains the gain.

### T1 · SDR (set-distance rewards)
- **Ref:** *SDR: Set-Distance Rewards for Radiology Report Generation*, arXiv **2606.00440**, 2026.
- **Intuition:** a report is a *set* of sentences, and which one comes first is noise; compare sets, not token sequences.
- **Method & architecture:** split report into sentences, embed with a frozen sentence transformer, use **set-to-set distance** as a continuous, permutation-invariant GRPO reward; Qwen3-VL-2B/4B and Gemma3-4B on two datasets.
- **Numbers:** vs SFT and vs exact-match GRPO: **+6.80% BERTScore, +7.82% RadGraph F1, +4.45% CheXbert F1** relative. Same distance as best-of-N: **+16.4%** BERTScore over random selection, generalising to Mistral-Small, Gemini-2.5-Flash-Lite, GPT-4o-mini. As a streaming signal it prunes candidates mid-generation, cutting tokens **>50%** at preserved quality.
- **Code:** `sdr_reward(gen, ref) = -hausdorff(embed(sents(gen)), embed(sents(ref)))`; no parameters.
- **In CRRGN:** **replaces the token-F1 term** in the reward (S4) and supplies mid-generation pruning as the cheap test-time scaling (S10).
- **Caveat:** distance to a bank of training reports rewards *typicality* as well as correctness — a report can be close to the reference set and wrong the way the corpus is wrong.

### T2 · CCS (clinical consensus selection)
- **Ref:** *CCS: Clinical Consensus Selection for Radiology Report Generation*, arXiv **2605.30131**, 2026.
- **Intuition:** among N candidates, the one most like the others is usually the one that read the image correctly.
- **Method & architecture:** sample a pool, score each candidate by its **mean consensus with the rest of the pool** under a radiology-adapted multimodal embedder (Qwen3-VL-Embed), return the winner; decoder-agnostic, no training.
- **Numbers:** beats single-path decoding and generic best-of-N on three datasets and several radiology MLLMs, clearest on clinical metrics; image-grounded utility is shown to be a selection axis **distinct from textual consensus**.
- **Code:** N generations, N² (or N×summary) embedding comparisons; ~30 lines.
- **In CRRGN:** the selector for the gate's "confident" branch (S2/S7) with no trained verifier.
- **Caveat:** consensus is not correctness — a confidently wrong pool agrees with itself; report selection accuracy against an oracle top-1.

### T3 · Transition-aware best-of-N
- **Ref:** arXiv **2606.28393**, 2026.
- **Intuition:** with a prior study, the thing to score is the *transition*, not the report.
- **Method & architecture:** reports as unordered sentence sets; each (prior, current) pair becomes a **directional vector** from four set-to-set distances (mean shift, novelty residual, directed Hausdorff anchor, cost-weighted optimal transport); candidates scored by cosine to a cached bank of ground-truth transition vectors (min or kNN).
- **Numbers:** beats random selection across a multi-visit AP/PA cohort, three prompts, three generators; **largest relative gains on the Impression** — the section where change is stated.
- **Code:** the transition bank + kNN; no training.
- **In CRRGN:** the selection rule whenever a prior exists (S7), pairing with the prior-aware arm (R2b).
- **Caveat:** MIMIC-specific bank; multi-visit AP/PA cohort only.

### T4 · The oracle best-of-N ceiling
- **Ref:** MSc/FA thesis, University of Stuttgart, 12 Aug 2026.
- **Intuition:** best-of-N is bounded by the verifier, not the generator — so measure the ceiling before investing in either.
- **Method & architecture:** quantifies the **oracle** best-of-N bound on LLaVA-Rad candidate pools under CheXbert clinical efficacy and RadEval, then builds a verifier mapping N candidates to one report.
- **Numbers:** oracle ceiling computed per pool size; the thesis's premise is the reusable part.
- **Code:** trivially reproducible from any candidate pool.
- **In CRRGN:** the number to quote when justifying verifier work over more decoding, and the cheapest baseline (S10).
- **Caveat:** a thesis, not peer-reviewed; LLaVA-Rad pools only.

### T5 · FlexiVe / Solve–Detect–Verify
- **Ref:** ACL 2026 long, `2026.acl-long.2190`.
- **Intuition:** a small generative verifier can judge *partial* work, which is enough to stop overthinking and correct locally.
- **Method & architecture:** generative verifier trained to score partial solutions; a likelihood probe detects completion; verifier gives targeted correction.
- **Numbers:** new open SOTA on **ProcessBench**, beating GenPRM-32B with **~2.3× fewer TFLOPS and 15× less data**; full pipeline **83.3%** on AIME 2024 with far fewer tokens.
- **Code:** justifies a ≤1B verifier for the reward firewall and test-time selection (S4/S7).
- **In CRRGN:** the argument that a **small** verifier is enough — important because a large judge in the reward is a hacking vector.
- **Caveat:** maths; the "completeness probe" has no direct report analogue.

### T6 · SMK-RRG
- **Ref:** Allaberdiev et al., *IET Software*, 2026.
- **Intuition:** if you cannot train, generate several candidates, self-critique, and select with a clinical metric.
- **Method & architecture:** multi-stage candidate generation → LLM self-critique → CheXbert-guided clinical selection, with structured clinical knowledge and pathology-aware visual evidence in the prompt.
- **Numbers:** reported gains in accuracy, interpretability and clinical consistency on public CXR benchmarks.
- **Code:** the prompt-only baseline every RL improvement must beat (S10's R5b).
- **In CRRGN:** the **no-training baseline** in the ladder.
- **Caveat:** no gradients; cost per study is high; numbers not on ReXrank splits.

---

## 7.10 K — diffusion and non-autoregressive decoders (5 entries)

The axis the first three rounds missed entirely, and the one that made the decoder an ablation rather
than an assumption.

### K1 · DRRG
- **Ref:** *DRRG: A Discrete Diffusion Framework for Radiology Report Generation*, arXiv **2608.24105**, 2026.
- **Intuition:** write the report by iteratively denoising a masked token set, so no token is locked in by an earlier mistake.
- **Method & architecture:** iterative **masked-token denoising** with a diffusion LLM; a clinical-entities-aware complementary mask (better coverage of clinically important tokens) and a concept-conditioning module injecting image-derived concepts.
- **Numbers:** MIMIC-CXR **BLEU-4 0.210, CheXpert-F1 0.549, RadGraph-F1 0.281, GREEN 0.360, RaTEScore 0.604** — beating compared methods on most metrics **despite a substantially smaller decoder**. Also on CheXpert Plus.
- **Code:** the arm needs a dLLM backbone; RL on it is R21-shaped and young.
- **In CRRGN:** the evidence that **decoder family is a lever**, so R4 becomes a three-way comparison (dense AR / routed AR / diffusion).
- **Caveat:** GREEN 0.360 but GREEN is precision-degenerate (N3); many denoising steps unless distilled.

### K2 · ECHO
- **Ref:** arXiv **2604.09450**, ECCV 2026; code `github.com/midea-ai/ECHO`.
- **Intuition:** if one step per block is enough, diffusion's latency objection disappears.
- **Method & architecture:** converts a pretrained AR model into a **one-step-per-block** decoder; **Direct Conditional Distillation** builds non-factorised supervision from on-policy teacher trajectories (beats the mean-field bias of token-factorised denoisers); **Response-Asymmetric Diffusion** cuts training FLOPs.
- **Numbers:** **RaTE +64.33%, SemScore +60.58%**, up to **8×** inference speedup, negligible clinical loss; **training FLOPs −72.3%** (~3.61× faster training); bilingual EN/ZH.
- **Code:** block-causal mask + block KV cache; the fused cache is the speed part.
- **In CRRGN:** the **latency answer** if N-sample inference gets expensive: a 4-sample pool at one step per block costs what one AR sample did (S5/S7).
- **Caveat:** headline gains are on RaTE/SemScore, not GREEN; a +64% single-group claim needs replication.

### K3 · SEDRRG
- **Ref:** *Scientific Reports*, 2026 (s41598-026-60948-2).
- **Intuition:** the errors RL fights (early token lock-in, language prior under weak evidence) can also be attacked at the decoder.
- **Method & architecture:** full-sequence denoising conditioned on Swin-V2 global + patch evidence, with **denoising-time global-local gating** and multi-factor structured supervision (medical token/phrase cues, image–text alignment, section organisation).
- **Numbers:** motivated by AR error propagation of entity/negation/anatomy errors and language-prior reliance; the paper's own comparisons.
- **Code:** the gating is a decoder-side mechanism, not a reward.
- **In CRRGN:** related-work support that the same failure modes have a decoder-side fix.
- **Caveat:** limited baselines; no ReXrank comparison.

### K4 · DiffusionGemma-26B for interactive drafting
- **Ref:** arXiv **2607.01436**, 2026.
- **Intuition:** any-order infill means you can rewrite one section without regenerating the report — the drafting affordance a radiologist actually wants.
- **Method & architecture:** LoRA on a **MoE diffusion LM** (26B total / 3.8B active) vs its same-size AR sibling (Gemma-4-26B) under an identical recipe on medical VQA.
- **Numbers:** diffusion matches or exceeds AR on **all** benchmarks (SLAKE 0.700 → **0.863** fine-tuned vs AR 0.817; VQA-RAD 0.649/0.649; VQA-Med 0.666 vs 0.631); decoding **3.5–4.4× faster**; competitive with frontier VLMs.
- **Code:** the interactive drafting mode: mask a section, infill, keep the rest.
- **In CRRGN:** the technical basis for the report tool's **section-level regeneration** (S9 interface), and a data point that MoE + diffusion coexist.
- **Caveat:** VQA, not RRG; scored by an LLM judge (Claude Sonnet 4.6), so verbosity effects are only partly controlled.

### K5 · RoentMod
- **Ref:** *npj Digital Medicine*, 2026 (s41746-026-02497-6).
- **Intuition:** edit one named attribute in the image, keep the patient, and see whether the model's report changes — a shortcut test you can run.
- **Method & architecture:** text-guided CXR editing (Stable Diffusion encoder + CLIP text encoder + RoentGen U-Net) that changes a named attribute while preserving identity; used to test off-target-pathology shortcuts and whether training on edited images removes them.
- **Numbers:** identifies genuine off-target shortcuts and improves interpretation when edited images are added to training.
- **Code:** an offline image-to-image pass; the test is "perturb off-target region ⇒ report unchanged".
- **In CRRGN:** the **shortcut stress test** for the frozen encoder (S1 gate), cheaper and more targeted than a subgroup audit.
- **Caveat:** synthetic edits bring their own artefacts; validate a subset with a radiologist.

---

## 7.11 U — anatomy and grounding (7 entries)

The cheapest known quality lever, and it also decides the notation: keep **absence** sentences.

### U1 · Does grounding improve RRG?
- **Ref:** *Does Grounding Improve Radiology Report Generation? An Empirical Study on PadChest-GR*, PMLR v315, 2026.
- **Intuition:** tell the model where the finding is, and both what it says and where it looks improve — even with noisy boxes.
- **Method & architecture:** ViT encoder + GPT-2 decoder + lightweight bridge; grounding via **boxes of anatomical regions and pathologies**; also defines a region-to-text task.
- **Numbers:** grounding substantially improves BLEU, ROUGE-L, CIDEr, BERTScore, **CheXbert F1 and RadGraph F1**; full-image + grounding-mask is strongest across all six; **partial or noisy grounding still helps**. PadChest-GR: 4,555 studies, 7,037 positive and 3,422 negative finding sentences, each positive linked to reviewed boxes.
- **Code:** an auxiliary head predicting the box for each mentioned finding (S3).
- **In CRRGN:** grounding as an **auxiliary SFT task** (S3), plus the reason to keep absence sentences.
- **Caveat:** PadChest-GR is small and Spanish/English with a GPT-2 decoder; gains may not transfer to a 2–4B writer.

### U2 · CURE
- **Ref:** Messina et al., **CVPR 2026**.
- **Intuition:** rather than hand-tune a task mixture, order the grounded tasks by how well the model currently does them.
- **Method & architecture:** error-aware curriculum over three tasks — phrase grounding, grounded report generation, anatomy-grounded report generation — resampling toward harder examples.
- **Numbers:** **+0.35 IoU** grounding accuracy, **+0.192 CXRFEScore**, **−18.6% hallucination**, **no additional data**; code and weights released.
- **Code:** the SFT schedule: per-task running score → sampling weight (S3).
- **In CRRGN:** the **training schedule** for the SFT phase, and a second hallucination-reduction mechanism to compare against a reward term.
- **Caveat:** CXRFEScore is not a standard metric; −18.6% is on their own hallucination definition.

### U3 · AnatomiX
- **Ref:** arXiv **2601.03191**, 2026.
- **Intuition:** identify the anatomy first, then describe it; grounding should be an explicit intermediate, not an attention side-effect.
- **Method & architecture:** two-stage — identify anatomical structures and extract features, then hand them to an LLM for phrase grounding, report generation, VQA; multitask across VinDr-Instruct, MS-CXR, an anatomy-grounding set and MIMIC-CXR.
- **Numbers:** argues existing grounding fails to establish *true anatomical correspondence*; evaluates grounded diagnosis, grounded captioning, anatomy grounding and full report generation.
- **Code:** an anatomy-detection stage before the projector (S1/S3).
- **In CRRGN:** support for anatomy as an explicit intermediate.
- **Caveat:** no RL; parameter count and ReXrank numbers not established.

### U4 · H²-MRG
- **Ref:** EMNLP 2026 findings, `2026.findings-emnlp.2374`.
- **Intuition:** findings co-occur through anatomy; model the graph, and the false-negative problem in contrastive sampling becomes visible.
- **Method & architecture:** heterogeneous graph over anatomical and disease nodes with an **H²-GAT** (spatial, diagnostic, co-occurrence relations); anatomy-level contrastive sampling to fix CLIP-style false negatives at patch–sentence level.
- **Numbers:** SOTA on NLG and CE metrics on MIMIC-CXR and IU-Xray.
- **Code:** the co-occurrence graph is also the natural clustering prior for rare findings (S2).
- **In CRRGN:** a graph view of the clustered conformal bands; finding co-occurrence is a *model*, not just a grouping.
- **Caveat:** needs an external anatomy detector; graph rebuilt per dataset.

### U5 · MMRad-22K
- **Ref:** EMNLP 2026 findings, `2026.findings-emnlp.1618`.
- **Intuition:** before designing a module, test which *format* of evidence actually helps.
- **Method & architecture:** 22K studies with intermediate evidence; a pilot oracle-trace analysis gives the same region as image crop / text observation / text + bbox / both.
- **Numbers:** the comparison is the contribution — intermediate supervision helps, but formats are not interchangeable.
- **Code:** feed **text + bbox**; do not design a new module (S3).
- **In CRRGN:** settles an open design question cheaply.
- **Caveat:** pilot-scale oracle analysis; the oracle trace is unavailable at inference.

### U6 · RadSCR
- **Ref:** Yan et al., **ICLR 2026**.
- **Intuition:** a finding should not be reported unless it can be grounded — verify the region, not the tokens.
- **Method & architecture:** visual proposals for hypothesised abnormalities, **self-critique** so only groundable findings are reported, then retrieve to generate.
- **Numbers:** outperforms SOTA RRG on clinical accuracy and localisation reliability.
- **Code:** a region check before emission; a structural guarantee where the conformal gate is statistical.
- **In CRRGN:** the region-level alternative to the token-level reward firewall (S4/S5).
- **Caveat:** cascading detector errors; no coverage claim.

### U7 · TRACE
- **Ref:** Springer LNCS, 2026; code `github.com/UTSA-VIRLab/TRACE`.
- **Intuition:** change detection is not a bolt-on; it emerges only when temporal comparison and spatial grounding are learned together.
- **Method & architecture:** first model to jointly do temporal comparison, change classification (worsened/improved/stable) and per-finding localisation, given prior + current.
- **Numbers:** **>90%** grounding accuracy; ablation shows change detection arises **only** when temporal comparison and grounding are trained jointly — neither alone enables it.
- **Code:** a change head trained with boxes, not without (S1/S7).
- **In CRRGN:** the strongest argument to pair the prior branch with grounding (**R2b**), and a warning that a change head without boxes may be inert.
- **Caveat:** small cohort; "emergent" is one ablation.

---

## 7.12 L — longitudinal, retrieval and agents (6 entries)

### L1 · CXRMate-2 — the closest published competitor
- **Ref:** arXiv **2604.18967**, 2026.
- **Intuition:** make the visual+textual+temporal context small enough that GRPO is tractable, and reward semantic alignment with the radiologist's report.
- **Method & architecture:** structured multimodal **temporal embeddings** + high-resolution visual feature compression, so GRPO fits; reward = semantic alignment with the report.
- **Numbers:** MIMIC-CXR **+11.2% GREEN, +24.4% RadGraph-XL** vs MedGemma 1.5 (4B); gains also on CheXpert Plus and ReXgradient; **blinded, randomised retrospective evaluation** against radiologist reporting.
- **Code:** the compression stack is the reusable part; the reward is replaceable by §8.2's composite.
- **In CRRGN:** **the paper this one must be positioned against.** It already combines a small model + priors + GRPO — three quarters of the story. What remains: the conformal gate with a stated budget, the reward firewall, and the isolation ablation. The related-work section must say this plainly and §12's ladder must benchmark against it.
- **Caveat:** its reward is semantic alignment only — no calibrated error rate, no abstention; the radiologist evaluation is qualitative.

### L2 · CPVB-RG
- **Ref:** arXiv **2610.28289**, 2026.
- **Intuition:** compress the prior into a visual bridge and attend to *progression*, and an 82M decoder can compete with 7B models.
- **Method & architecture:** Cross-Prior Visual Bridge with Progression-Guided Focus Attention (contrast progression-difference vs shared-spatial attention) plus two cross-attention units linking longitudinal evidence to clinical semantics.
- **Numbers (F1RadGraph / VLScore):** CPVB-RG **0.2847 / 0.6692** at **82M** decoder vs PriorRG 0.2757/0.6110 (82M), CheXagent 0.2530/0.6724 (2.7B), UniRG-CXR 0.3040/0.6747 (8B), MAIRA-2 0.2647/0.6508 (7B).
- **Code:** the progression-attention block; small enough to implement.
- **In CRRGN:** external support for the "prior-aware small model" claim at ~1% of the parameters.
- **Caveat:** 82M is the *decoder*, not the total; RadGraph-favouring architectures look better on RadGraph.

### L3 · STRIVE
- **Ref:** arXiv **2608.24237**, 2026.
- **Intuition:** decompose longitudinal reporting into specialised steps, and treat progression as **ordered**, so a missed change and a reversal are not scored the same.
- **Method & architecture:** specialised agents (diagnosis, attribute estimation, temporal comparison, language generation) with integrated verification; progression as ordered states.
- **Numbers:** argues joint implicit modelling causes task interference and destroys evidence traceability; ordering-aware labels fix the "missed change = reversal" error.
- **Code:** ordinal change labels (worse/stable/better) instead of binary (S7).
- **In CRRGN:** two changes — **ordinal** change labels, explicit task decomposition.
- **Caveat:** multi-agent cost; no conformal or calibrated component.

### L4 · STAR3
- **Ref:** arXiv **2607.02024**, 2026.
- **Intuition:** retrieve the sentence conditioned on the indication *and* the change since the prior — not just on the image.
- **Method & architecture:** object detector finds anatomical regions; retrieves report sentences conditioned on clinical indication and prior→current change.
- **Numbers:** beats current retrieval-based methods on retrieval, NLP and clinical metrics on MIMIC-CXR.
- **Code:** the retrieval baseline that must be in the ladder (S10, R5b).
- **In CRRGN:** the **retrieval baseline** — if retrieval alone matches generation, the RL is not paying for itself.
- **Caveat:** MIMIC only.

### L5 · RAG in radiology: a scoping review
- **Ref:** *J Imaging Informatics in Medicine*, 2026.
- **Intuition:** RAG is the standard hallucination mitigation, and nobody has bounded its error.
- **Method & architecture:** systematic search (PubMed, Embase, Scopus, IEEE Xplore, arXiv) → 45 radiology RAG studies; most on report generation and QA; dense retrieval predominates.
- **Numbers:** 45 studies; **no study provides a coverage or error-rate guarantee**.
- **Code:** none; it is the gap statement.
- **In CRRGN:** the citation for "RAG is standard" and for **the gap the conformal gate fills** (C1–C8 / S2).
- **Caveat:** scoping review, no pooled effects.

### L6 · Agentic QA, a deployed number
- **Ref:** *Frontiers in Radiology*, 2026; plus a Springer multimodal multi-agent framework, 2026.
- **Intuition:** run the boring checks (section consistency, gender–anatomy conflicts, undocumented critical findings) on real reports, and measure the flag rate.
- **Method & architecture:** locally deployed multi-agent system structuring reports into anatomical sections and flagging Findings↔Impression mismatches; 638 CT reports from 15 radiologists.
- **Numbers:** 22,270 sentences structured; **90 reports (14.1%) flagged**, mostly section mismatches (12.5%); on a 45-report enriched subset, both radiologists agreed 31 (69%) correctly restructured, 3 (7%) incorrect, 11 (24%) disagreed.
- **Code:** the audit agent for S9's output and for the paper's audit trail.
- **In CRRGN:** deployment evidence that section-consistency checking catches ~12% of reports; and the **69% agreement** to expect from any human quality label.
- **Caveat:** CT; 69% agreement is a warning about label noise.

---

## 7.13 J — the RL frontier beyond GRPO variants (11 entries)

### J1 · RS-GRPO
- **Ref:** *Risk-Sensitive RL for Alleviating Exploration Collapse*, **ICLR 2026**.
- **Intuition:** from a sharply peaked policy, mean-reward RL collapses further into the peak; interpolating toward the maximum escapes it.
- **Method & architecture:** replaces the mean-reward advantage with an objective interpolating between **mean and maximum** reward; a drop-in advantage change.
- **Numbers:** improves pass@k on six maths benchmarks across five–six LLMs while maintaining or improving pass@1; the motivating figure shows standard RL collapsing further from a peaked suboptimal policy while risk-sensitive RL converges.
- **Code:** `adv = (1-λ)*mean_adv + λ*max_adv` (and the CVaR mirror for the safety tail).
- **In CRRGN:** **directly targets collapse-to-normal** on a corpus that is mostly normal (R3b). The risk-*averse* mirror (minimum or CVaR over the 7 terms) optimises the worst term instead of the average — what clinical safety wants. Two-sided risk control, cheap, not done in RRG.
- **Caveat:** maths only; pass@k has no free-text analogue — use distinct-finding coverage at k.

### J2 · DEPO
- **Ref:** Tang et al., **ICLR 2026**.
- **Intuition:** most samples teach nothing; pick the 20% that does.
- **Method & architecture:** data-efficient policy optimisation with coordinated offline + online selection for RLVR.
- **Numbers:** with **20% of the data** matches full-dataset training; beats Random and LearnAlign at every ratio.
- **Code:** a sampler in front of the trainer.
- **In CRRGN:** the budget saver for one GPU (S5): select a subset per round instead of a full epoch.
- **Caveat:** the selection signal is built for binary rewards; rebuild it from per-term variance for a 7-term composite.

### J3 · MRACL
- **Ref:** **AAAI 2026**.
- **Intuition:** profile each sample's reward profile offline, then prioritise by *which dimension* the model fails.
- **Method & architecture:** multi-dimensional reward space, samples prioritised by capability distance, optimisation direction and history; algorithm-agnostic; re-estimated each iteration.
- **Numbers:** **1.62×** faster convergence than the best curriculum method, **2.55×** faster than none; better win rate and rule-based score.
- **Code:** the per-dimension sampler (S5/S6).
- **In CRRGN:** exactly the multi-objective case of the 7-term reward.
- **Caveat:** alignment tasks; profiling cost grows with sample count.

### J4 · PAC (progress-augmented curriculum)
- **Ref:** EMNLP 2026 main, `2026.emnlp-main.1127`.
- **Intuition:** allocate rollout budget by measured *learnability*, not by update size — big updates can be ineffective.
- **Method & architecture:** task-level curriculum combining advantage-derived learnability with recent reward gains, allocated by a Bayesian Thompson-sampling controller during GRPO.
- **Numbers:** matches validation scores with **fewer rollout steps**; higher final averages than random and advantage-only curricula; key insight: update magnitude alone misallocates budget.
- **Code:** the task-mixing controller for report vs prescription vs consistency (S5/S9).
- **In CRRGN:** the controller for splitting a fixed rollout budget across sub-tasks.
- **Caveat:** needs several tasks; two may be too few.

### J5 · HiPER
- **Ref:** PMLR **v306**, 2026.
- **Intuition:** plan subgoals, execute them, and use two timescales of advantage.
- **Method & architecture:** joint high-level subgoal planning + low-level execution with **Hierarchical Advantage Estimation** and explicit subgoal-switch decisions.
- **Numbers:** reduces variance vs flat advantage estimation; improves long-horizon sparse-reward agent benchmarks.
- **Code:** the agent's rollout structure (S9): subgoals = identify finding → retrieve clause → choose option → interval or abstain.
- **In CRRGN:** the prescription agent's hierarchy.
- **Caveat:** agent benchmarks, not radiology; subgoal labels are manual.

### J6 · STEP-HRL
- **Ref:** ACL 2026 long, `2026.acl-long.318`.
- **Intuition:** when a rollout needs a clinician to score it, learn offline from logged decisions at the step level instead.
- **Method & architecture:** behaviour cloning on demonstrations, then **step-level offline RL**, with a local progress module so the policy conditions on single-step transitions; high/low-level policies share a backbone with separate value heads.
- **Numbers:** improves performance and generalisation on ScienceWorld and ALFWorld.
- **Code:** offline RL for S9.
- **In CRRGN:** the fallback when the prescription reward needs human scoring.
- **Caveat:** needs demonstrations; offline RL is prone to shift on unseen findings.

### J7 · TOOL-CURE
- **Ref:** **WSDM 2026**, DOI 10.1145/3773966.3777952.
- **Intuition:** if a sample's reward signal is dirty, mask it rather than let it push the policy.
- **Method & architecture:** proficiency-scaled curriculum plus **Online Policy Guarding via Sample Screening**, which assesses rollout quality and masks dirty samples before they produce gradients.
- **Numbers:** addresses GRPO instability from conflicting reward signals and weak signals.
- **Code:** the sample-screening mask (S4/S5).
- **In CRRGN:** the mechanism for **reward noise** — when CheXbert and the report disagree, mask, don't average.
- **Caveat:** tool selection; "dirty" is task-specific.

### J8 · Two maps of the field
- **Ref:** ACL 2026 long, `2026.acl-long.1045`; arXiv **2606.21943**, 2026.
- **Intuition:** one taxonomy of data pruning, curriculum and exploration; one map from MDP construction to learning.
- **Method & architecture:** surveys of RL for LLMs under data scarcity, and of modularised RL; curriculum table (E2H, Re-Schedule, DARS, R³, MARGE, FR3E, DELTA-Code, SRL).
- **Numbers:** — (taxonomies).
- **Code:** pick **one** curriculum mechanism (J3 or J4) and one starting-state trick, not five.
- **In CRRGN:** cite instead of re-deriving; also evidence that the "RL for RRG" slot is nearly empty in both surveys — the gap this paper fills.
- **Caveat:** surveys.

### J9 · RadHiera
- **Ref:** arXiv **2511.10065**.
- **Intuition:** not all errors cost the same — weight a missed pneumothorax above a clumsy phrase, and enforce Findings ⊂ Impression as a set constraint.
- **Method & architecture:** base reward (linguistic + medical factuality), **severity-aware Impression reward**, **cross-section consistency** via expert-model label sets with subset constraints and hallucination penalties.
- **Numbers:** improves diagnostic accuracy and inter-section consistency on three public CXR benchmarks; transfers to ultrasound.
- **Code:** severity weights per finding + the subset constraint (S4).
- **In CRRGN:** two upgrades — **severity weights** (this project currently weights all findings equally) and Findings ⊂ Impression as a **hard set constraint** rather than a soft term.
- **Caveat:** severity weights are hand-set and unaudited; "critical" differs by guideline.

### J10 · Self-consistent RL (Findings↔Diagnosis)
- **Ref:** arXiv **2601.03321**, 2026.
- **Intuition:** the narrative and the conclusion must agree; label both and reward their agreement.
- **Method & architecture:** five-term composite; core term is a **Self-Check Clinical F1** between CheXbert labels of the generated narrative and of the generated conclusion.
- **Numbers:** improved clinical accuracy and format compliance; motivated by SFT failing to bind text to evidence and by existing RL being costly or weakly exploring.
- **Code:** one extra labeler pass per rollout (S4).
- **In CRRGN:** independent evidence that findings↔impression consistency is trainable; a direct baseline for the consistency term.
- **Caveat:** a label-level check, so it inherits CheXbert's blind spots; the five weights are ad hoc.

### J11 · Precision–recall control at inference
- **Ref:** arXiv **2606.21447**, 2026.
- **Intuition:** a deployed system needs a knob, not a retrain: one scalar that shifts precision against recall at inference.
- **Method & architecture:** continuous control parameter adjusting the precision/recall balance without retraining or changing decoding; clinical reward supervises presence and absence.
- **Numbers:** one model serves multiple operating points; improved clinical efficacy over language-only optimisation.
- **Code:** condition the prompt/head on the scalar; sweep it in evaluation (S10).
- **In CRRGN:** **replaces the preference-vector idea** — and composes with the conformal threshold: the knob sets the target, the gate certifies it.
- **Caveat:** P/R control is not a guarantee; the realised error still needs calibration.

---

## 7.14 Q — efficiency (5 entries)

The cost story should lead with token pruning, not MoE: it is cheaper, better evidenced, and does not need
a new architecture.

### Q1 · MedPruner
- **Ref:** arXiv **2603.11625**, 2026.
- **Intuition:** most 3D medical tokens are redundant; two-stage pruning keeps the informative ones with no training.
- **Method & architecture:** inter-slice anchor filtering, then dynamic information-nucleus selection by cumulative attention.
- **Numbers:** MedGemma-1.5 keeps or exceeds its performance with **<5% of visual tokens** across three 3D benchmarks and three medical VLMs.
- **Code:** training-free, model-agnostic; adapt the selector to the 37×37 CXR grid (S1).
- **In CRRGN:** cut the visual-token bill **before** adding parameters.
- **Caveat:** 3D volumes are far more redundant than one CXR — expect smaller savings in 2D.

### Q2 · MedSTP
- **Ref:** arXiv **2610.22751**, 2026.
- **Intuition:** keep the subspace that carries the signal and protect boundary/texture tokens with a transition prior.
- **Method & architecture:** per-token spectral support in PCA space, compact subspace kept, bounded token-grid transition prior.
- **Numbers:** at **10% retention**, prefill **34.58 → 21.43 ms (38.0%, 1.61×)**; peak incremental GPU memory **84.06 → 42.43 MiB (−49.5%)**; end-to-end **80.09 → 74.70 ms**.
- **Code:** the prior is a small mask; training-free.
- **In CRRGN:** concrete numbers for the efficiency table, and the warning that prefill savings ≠ end-to-end latency (only 6.7% here).
- **Caveat:** VQA.

### Q3 · RLSelector
- **Ref:** *Knowledge-Based Systems*, 2026.
- **Intuition:** use the same policy-gradient machinery to select tokens, with the model's own loss as the reward — efficiency trained by RL.
- **Method & architecture:** one-step fixed-budget discrete selection (scorer + hard Gumbel-Top-k) optimised by a policy-gradient surrogate with autoregressive loss as feedback; deterministic top-k at inference.
- **Numbers:** at the most aggressive compression, **+4.5 / +5.4 points** average normalised performance over LLaVA-1.5-7B and Qwen2.5-VL-7B; **−48.3%** time-to-first-token.
- **Code:** a small scorer, backbone frozen — a second, orthogonal use of the RL machinery.
- **In CRRGN:** the efficiency section's novel framing: the tool that fixes the report also pays for itself in tokens.
- **Caveat:** general domain; retrain if the backbone changes.

### Q4 · Adaptive token-reduction vs early-exit
- **Ref:** PMLR v315, 2026.
- **Intuition:** per input, decide whether to prune tokens or exit early — most studies pick one.
- **Method & architecture:** profiles spatial redundancy (Jensen–Shannon divergence) and intermediate confidence; a light predictor chooses per input.
- **Numbers:** **71.4%** average FLOPs reduction at 0.1 pp accuracy loss, beating either strategy alone (EE-only 55.9%, TR-only 57.7%); on PathMNIST +1.3 pp accuracy at 77.2% less compute.
- **Code:** a per-study inference router (S7) — normal studies need less compute, which is this task's distribution.
- **In CRRGN:** a second router beside the conformal triage gate.
- **Caveat:** classification, not generation.

### Q5 · VisionTrim / MedARC
- **Ref:** **ICLR 2026** (VisionTrim); arXiv **2607.26554** (MedARC), 2026.
- **Intuition:** let the *text query* decide which regions survive, and merge redundant tokens instead of dropping them.
- **Method & architecture:** VisionTrim pairs dominant-token selection with text-guided complement merging; MedARC fuses encoder self-attention, token–text similarity and deviation from the volume centre, then merges.
- **Numbers:** both preserve or improve diagnostic performance while cutting token overhead; MedARC's multi-cue cost is outweighed by savings.
- **Code:** text-guided selection composes with the finding queries (S1).
- **In CRRGN:** the query should choose the regions — a natural companion to grounded generation (U1).
- **Caveat:** marginal savings on 2D CXR.

---

## 7.15 N — evaluation, and the hallucination reality check (7 entries)

### N1 · HalluCXR
- **Ref:** arXiv **2605.20469**, 2026.
- **Intuition:** hallucinations are not uniform — normal radiographs attract the worst ones, and length alone predicts risk.
- **Method & architecture:** 856 stratified MIMIC-CXR radiographs × 3 query types × 6 architecturally diverse VLMs = **15,408 evaluations**; an **eight-category hallucination taxonomy with clinical severity ratings**; two-layer detection validated against 250 human annotations.
- **Numbers:** auto-detection **F1 0.959**, LLM judge **F1 0.907**. **61.9–82.3% of outputs contain a hallucination**, clinically dangerous in **up to 80.2%**. Three patterns: (1) **normal radiographs attract the most severe hallucinations**; (2) common findings **over-fabricated**, rare findings **under-detected**; (3) **response length alone predicts hallucination risk, AUC up to 0.908**.
- **Code:** the length-matched reporting script and the per-severity hallucination scorer have to be built (S10).
- **In CRRGN:** **the paper that changes the evaluation plan.** (a) report per-severity hallucination, not only GREEN; (b) length is a **reported covariate**, every headline metric at matched length; (c) the **normal cohort is the highest-risk stratum** and must be audited separately — the opposite of the usual "we only checked abnormals" audit.
- **Caveat:** 6 models, MIMIC only; "hallucination" is defined by the taxonomy, not by outcome.

### N2 · RadEval
- **Ref:** EMNLP 2025 system demos, `2025.emnlp-demos.40`; code `github.com/jbdel/RadEval`.
- **Intuition:** one interface over the metric zoo, so every table regenerates.
- **Method & architecture:** BLEU/ROUGE, BERTScore, **F1CheXbert, F1RadGraph, RaTEScore, SRR-BERT, TemporalEntityF1**, LLM judge **GREEN**; released RadEvalModernBERT weights.
- **Numbers:** — (a framework).
- **Code:** the M0 harness (S0).
- **In CRRGN:** every number in the paper comes from this, per protocol, with the labeler versions pinned.
- **Caveat:** a wrapper; labeler version drift changes numbers.

### N3 · GREEN is precision-degenerate; CRIMSON is balanced
- **Ref:** EMNLP 2026 findings, `2026.findings-emnlp.1788`; ReEvalMed benchmark.
- **Intuition:** a single scalar hides whether a model is good at *detecting* or at *reasoning*; decompose it and look at the gap.
- **Method & architecture:** decomposes nine metrics into **detection (D)** and **reasoning (R)** accuracy and their maximin gap.
- **Numbers:** NLP metrics symmetric (BLEU 19.0/19.0, gap 0.0); **CheXbert 47.0/49.0** (gap 2.0); **GREEN 53.5/41.5 (gap 12.0)**; **RadFact 80.0/56.0 (gap 24.0)**; FineRadScore 86.5/68.5 (gap 18.0); **CRIMSON 75.0/80.5 (gap 5.5)**.
- **Code:** report both, plus the gap, in every table (S10).
- **In CRRGN:** **quote CRIMSON beside GREEN** and always state the D/R split.
- **Caveat:** LLM judges are version-sensitive; measured on ReEvalMed, not on this test split.

### N4 · What a deployed system achieves
- **Ref:** *European Radiology*, 2026 (s00330-026-12648-8).
- **Intuition:** in the emergency department, a vendor system was *more* acceptable than radiologists on some measures — a result that needs careful reading.
- **Method & architecture:** 478 ED patients, 1,434 replies; several medical VLMs vs radiologist reports on RADPEER, acceptability, hallucination, clarity.
- **Numbers:** AIRead RADPEER 3b **5.3% (76/1434)** vs radiologists **13.9% (200/1434)**, p<0.001; acceptability **84.5% vs 74.3%**; hallucination **0.3% vs 0.1%** (p=0.21). Other VLMs: disagreement 16.8–43.0%, acceptability 41.1–71.4%, hallucinations 5.4–17.4%.
- **Code:** none; framing.
- **In CRRGN:** the intro's real-world anchor and the source of "finding-level sensitivity varies substantially", which motivates per-finding control.
- **Caveat:** one vendor, one centre, enriched case mix; its 0.3% sits in tension with N1's 61.9–82.3% — **different definitions, never quoted together without saying so**.

### N5 · The evidence base is weak, and false negatives are slightly worse
- **Ref:** *JMIR*, 2026 (e97007).
- **Intuition:** 101 studies, none at low risk of bias; the honest motivation is parity with slightly worse misses.
- **Method & architecture:** systematic review; outcomes = clinically significant error, omission, commission, reporting time, edit burden, acceptance, blinded preference; GRADE-informed certainty.
- **Numbers:** **no study at low risk of bias** (15 moderate, 72 high, 14 serious); CXR largest group (36 studies). Acceptance **70.5% (6047/8580) vs 73.3%**; **false-negative findings 18.5% vs 17.8%**; AI equal or preferred in 233/300 (77.7%) and 170/303 (56.1%); brain MRI reading time 61→53 s; impression drafting *increased* editing time. Meta-analysis impossible.
- **Code:** none.
- **In CRRGN:** the honest opening sentence of the paper, and a stronger motivation than "reduce workload".
- **Caveat:** heterogeneous outcomes; no pooled estimate exists.

### N6 · CT-FineBench
- **Ref:** ACL 2026 long, `2026.acl-long.2038`.
- **Intuition:** aggregate metrics hide diagnostic failure; a fine-grained fidelity benchmark reorders systems.
- **Method & architecture:** fine-grained diagnostic-fidelity benchmark for CT reports, alongside BLEU-2, ROUGE-L, BERTScore, RadGraph, RaTEScore, GREEN.
- **Numbers:** on CT-RATE, RadFM 4.4 vs CT-RATE-pos 74.5 on CT-FineBench, while BERTScore differs by only 9 points (80.6 vs 89.5).
- **Code:** none; it is the citation for the gap argument.
- **In CRRGN:** the citation for "aggregate metrics hide diagnostic failure", the same argument as per-finding guarantees.
- **Caveat:** CT; not comparable with CXR tables.

### N7 · RadCoT
- **Ref:** *European Radiology Experimental*, 2026.
- **Intuition:** a structured six-step prompt finds report errors better than a flat one, and open models are close enough to run on-premises.
- **Method & architecture:** six-step CoT for error detection; 1,170 clinician-validated errors from 900 reports plus 300 controls, balanced across radiography, US, CT, MRI; seven LLMs.
- **Numbers:** structured prompting improves detection of interpretation and **section-consistency** errors across all seven models; open-source models approach commercial performance.
- **Code:** the audit agent's prompt (S9).
- **In CRRGN:** the prompting baseline for the audit agent, and evidence section-consistency errors are a real family (matching L6's 12.5%).
- **Caveat:** detection, not generation; no calibration.

---

## 7.16 Checked but not kept (X1–X25)

Recorded so the same search is not repeated. "Not kept" means not in the design, not "bad".

| ID | Paper | Why not kept |
|---|---|---|
| X1 | LUFFY (NeurIPS 2025) | mixed-policy GRPO with off-policy traces; maths, needs a stronger teacher. EditGRPO (S1) is its report descendant |
| X2 | CHORD | SFT as auxiliary loss inside RL; beaten by AdaOPD (0.913 vs 0.931) on report distillation |
| X3 | HPT | unified policy-gradient view; tested inside GRASP as "HPT switch" (68.7 ID, best OOD-all 29.8) |
| X4 | SRFT | single-stage SFT+RL with entropy weights; maths with long traces only |
| X5 | UFT | unifies SFT and RFT with a sample-complexity proof; no numbers extracted |
| X6 | Prefix-RFT | RL from demonstration prefixes; maths only |
| X7 | PSFT | PPO-style clipped SFT; text maths only. Fallback if ASFT's KL is unstable |
| X8 | TailSFT | drops already-fitted sequences; 7B maths/code only |
| X9 | Quagmires in SFT–RL post-training | high SFT scores do not predict post-RL gains — used for checkpoint selection |
| X10 | The Synergy Dilemma | two-stage, interleaved and merged all fail to add both benefits; a warning against assuming hybrids add |
| X11 | s1 / LIMO | ~1k curated examples elicit existing reasoning; curation lesson only |
| X12 | Critique fine-tuning | needs GPT-4o critiques; judge design out of scope |
| X13 | RAFT / rejection-sampling FT | competitive with GRPO; the cheap baseline (iterative SFT) |
| X14 | Online iterative self-alignment for RRG (ACL 2025) | self-generated data + multi-objective preference optimisation; covered by S1/W15 |
| X15 | MInTRL / CBPO | sparse judge interventions / one regression loss; no numbers extracted |
| X16 | DeepSeek-OCR, OCR 2 | text-to-vision compression; no chest X-ray reading-order analogue. R23's pixel-unshuffle is simpler |
| X17 | DeepSeek mHC, Engram, NSA/DSA/CSA | pretraining-time modules; cannot be added through LoRA |
| X18 | DeepSeek DSpark | serving speed only; drafters target Qwen3 |
| X19 | DeepSeek-Prover-V2 | formal proofs |
| X20 | Janus-Pro | unified understanding+generation; not report generation |
| X21 | AMFT | arXiv comment says withdrawn during a misconduct investigation. **Do not cite** |
| X22 | CLM / SCOPE-Gen | conformal sets of whole reports: on MIMIC-CXR, 9.59–9.91 of 10 candidates for 0.70 coverage, failed to calibrate in 45–52% of random splits |
| X23 | CONRep | closest applied two-level system, but reports group differences rather than a controlled error rate |
| X24 | MoERad | the only MoE on ReXrank: 0.726, below a 0.2B dense model — the negative evidence behind the MoE hypothesis |
| X25 | Interp-Q | rare-class knob; baseline for the clustered bands |

---

# Part III — code, ablations, evaluation, threats

Everything here is a sketch you can paste and finish. The only module already **implemented and tested** is
`code/conformal_decision.py` (17 tests). The rest is scaffolding for stages S3–S7: it shows the exact
mechanic each paper contributes, at the place it plugs in.

## 8. Code

### 8.1 The SFT loss: ASFT with an EAFT gate (S2, S3, S8)

```python
import torch
import torch.nn.functional as F

def asft_eaft_loss(logits, labels, ref_logits=None, beta_kl=0.1, use_eaft=True):
    """Anchored SFT (DFT weights + KL to the adapter-off model) with an entropy gate.

    logits, ref_logits: (B, T, V); labels: (B, T) with -100 at padding.
    ref_logits comes from the same model with the adapter disabled (base policy).
    """
    B, T, V = logits.shape
    logp = F.log_softmax(logits.float(), dim=-1)
    p = logp.exp()
    nll = -logp.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)   # (B,T)
    p_tok = p.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)     # (B,T)

    # DFT weight: up-weight tokens the model finds unlikely; stop-grad
    w = p_tok.detach()

    loss = w * nll

    # EAFT gate: damp tokens where the model is confident (low entropy) but wrong.
    # Normalised entropy -> sigmoid; low entropy + high loss gets down-weighted.
    h = -(p * logp).sum(-1).detach()                       # (B,T)
    h_norm = (h - h.mean()) / (h.std() + 1e-6)
    if use_eaft:
        loss = loss * torch.sigmoid(h_norm)

    # sample weighting by supervisable token count (DAPO-style token-level mean)
    mask = labels.ne(-100)
    loss = (loss * mask).sum() / mask.sum().clamp(min=1)

    # KL anchor to the adapter-off model, on the observed tokens only
    if ref_logits is not None and beta_kl > 0:
        ref_logp = F.log_softmax(ref_logits.float(), dim=-1)
        kl = (p * (logp - ref_logp)).sum(-1)
        loss = loss + beta_kl * (kl * mask).sum() / mask.sum().clamp(min=1)
    return loss
```

**Stage S3 procedure, in order:** align the projector with plain NLL → measure `p̄` on 500 held-out
reports → choose NLL / ASFT → train 1–2 epochs with the EAFT gate → select the checkpoint by held-out loss
**and** best-of-8 clinical reward (EditGRPO's authors started RL from SFT epoch 2, not the best epoch 3).

```python
@torch.no_grad()
def mean_token_probability(model, loader, n=500):
    """p̄ from Beyond-NLL (S5). Decides which SFT loss to use. Measure after alignment."""
    tot, cnt = 0.0, 0
    for i, batch in enumerate(loader):
        if i * batch["input_ids"].size(0) >= n:
            break
        logits = model(**batch).logits[:, :-1]
        y = batch["input_ids"][:, 1:]
        lp = F.log_softmax(logits.float(), -1).gather(-1, y.unsqueeze(-1))
        m = y.ne(-100)
        tot += lp.squeeze(-1)[m].sum().item()
        cnt += m.sum().item()
    return torch.tensor(tot / max(cnt, 1)).exp().item()
```

### 8.2 The reward: seven terms, a firewall, and one unit test (S4)

```python
FINDINGS = ["atelectasis", "cardiomegaly", "effusion", "pneumonia", "pneumothorax",
            "edema", "consolidation", "fracture", "nodule", "opacity",
            "device", "line", "hernia", "normal"]
CRITICAL = {"pneumothorax", "line", "device", "fracture"}          # severity weights (J9)
W = dict(radgraph=1.0, findings=1.0, setdist=0.5, bleu2=0.25,
         conformal=0.5, length=0.1, consistency=1.0)

def composite_reward(gen, ref, image_labels, bands, design_bands, labeler, embedder):
    """gen/ref: report strings. image_labels: (14,) CheXbert labels of the *reference*.
    bands: rule-in/out decisions for this study from D_design (never D_cal)."""
    terms = {}

    # 1. RadGraph F1: entities and relations (the clinical backbone)
    terms["radgraph"] = labeler.radgraph_f1(gen, ref)

    # 2. Asymmetric finding score: a missed positive costs 2x a hallucinated one,
    #    and critical findings cost 3x. Precision and recall are logged separately.
    g = labeler.chexbert(gen)                                  # (14,) in {0,1}
    miss = (image_labels * (1 - g)).sum()
    hall = ((1 - image_labels) * g).sum()
    sev = torch.tensor([3.0 if f in CRITICAL else 1.0 for f in FINDINGS])
    terms["findings"] = 1.0 - (2.0 * (sev * image_labels * (1 - g)).sum()
                               + (sev * (1 - image_labels) * g).sum()) / (sev.sum() + 1e-6)

    # 3. Set distance instead of token F1 (T1): sentence-set Hausdorff, permutation-invariant
    A, B = embedder.sentences(gen), embedder.sentences(ref)
    terms["setdist"] = 1.0 - embedder.hausdorff(A, B)

    # 4. BLEU-2 fluency guard. Small weight: it is a guard, not an objective.
    terms["bleu2"] = labeler.bleu2(gen, ref)

    # 5. Conformal consistency: does the report contradict a *design-time* band?
    #    RULE-OUT band (-1) means the finding must be absent in the text.
    violation = ((design_bands.classify(design_scores) == -1) & (g == 1)).sum()
    terms["conformal"] = 1.0 - violation / max(1, int((design_bands.classify(design_scores) == -1).sum()))

    # 6. Length guard: -0.1 per 10% over the reference length (CheXalign's 2.51x lesson)
    ratio = len(gen.split()) / max(1, len(ref.split()))
    terms["length"] = -W["length"] * max(0.0, (ratio - 1.0) / 0.1)

    # 7. Findings subset Impression as a hard constraint (J9): any impression label
    #    absent from the findings section is a violation.
    terms["consistency"] = float(set(labeler.section(gen, "impression")) <=
                                 set(labeler.section(gen, "findings")))

    return sum(W[k] * v for k, v in terms.items() if k != "length") + terms["length"], terms
```

```python
# tests/test_reward.py — write this BEFORE any RL run
def test_flipped_finding_scores_lower():
    """RL-ACRGNet's own r2 scores the opposite finding higher (0.865 vs 0.810).
    CRRGN's composite must not."""
    ref = "Small left pleural effusion. No pneumothorax."
    right = "Small left pleural effusion is present."
    wrong = "No pleural effusion. Moderate pneumothorax."
    labels = torch.tensor([f == "effusion" for f in FINDINGS], dtype=torch.float)
    r_right, _ = composite_reward(right, ref, labels, *FIXTURES)
    r_wrong, _ = composite_reward(wrong, ref, labels, *FIXTURES)
    assert r_wrong < r_right - 0.1

def test_length_is_penalised_not_rewarded():
    short, long_ = "No acute cardiopulmonary process.", "No acute cardiopulmonary process. " * 6
    r_short, _ = composite_reward(short, short, *FIXTURES)
    r_long, _ = composite_reward(long_, short, *FIXTURES)
    assert r_long < r_short        # a verbosity premium means the length guard is off

def test_no_learned_judge_in_the_reward():
    """Firewall: the reward must not call GREEN/CRIMSON or any LLM judge."""
    import inspect
    src = inspect.getsource(composite_reward)
    for banned in ("green", "crimson", "gpt", "judge"):
        assert banned not in src.lower()
```

### 8.3 The RL loop: four additions over TRL's GRPO (S1, R8, R12, J1)

```python
def build_group(policy, image, reference, G=8, n_edit=2, tagger=None):
    """EditGRPO mixed group: G-2 own rollouts + 2 sentence-edited copies, then SHUFFLED.
    Edits: sentences that conflict with the reference are deleted or replaced by a
    similarity-matched reference sentence (>=0.8 embedding cosine)."""
    own = policy.generate(image, n=G - n_edit)
    edits = [edit_toward(own[i], reference, tagger) for i in range(n_edit)]
    group = own + edits
    order = torch.randperm(len(group))        # never leave edits at fixed positions
    return [group[i] for i in order]

def grpo_advantages(rewards, groups, c=0.1):
    """Dr. GRPO advantage (mean only, no std) + G2RPO granule bonus.
    `groups` is the CheXbert 14-label vector of each rollout: it defines the 'mode'."""
    r = rewards
    adv = r - r.mean()                                    # Dr. GRPO: no /std
    counts = {}
    for g in groups:
        counts[tuple(g)] = counts.get(tuple(g), 0) + 1
    bonus = torch.tensor([c / counts[tuple(g)] for g in groups])
    return adv + bonus

def sc_grpo_weight(policy, image, verified_report, tokens, beta=1.0):
    """SC-GRPO: KL between the unconditioned policy and the policy shown its own
    verified report, as a multiplicative weight on the gradient (not a target)."""
    lp_plain = policy.token_logprob(image, tokens)
    lp_cond = policy.token_logprob(image, tokens, context=verified_report)
    kl = (lp_plain - lp_cond).detach()
    return torch.exp(-beta * kl).clamp(0.1, 10.0)

def drop_zero_variance(group_rewards, eps=1e-6):
    """ScaleRL: identical rewards contribute no gradient. Drop the prompt."""
    return (group_rewards.max() - group_rewards.min()) > eps
```

**Where each goes in the trainer.** EditGRPO in the rollout builder; G²RPO in the advantage (before the
clip); SC-GRPO multiplies the per-token loss (one extra forward per group); zero-variance filtering in the
sampler. Keep **risk-seeking interpolation** (J1) as a switch on the advantage:

```python
def risk_adjusted(rewards, lam=0.0, mode="seek"):
    if mode == "seek":                       # lam=0 -> mean, lam=1 -> max
        return (1 - lam) * rewards.mean() + lam * rewards.max()
    q = torch.quantile(rewards, 0.25)        # CVaR-style tail for the safety objective
    return q
```

### 8.4 Distillation of the 0.8B writer (S9, R22)

```python
def weighted_opd(student, teacher, image, w_style=0.3):
    """On-policy distillation with AdaOPD-style weighting.
    Student writes; teacher scores the student's own tokens. Plain OPD collapses into
    repetition on reports, so the weight is not optional."""
    with torch.no_grad():
        tokens = student.generate(image)                    # on-policy
        t_logp = teacher.token_logprob(image, tokens)
    s_logp = student.token_logprob(image, tokens)
    # weight by how much the student's distribution already differs from the teacher:
    # a large gap is a style gap, and over-weighting it is what causes collapse
    gap = (s_logp - t_logp).detach()
    w = torch.exp(-w_style * gap.abs())
    return -(w * t_logp).mean()
```

**Teacher choice is a rule, not a preference:** distil the 0.8B from the **RL-trained 4B**, never from an
SFT-only model. Students of an RL teacher keep OOD skills (relative OOD-change 0.131 vs 1.998) [S9].

### 8.5 Wiring the conformal module into training and inference (S2)

```python
# in the reward, fitted once on D_design, before RL starts, and frozen
design_bands = FindingBands.fit(d_scores, d_labels, alpha=0.05, beta=0.05,
                                clusters=cluster_findings(d_scores, d_labels))
design_gate  = StudyGate.fit(d_scores.max(1), d_labels.any(1), alpha=0.05, pac_delta=0.1)

# in evaluation, after the writer is frozen, fitted on D_cal
cal_bands = FindingBands.fit(c_scores, c_labels, alpha=0.05, beta=0.05,
                             clusters=design_bands.clusters)   # same cluster map
assert_reward_and_certification_split(design_bands, cal_bands)   # must differ
report_gate = ReportGate.fit(cal_align, cal_aligned, alpha=0.1)

# the three numbers a reviewer will ask for
audit(cal_bands, c_scores, c_labels, design_gate)      # per-finding + worst finding + union bound
design_gate.missed_abnormal_rate(c_scores, c_labels)   # P(small | abnormal) vs alpha_A
report_gate.realise_fdr(c_align, c_aligned)            # FDR among certified vs alpha
```

**The rule that is easy to violate:** if the writer was trained with `design_bands` in its reward, the
guarantee from `cal_bands` is only valid because they are different objects fitted on different splits.
`assert_reward_and_certification_split` exists to fail loudly when they are not.

## 9. The ablation ladder

Every rung changes one thing, and every rung has a paper behind the change. R0 through R9 is the first
paper; R1b–R6b are required by round-4 findings, not optional extras.

| Rung | Change | Isolates | Sources |
|---|---|---|---|
| **R0** | RL-ACRGNet re-implemented on ReXrank splits (DenseNet GAP, 2-layer LSTM, actor–critic, r₁+r₂, lookahead beam) | the fair baseline | P0c |
| **R1** | Frozen RAD-DINO patch tokens + attention pooling | the encoder | V1–V3 |
| **R2** | Group RL instead of actor–critic | the algorithm | R1, R2 |
| **R3** | Firewalled clinical composite instead of r₁+r₂ | the reward | T1, J9, J10 |
| **R4** | 2B / 4B + LoRA instead of the LSTMs | the decoder | D1, W4 |
| **R5** | ASFT + EAFT instead of NLL | the SFT objective | S2, S3, S5 |
| **R6** | G²RPO bonus + SC-GRPO weighting + EditGRPO mixed groups | the 2026 RL additions | S1, R8, R12 |
| **R7** | Conformal bands + triage gate | safety and cost | C1–C8 |
| **R8** | Routed LoRA experts | the MoE hypothesis (pre-registered negative) | M4, M6 |
| **R9** | Prescription agent | the decision module | P1–P8 |
| **R1b** | Grounding auxiliary head, curriculum-ordered | the cheapest quality lever | U1, U2 |
| **R2b** | Prior branch on/off | a large effect that would otherwise be credited to the reward | L1, L2, U7 |
| **R3b** | Risk-seeking vs mean advantage | collapse-to-normal control | J1 |
| **R4b** | Diffusion vs dense AR vs routed AR decoder | decoder family is no longer assumed | K1, K2 |
| **R5b** | Inference-time selection: none / consensus / set-distance | free gains that look like RL gains | T1, T2, T3 |
| **R6b** | Token pruning on/off | separates the cost claim from the MoE claim | Q1, Q3 |

**How to run it without burning the budget.** Ladder order matters: R1→R3 first (they decide whether the
new encoder and reward work at all), then R5→R6 (cheap objective changes), then R4b/R8 (architecture), then
R7/R9 (modules). Each rung is one config file and one script, so the whole table regenerates.

## 10. Evaluation

### 10.1 Tiers

| Tier | Metrics | Where |
|---|---|---|
| 1 (held out) | CRIMSON, GREEN + LC-GREEN, RaTEScore | never in the reward |
| 2 (partly in the reward, marked) | RadGraph F1 (name 5 vs XL), CheXbert micro/macro over 14 and 5, **precision and recall separately** | marked in every table |
| 3 (comparability) | 1/RadCliQ-v1 | ReXrank |
| 4 (continuity) | BLEU-1–4, METEOR, ROUGE-L | appendix only |
| 5 (safety) | per-finding miss rate, defer rate, FDR among certified, share routed small, per-severity hallucination | the paper's real result |
| 6 (efficiency) | total / active / trainable params, peak VRAM, GPU-hours, latency, cost per 1,000 studies | the cost table |

### 10.2 The bars to beat

1/RadCliQ-v1 from ReXrank: **> 0.887** for sub-1B (CXRMate-RRG24), **> 1.02** for 3–4B (CheXOne-R1 at
1.023), **1.213** (CARE-X) as the stretch. And the honest caveat printed beside the table: word overlap
cannot show progress, because RL-ACRGNet's BLEU-2 (0.258) already sits inside the leaders' range
(0.259–0.271).

### 10.3 Three reporting rules enforced by script

```python
# 1. Length-matched reporting: bin by reference length, report metrics per bin, and the
#    length ratio overall. A model can buy GREEN with verbosity (CheXalign: 2.51x -> 1.23x).
# 2. Normal-cohort audit: report per-finding miss rate and hallucination *on normals*, where
#    HalluCXR found the most severe hallucinations.
# 3. No cross-protocol number: every table row carries the split and the metric version.
```

### 10.4 The counter-intuitive result to explain, not hide

N4's deployed system reports **0.3%** hallucination and *fewer* major discrepancies than radiologists
(RADPEER 3b 5.3% vs 13.9%), while N1 reports **61.9–82.3%** of outputs containing a hallucination. They use
different definitions, tasks and denominators. Quoting both as "hallucination rate" is the mistake a
reviewer catches first.

## 11. What is weak, and how the paper says so

| Weakness | Honest framing |
|---|---|
| No 2026 RL-algorithm paper tests report-like rewards | every algorithm claim is borrowed from maths/code; report the transfer as a hypothesis with an ablation |
| Qwen3.5 has no technical report | use it, benchmark against Qwen3-VL-4B and MedGemma 2 E4B, and say the base is unverified |
| MoE evidence for this task is negative | pre-registered ablation, negative result published (MoERad 0.726 < 0.2B CXRMate) |
| No public dataset pairs findings with guideline-correct next steps | build a small annotated set, report inter-annotator agreement, call the module a prototype |
| FDA guidance is US-only and non-binding | state it; do not call the pipeline "non-device CDS" |
| Reports are not clinical evidence | no outcome claim; a reader study is the ceiling |
| Preprints with no replication (CFA, AdaoPD, CAP) | mark each one unreplicated in the results table |
| CheXbert is not clinical truth | ρ = −0.126 against radiologist admissibility (GREEN ρ = 0.700) [C8]; the guarantee is relative to labels |
| The decoder arm may not train under GRPO in budget | a reported negative result, not a silent drop (K1, R21) |

## 12. Twelve weeks, mapped to the stages

| Week | Work | Gate that can fail |
|---|---|---|
| 1 | S0 splits + RadEval harness + R0; ask supervisors for code/splits; verify D1/Qwen3.5 accepts external visual embeddings | R0 runs; every gap documented |
| 2 | S1 encoder cache + pooling heads; EVA-X-S fallback | heads beat GAP-DenseNet on `D_design` |
| 3 | S2 conformal module on cached scores (CPU, already tested); `plan_calibration_positive_counts` | bounds hold over 100 random splits |
| 4 | S3 SFT: measure `p̄`, run NLL vs ASFT vs ASFT+EAFT on `D_design` | 4B fits 24 GB, or switch to 2B and say so |
| 5 | S4 reward + its three unit tests + random-reward control | flipped-finding test passes |
| 6–7 | S5 RL: R2/R3, then R5/R6 additions | beats SFT and SCST at matched length |
| 8 | S7 triage + 0.8B distillation (weighted OPD) | `P(small | abnormal) ≤ α_A`; cost–quality beats "2B for everything" |
| 9 | S8 retention audit; CFA only if the gate fails | worst-1 drop < 10% |
| 10 | R4b decoder arm (diffusion) + R6b pruning | trains inside budget, or a reported negative |
| 11 | S9 prescription: 5-clause table, 200 reports, rule checker, prompted baseline | prompted 2B scores < 0.9 on the checker |
| 12 | Freeze; open `D_test` once; regenerate every number from scripts | `results/numbers.tex` reproduces |

**Compute.** 3B LoRA GRPO on one 24 GB card is feasible (EasyR1); 4.66B at 16-bit is ≈19 GB and at the
edge; 2B with colocated vLLM is comfortable. Published report-generation RL runs used 4×A100 80 GB for
~5 days (EditGRPO) or 81 GPU-hours (GRASP). **Nothing in this table was measured on this machine** — week 4
is the milestone that measures it.

---

# Part IV — the folder, the PDFs, and what is authoritative

## 13. Papers on disk

`papers/pdf/` holds **95 of the 125** entries in `papers.bib`, fetched 2026-12-08 from arXiv, ACL
Anthology, PMLR, the CVPR/ECCV/ICLR/NeurIPS proceedings and PMC. `papers/pdf/MANIFEST.md` lists every file
with its source, and every miss with the identifier that was tried; `papers/pdf/manifest.json` is the same
data for scripts; `papers/fetch_pdfs.py` re-runs the fetch and skips what is already there.

```bash
python3 docs/crrgn/papers/fetch_pdfs.py      # retry the misses; safe to re-run
open  docs/crrgn/papers/pdf/MANIFEST.md
```

**Naming.** `<bibkey>__<slug>.pdf` — the bib key is the stable identifier, so `li2026revapo__*.pdf` is
always REVA-PO regardless of title edits.

**What the 30 misses are.** Publisher paywalls (Nature, Elsevier, Springer, RSNA), DOIs that resolve to an
HTML landing page, and bib entries that carry only a title. `MANIFEST.md` says which is which. Get them via
institutional access or interlibrary loan; none of them changes a decision in this document, and every one
of them is cited by a number that came from its abstract or HTML — so if you cannot get the PDF, keep the
number labelled as abstract-sourced.

**The 24 logged-but-not-in-bib papers.** `PAPER-LOG.md` logs 149 entries; `papers.bib` has 125. The
difference is round-1/2 notes mostly with no arXiv id (V2, V3, V4, part of R, part of S1's predecessors).
They cannot be downloaded until someone finds their identifiers — and they should not be cited from a PDF
that was guessed by title.

**Version caveat.** A PDF is the current arXiv version; several numbers in `PAPER-LOG.md` were read from a
*v2* of a paper that now has a v3. Before a number enters your table, check the version stamp on the first
page of the PDF you have.

## 14. What lives where

```
docs/crrgn/
    CRRGN-METHODS-AND-PLAN.md      THIS FILE — plan + all papers + code + ablations + evaluation
    README.md                      the round-3 index; keep it as the map, not the content
    MEMO.md                        the design memo (§0–§14). Authoritative for decisions; this file
                                   restates them for reading, and marks where they changed
    papers/
        PAPER-LOG.md               149 entries, one shape each. Authoritative for numbers and IDs
        papers.bib                 BibTeX, 125 entries
        fetch_pdfs.py             the fetch script
        pdf/                      95 PDFs + MANIFEST.md + manifest.json
    techniques/
        SFT-2026.md                stage S3 in full prose
        RL-2026.md                 stage S5–S6 in full prose
        SMALL-MOE-2026.md          the MoE/size argument (R8)
        CONFORMAL-2026.md          the conformal map (S2)
    prescription/
        RL-PRESCRIPTION.md         stage S9 in full (task, reward, data, evaluation, regulation)
    code/
        conformal_decision.py      the tested module: bands, study gate, report gate, audit
        test_conformal_decision.py 17 tests, all passing
        check_repro.py             MultiFusionNet + CNN-O-ELMNet structural checks, 29/29
        check_paperlog.py          log vs bib vs document consistency, 8 checks
    reproduce/
        REPRODUCE.md               what was run, what passed, what needs data
```

**Which file wins when two disagree.**

| Question | Authority |
|---|---|
| What is the design, and why | `MEMO.md` §14 (newest section wins) |
| A number, a citation, a caveat | `papers/PAPER-LOG.md` |
| How a technique is applied in detail | the matching file under `techniques/` |
| The prescription module | `prescription/RL-PRESCRIPTION.md` |
| What the conformal code actually does | `code/conformal_decision.py` + its tests |
| What was reproduced here | `reproduce/REPRODUCE.md` |
| What to read first, and in what order | this file, Part I |

## 15. The five decisions this document makes, in one place

If you read nothing else, these are the choices that would be expensive to reverse:

1. **Frozen RAD-DINO with cached tokens, not one pooled vector.** Pooling costs 0.13 AUC on nodules and
   puts CLS at chance on small localised changes [V1–V3].
2. **Conformal bands inside the reward, fitted on `D_design`, and a separate refit on `D_cal` for
   certification.** The guarantee dies if the same thresholds do both jobs [C1–C8, S2].
3. **Group RL with the 2026 repairs, and EditGRPO-style mixed groups from the first run.** Plain GRPO on
   chest X-ray reports collapsed to 0.1735 average clinical score; EditGRPO reached 0.4716 [S1].
4. **The reward has no learned judge, and length is a penalised, reported covariate.** A judge in the
   reward produced a rising reward with a falling coding score [R17]; a GREEN-only objective produced
   reports 2.51× too long [W9].
5. **The prescription module reads signed text only, and its reward is a rule checker.** That is both what
   makes RL work without expert traces and what keeps it inside the non-device examples [P7].

Everything else in this folder is an argument for one of those five, or an ablation that could overturn it.
---

# Part V — round 5 (2026-12-08): competitors, baselines, and how each technique is integrated

This part exists because rounds 1–4 built a design and then checked whether the *design* was covered. They
never checked whether the *literature the reviewers know* was covered. It was not: there were no classical
baselines, no primary sources for the base algorithms, and ten 2026 papers doing what CRRGN does were
missing. This part adds them (Y1–Y10, Z1–Z10, R24–R28 in `papers/PAPER-LOG.md`) and, more usefully, turns
each one into a decision: **adopt, adapt, cite-only, or reject**, with the code path and the test that
proves it.

Every Y and Z entry below was written from a page opened on 2026-12-08. Where a number is second-hand it
says whose table it came from. Where a number was not extracted, the entry says **abstract-only** instead
of inventing one.

## 16. Y — direct competitors (10 entries)

### Y1 · DiTPO — RL efficiency *and* token weighting, in this task
- **Ref:** arXiv **2603.04022**, 4 Mar 2026.
- **Intuition:** two separate inefficiencies. RL wastes expensive samples on redundant studies, and report
  text is mostly boilerplate so the few clinically decisive tokens get swamped in a sequence-level reward.
- **Method & architecture:** (1) **diagnostic-diversity data sampling** — pick studies so the label
  distribution is covered, which reaches comparable performance with fewer samples; (2) **DiTPO** —
  optimise a **diagnostic F1** reward with rule- or gradient-based **per-token importance weights**, so
  clinically critical tokens count more than template ones.
- **Numbers (abstract):** SOTA on MIMIC-CXR, IU-Xray, CheXpert Plus; **diagnostic F1 0.516 on MIMIC-CXR
  using 20% of the RL training samples**. Not a RadGraph F1 — do not put it in a ReXrank row without
  saying which F1 it is.
- **Code:** sampling strategy is data-side; token weighting is a few lines in the loss.
- **In CRRGN:** the **direct competitor on the efficiency axis** that round 4 had assigned to DEPO/PAC
  (general domain). Adopt (1) outright, adopt (2) as an arm of R6, and cite it in the Q-rung. The
  efficiency claim in §10 is no longer novel without this citation.
- **Caveat:** abstract-only. Table numbers, the sampling algorithm and the weighting formula all need the
  PDF before adoption.

### Y2 · ESC-RL — evidence-aware rewards, self-correcting preferences
- **Ref:** arXiv **2604.13598**, 15 Apr 2026.
- **Intuition:** a report-level reward gives no evidence-grounded guidance, and a fixed reward cannot
  self-improve toward clinical preference.
- **Method & architecture:** **GEAR** — group-wise evidence-aware reward with three behaviours: reinforce
  grounding for true positives, **recover missed findings** (false negatives), **suppress unsupported
  content** (false positives). **SPL** — build a disease-aware preference set from multiple noisy
  observations and have an LLM synthesise refined reports, no human labels.
- **Numbers (abstract):** consistent gains, SOTA on two public CXR datasets. None extracted.
- **Code:** reward-side; GEAR needs a finding-extraction pass (CheXbert or the 14 heads) per rollout.
- **In CRRGN:** **it competes where CRRGN's second claim sits.** GEAR's three-way split is better than
  CRRGN's single asymmetric label term, so §5.1's reward table becomes the GEAR shape, and CRRGN's
  contribution narrows to the **firewall** and **GDPO normalisation**. SPL is the thing CRRGN refuses — an
  LLM generating its own preference data with no hacking audit — so cite it as the alternative and say why.
- **Caveat:** abstract-only; no contamination or reward-hacking audit published for SPL.

### Y3 · MARL-Rad — the multi-agent arm
- **Ref:** arXiv **2603.16876**, v2 May 2026.
- **Intuition:** hand-designed agentic pipelines are never optimised for their roles; train the agents.
- **Method & architecture:** decompose CXR interpretation into **region-specific agents plus a global
  integrating agent** and optimise the whole system **on-policy** with clinically verifiable rewards.
- **Numbers (abstract):** improves RadGraph, CheXbert and GREEN to SOTA clinical efficacy on MIMIC-CXR and
  IU X-ray; **improves laterality consistency**; blinded clinician evaluation finds reports comparable to
  ground truth.
- **Code:** several agents and a shared policy — the largest change in this round, and the one to skip.
- **In CRRGN:** cite as the multi-agent alternative; **adopt one thing only — laterality consistency as a
  reported metric** (a laterality swap is a real, specific failure mode that CRRGN currently does not
  measure and its reward would not penalise). Region-agent decomposition is an ablation to name, not run.
- **Caveat:** abstract-only; agent count, per-agent reward and cost are not visible without the PDF.

### Y4 · MRG-R1 — the named RL-RRG system
- **Ref:** arXiv **2512.16145**, v2 Mar 2026.
- **Intuition:** token-level likelihood rewards surface form and leaves clinical correctness unspecified;
  optimise a report-level clinical objective instead.
- **Method & architecture:** **semantic-driven RL** with a clinically grounded **report-level reward** that
  reinforces semantic agreement on clinically relevant findings; SOTA on IU X-Ray and MIMIC-CXR.
- **Numbers (abstract):** better accuracy and coverage of clinically relevant findings; SOTA clinical
  efficacy on both benchmarks. None extracted.
- **Code:** reward only.
- **In CRRGN:** **a mandatory baseline row and the cleanest statement of CRRGN's motivation.** Also the
  reason R3 ("firewalled clinical composite") cannot be claimed as a new idea: Y4 already does a clinical
  report-level reward. R3's contribution is the **firewall** (metrics never in the reward) and multi-term
  normalisation.
- **Caveat:** abstract-only; its reward is its own, so cross-system comparison needs a held-out metric.

### Y5 · BoxMed-RL — verifiable *spatial* rewards
- **Ref:** arXiv **2504.18453**, v2 Mar 2026.
- **Intuition:** a report that cannot point at a location cannot be verified, so make the reward spatial.
- **Method & architecture:** (1) pretraining — medical concept learning with **CoT supervision**, then
  **spatially verifiable RL** aligning findings to **bounding boxes**; (2) downstream adapter — pretrained
  weights frozen, a small adapter trained for fluency.
- **Numbers (abstract):** average **+7%** METEOR and ROUGE-L over SOTA; **+5%** on LLM-based metrics.
- **Code:** a box-checking reward term plus a frozen-then-adapted training loop — the loop CRRGN already has.
- **In CRRGN:** the strongest prior art for **R1b**. CRRGN planned grounding as a *supervised auxiliary
  head*; Y5 makes grounding part of the *reward*, which is stronger and is what "verifiable" means. Decision:
  **SFT grounding first (cheap), box-verifiable reward as one arm**, justified by U1's finding that noisy
  boxes still help.
- **Caveat:** abstract-only; box provenance and inter-annotator agreement are what to check before use.

### Y6 · Why GRPO does not fix vision
- **Ref:** arXiv **2611.29783**, 22 Nov 2026.
- **Intuition:** GRPO improves the *wording* of reports and barely improves the *seeing*; so improve the
  visual representation directly.
- **Method & architecture:** train a **region-aware teacher** with targeted supervision on hard anatomical
  regions; verify each teacher feature by **regional feature replacement** and keep only features that help
  the student; transfer through a **Spatially Gated Residual Adapter (SGRA)** to minimise interference.
- **Numbers (abstract):** better clinical report accuracy and region-level abnormality recognition across
  MLLM backbones on MIMIC-CXR and IU-Xray, largely preserving non-target findings. None extracted.
- **Code:** a teacher plus an adapter plus a replacement-test loop.
- **In CRRGN:** **the most dangerous paper in this round.** If a reward mostly buys language, CRRGN's
  claim that a small RL-trained writer with a budget beats a larger one is still true but its *mechanism*
  is misattributed. Response: **a mandatory representation control** — region-level abnormality recognition
  (the 14 heads on `D_test`) measured before and after RL, reported whether or not it moves. SGRA is
  **deferred** (needs a teacher) but is the cheapest fix if RL does move nothing.
- **Caveat:** abstract-only; how "limited improvement" was measured is the number the paper turns on.

### Y7 · ConRad — calibrated verbalized confidence
- **Ref:** arXiv **2603.29492**, v2 Sep 2026.
- **Intuition:** models are overconfident, but a confidence score is only useful if it is calibrated and
  interpretable, at report and at sentence level.
- **Method & architecture:** **GRPO** fine-tuning of medical LVLMs to emit **calibrated verbalized
  confidence** at two granularities (per report, per claim/sentence), with a reward based on the
  **logarithmic scoring rule**, which penalises miscalibration and is claimed optimal under reward
  maximisation; includes a clinical evaluation against review priority.
- **Numbers (abstract):** "substantially improves calibration", outperforms competing methods, report-level
  scores align with clinicians. No ECE number extracted.
- **Code:** an extra reward term and a few output tokens; no new module.
- **In CRRGN:** **forces the §6 claim to be stated precisely.** CRRGN is not the first to *learn*
  calibration; Y7 is. What Y7 lacks is **distribution-free, per-finding validity**. So the claim becomes:
  *"verbalized confidence is calibrated on average (Y7's channel); a conformal band is valid per finding
  and per study."* Integration: adopt the **sentence-level confidence as the reported confidence**, and
  add one consistency check — a sentence inside a rule-out band cannot carry high confidence in the
  opposite finding.
- **Caveat:** abstract-only; "optimal calibration" is an asymptotic claim about reward maximisation.

### Y8 · DualRead — separate capability from confidence, and CCG-AUC
- **Ref:** arXiv **2609.06419**, 6 Sep 2026.
- **Intuition:** optimising confidence and answers together corrupts both, and verbalized confidence says
  nothing about whether the model looked at the image.
- **Method & architecture:** freeze the GRPO-trained actor; read confidence from internal states at two
  moments (pre-answer solvability, post-answer assessment of answer + visual support); introduce
  **CCG-AUC** — does confidence drop when a real-image substitution flips a correct answer to incorrect.
- **Numbers (abstract):** better correctness discrimination and calibration than verbalized confidence with
  answer accuracy preserved, across two backbones and in/out-of-distribution medical VQA.
- **Code:** a frozen-actor read-out plus image substitution at evaluation time.
- **In CRRGN:** two adoptions. (a) **Freeze the writer before fitting confidence/bands** — CRRGN already
  does this for validity reasons, and Y8 is the second reason (optimisation interference), so it is now a
  design decision with two citations. (b) **Adopt CCG-AUC as a reported metric**: it is the only published
  test of whether a confidence signal responds to *image evidence*, which is exactly the criticism in Y6 and
  Y9. It is cheap here because visual tokens are cached — swap them, keep the text.
- **Caveat:** abstract-only; VQA has clean correct/incorrect flips that free-text reports do not.

### Y9 · The controlled audit — the design constraint
- **Ref:** arXiv **2609.31450**, 25 Sep 2026.
- **Intuition:** post-training is judged by answer accuracy, but accuracy can rise while image-conditioned
  behaviour falls. Measure the behaviour, not only the score.
- **Method & architecture:** Qwen2.5-VL-3B on PMC-VQA; SFT with LoRA **on the language model only**,
  broader multimodal adaptation, answer-only **GRPO**, and a counterfactual evidence objective; 2,000
  clean-test questions; paired and sample-level analyses; a generation audit of where scores are read.
- **Numbers (abstract):** LM-LoRA SFT: accuracy **+1.10 pp** (95% CI **−0.85 to +3.05**), **visual-benefit
  events −2.40 pp**, **image sensitivity −5.60 pp**; **155** acquired vs **203** lost visual-benefit events;
  broader adaptation → *lower* accuracy than LM-only LoRA; GRPO → mixed-reward groups, uncertain clean-test
  change; **canonical option scores can follow a different token path from the generated answer**; the
  evidence objective's gain over GRPO inconsistent at matched dose.
- **Code:** image-swap evaluation plus generation-path assertions. Both are small.
- **In CRRGN:** **three binding consequences.** (a) Add **image sensitivity / visual benefit** to §10 —
  without it a reviewer says the gain is wording, and Y9 has published that happening. (b)
  **Score along the generation path, never canonical/teacher-forced paths**, in the reward *and* in
  evaluation; assert it. (c) Report **confidence intervals** on every RL gain and keep the random-reward
  control, because Y9's GRPO result is a null at the point-estimate level.
- **Caveat:** one model, one VQA benchmark; VQA not free-text generation.

### Y10 · RadVLM + GRPO for reports and grounding
- **Ref:** arXiv **2512.10691**, 11 Dec 2025.
- **Intuition:** SFT sets the base, RL adds on top, and thinking may not be worth its cost in CXR.
- **Method & architecture:** large-scale CXR SFT building a RadVLM on **Qwen3-VL**, a **cold-start SFT**
  stage for basic thinking, then **GRPO with clinically grounded task-specific rewards for report
  generation *and* grounding**, matched across domain-specific vs general backbones and with/without
  thinking.
- **Numbers (abstract):** strong SFT essential; RL adds gains on both tasks; **explicit thinking does not
  further improve results**; SOTA on both tasks under a unified pipeline.
- **Code:** matched arms — the ablation cost doubles, the implementation is standard.
- **In CRRGN:** (a) the citation for **thinking-off** (§3); (b) the cheap form of R1b — RL on reports and
  grounding jointly, with grounding measured rather than box-rewarded; (c) a feasibility precedent for
  SFT-then-RL at 2–4B on a modern backbone.
- **Caveat:** abstract-only; its "unified pipeline" is its own, so no ReXrank row.

## 17. Z — classical baselines, and the table they belong in

These are not competitors. They are the **genealogy**, and a report-generation main table without
R2Gen/R2GenCMN/M2TR/KiUT/METransformer is rejected on that alone regardless of the paper's quality.

**Protocol rule, binding.** All ten report on the **IU-Xray / MIMIC-CXR "standard" splits**, not on ReXrank,
and their numbers are copied between papers with different preprocessing. So: every row carries a
**protocol label**, and either re-run on CRRGN's split or state whose table the number came from.

| ID | Model | Mechanism CRRGN inherits or must argue against | Its number in CRRGN's table |
|---|---|---|---|
| Z1 | **R2Gen** (EMNLP'20, 2010.16056) | relational memory; the findings-only convention | first row; as tabulated in CoFE T1 |
| Z2 | **R2GenCMN** (ACL'21, 2204.13258) | shared image–text alignment memory → CRRGN's projector | as tabulated in its comparators |
| Z3 | **M2TR** = progressive transformer (Findings EMNLP'21, 2102.09777) | image→concepts→text → CRRGN's two-head design | note the acronym collision |
| Z4 | **KiUT** (CVPR'23, 2306.11345) | knowledge-guided region localisation → finding queries | as tabulated in MLRG T2 |
| Z5 | **METransformer** (CVPR'23, 2304.02211) | expert *tokens* in enc+dec → the baseline the MoE arm must beat | its own IU table + MLRG T2 |
| Z6 | **PPKED** (CVPR'21, 2106.06963) | posterior/prior disease knowledge → why finding heads exist | as tabulated in CoFE T1 |
| Z7 | **AlignTransformer** (MICCAI'21, 2203.10095) | region–tag hierarchical alignment → attention pooling | read its own table |
| Z8 | **CoFE** (ECCV'24, 2407.14474) | counterfactual contrastive learning → a data-side alternative to a reward | its own T1 + MLRG T2 |
| Z9 | **X-REM** (MIDL'24, 2303.17579) | retrieval → the floor, and the right comparison for the prior branch | read its own table |
| Z10 | **RGRG** (MedIA'23, 2112.15011) | learned KB + text-guided visual alignment | as tabulated in CoFE T1 |

**Two corrections this table makes to earlier rounds.**

1. **"CoFE" is *CounterFactual Explanations* (ECCV 2024), not "contrastive feature-level evidence fusion".**
   The wrong expansion is common in second-hand tables and would have been cited wrongly.
2. **"M2TR" in RRG tables is Nooralahzadeh's progressive transformer**, not the deepfake-detection paper
   with the same acronym. Check which one a table means before copying its row.

**Second-hand numbers, and how to use them.** CoFE's Table 1 and MLRG's (arXiv 2502.20056) Table 2 are the
two most reused sources. Quoting from them is acceptable **if the table says so** — for example "R2Gen,
MIMIC-CXR, as tabulated in CoFE 2024". What is not acceptable is presenting a second-hand number as if
re-run, or putting it in the same column as a ReXrank 1/RadCliQ-v1 number.

## 18. R24–R28 — the primary sources, replacing the placeholders

| ID | Paper | What it actually establishes | Where CRRGN uses it |
|---|---|---|---|
| R24 | **GRPO**, DeepSeekMath, 2402.03300 | group-relative baseline, no critic, clipped ratio, k3 KL; 51.7% MATH | R1/R2 citations now terminate here |
| R25 | **RLOO**, 2402.14740 | leave-one-out REINFORCE over k samples beats PPO at lower cost | the second algorithm in the R2 rung, and the unbiased form of the group mean |
| R26 | **REINFORCE++**, 2501.03262 | **global** advantage normalisation; argues prompt-local normalisation is biased | forces one sentence distinguishing GDPO (per-term) from R26 (per-sample), plus one ablation |
| R27 | **VinePPO**, 2410.01679 | Monte-Carlo value estimates by re-sampling from intermediate states | **the prescription agent only** — tool trajectories are short, reports are not |
| R28 | **Kimi k1.5**, 2501.12599 | long-CoT RL with length penalty and curriculum | the length-penalty precedent; the long-CoT recipe deliberately **not** used (Y10, Y9) |

## 19. The technique integration matrix

Every technique this round surfaced, plus the ones rounds 1–4 chose, with the decision and the test. The
`code` column names what exists on disk (`code/conformal_decision.py` functions) or what must be written.

| # | Technique | From | Stage | Code delta | Decision | Why | The check that proves it |
|---|---|---|---|---|---|---|---|
| 1 | Diagnostic-diversity sampling | Y1 | S5 data loop | new `sample_by_finding_coverage()` ~40 LOC | **adopt** | 20% of data at comparable score is a budget the 24 GB plan cannot ignore | same diagnostic F1 on ≤40% of samples on `D_design`, else revert |
| 2 | Diagnostic-token weighting in the loss | Y1 | S5 | ~15 LOC in the loss | **adapt** (arm) | cheap, and CRRGN's Findings/Impression split is a better weight than F1 | weights sum to 1 over tokens; length unchanged |
| 3 | GEAR three-way evidence reward | Y2 | S5 reward | ~40 LOC `reward.py` | **adopt** | better decomposition than the single asymmetric label term | flipped-finding report scores lower (the M3 unit test) |
| 4 | SPL — LLM-synthesised preferences | Y2 | — | none | **reject** | un-audited self-generated preference data is the hacking vector §5.2 forbids | — |
| 5 | Region-agent decomposition | Y3 | — | 500+ LOC, multi-agent | **reject** | cost, and the single-writer design is the measured claim | — |
| 6 | Laterality consistency metric | Y3 | S10 eval | ~30 LOC | **adopt** | a real failure mode that no current CRRGN metric catches | laterality-swapped reference must be scored wrong |
| 7 | Report-level clinical reward | Y4 | S5 | already planned | **cite** | it is the R3 baseline, not a contribution | — |
| 8 | Box-verifiable reward | Y5 | S3/S5 | ~60 LOC + boxes | **adapt** (one arm) | stronger than a supervised grounding head; noisy boxes still help (U1) | reward invariant to box jitter below annotation noise |
| 9 | Regional distillation + SGRA | Y6 | S6 | ~150 LOC + teacher | **defer** | needs a teacher; only worth it if #10 shows RL does not move vision | teacher features improve held-out region AUC |
| 10 | Representation control (region AUC pre/post RL) | Y6 | S10 | ~20 LOC, reuses the 14 heads | **adopt (mandatory)** | otherwise the mechanism is misattributed | reported either way; no gate, this is a measurement |
| 11 | Sentence-level verbalized confidence | Y7 | S3/S10 | ~60 LOC, log-score reward | **adopt (arm)** | the calibrated channel the bands wrap | ECE improves; band–confidence conflicts counted |
| 12 | CCG-AUC | Y8 | S10 | ~40 LOC with cached tokens | **adopt** | the only published test of visual grounding of confidence | identity swap reproduces scores exactly; real swap lowers confidence |
| 13 | Freeze actor before fitting confidence/bands | Y8 | S2/S6 | an assert | **adopt** | two independent reasons: validity and optimisation interference | `assert writer_frozen_before(cal_fit)` |
| 14 | Image sensitivity / visual benefit | Y9 | S10 | ~30 LOC | **adopt (mandatory)** | the reviewer objection this pre-empts | blob-image and swapped-image deltas reported |
| 15 | Generation-path scoring | Y9 | S5/S10 | ~10 LOC + assert | **adopt** | canonical-vs-generated divergence is a silent bug | assert the scored ids equal the generated ids |
| 16 | Joint report + grounding GRPO | Y10 | S5 | reuses R1b | **adapt** | cheap version of #8 without box labels | grounding measured, not rewarded |
| 17 | GRPO group baseline | R24 | S5 | in the trainer | **cite** | the base algorithm | — |
| 18 | RLOO as the R2 arm | R25 | R2 | a config flag | **adopt** | makes R2 a comparison, not an assertion | within noise of Dr. GRPO or it changes the story |
| 19 | Local vs global advantage normalisation | R26 | S5 | ~20 LOC | **ablate once** | a reviewer will ask how GDPO differs from R26 | advantage mean ≈ 0 over the batch |
| 20 | VinePPO re-sampling | R27 | S9 agent | ~120 LOC | **adopt (agent only)** | the agent has 3–6 steps; the writer has 300 tokens | step-level advantage beats sequence-level on held-out trajectories |
| 21 | Length penalty in the objective | R28 | S5 | already planned | **cite** | precedent for the length term | length ratio reported per arm |
| 22 | Ten classical baseline rows | Z1–Z10 | S0/S10 | 0 LOC if quoted with protocol labels | **adopt** | desk-reject risk otherwise | every row has a split, a metric version, and a source |

**The three that are not optional** if the paper is to survive review are **#10, #14, #15**. They cost under
60 lines between them and they answer the two strongest 2026 objections: *"your gains are language, not
vision"* (Y6, Y9) and *"your score was read off a path the model did not generate"* (Y9).

## 20. What the main tables must contain

**Table 1 — the genealogy table.** Z1–Z10 plus R0 (RL-ACRGNet re-implemented). Columns: model, params,
split, protocol, BLEU-4, ROUGE-L, CIDEr (IU-Xray); RadGraph-F1, CheXbert-F1 (MIMIC-CXR). Rule: a row is
either **re-run** (marked) or **quoted with the tabulating paper named** (marked). No mixed column.

**Table 2 — the 2026 systems table.** W1–W8, L1–L3, Y1–Y10, CRRGN. Columns: params, weights open?, reward
type, RL algorithm, calibration/abstention?, 1/RadCliQ-v1, GREEN, RadGraph, CRIMSON. Y1–Y10 lack published
ReXrank numbers in their abstracts, so most cells will be "—"; that is the point of the table — it shows
where CRRGN sits and where the field has no comparable numbers.

**Table 3 — the claims table.** Four CRRGN claims against the paper that comes closest:

| Claim | Closest prior | What remains CRRGN's |
|---|---|---|
| Error budget on generated reports | C1 Conformal Alignment, Y7 ConRad | **per-finding and worst-finding validity**, not average calibration |
| Conformal decision inside the RL loop | C4 CAP (learned abstention) | bands fitted on `D_design`, certifying bands fitted on `D_cal` — the split discipline |
| Small model + clinical reward | W5 CXRMate-2, Y4 MRG-R1 | the routing gate's cost–quality curve at a stated error rate |
| Advice without expert traces | P1–P6, Y2 SPL | rule-verifiable reward from **signed text**, so the module stays outside the device definition |

## 21. Code-based comparison — lift, write, or skip

The question is not "is the idea good" but "what does it cost to put this in the repository honestly". Four
buckets.

**Lift (existing, licensed code).**

| Source | What to take | Licence check |
|---|---|---|
| `zhjohnchan/R2Gen`, `R2GenCMN` | the Z1/Z2 baselines for R0/Table 1 | Apache-2.0 (per the repos) — check before vendoring |
| EditGRPO release | the sentence-edit matcher for the mixed-group RL (S1) | read the repo's licence file first |
| `jbdel/RadEval` | every metric in Table 1 and Table 2 | already the M0 plan (N2) |
| METransformer code | expert-token encoder/decoder for the R8 comparison | confirm the release's licence |

**Write (small, testable on CPU, no training run needed).**

| Item | Function | Test |
|---|---|---|
| CCG-AUC (Y8) | `ccg_auc(scores_id, scores_swap)` | identity swap ⇒ 0 change; a real swap that flips a correct report ⇒ positive area |
| Image sensitivity (Y9) | `image_sensitivity(reports_blob, reports_real)` | a model that ignores the image scores 0 |
| Generation-path assert (Y9) | `assert_generation_path(ids_used, ids_generated)` | raises on a teacher-forced tensor |
| GEAR reward (Y2) | `evidence_reward(report, ref, labels)` | the flipped-finding report scores lower (extends the existing M3 rule) |
| Log-score confidence reward (Y7) | `log_score_reward(p, y)` | `p=1,y=1 ⇒ 0`; monotone decreasing in `|p−y|` |
| Diversity sampling (Y1) | `sample_by_finding_coverage(labels, budget)` | coverage of rare findings non-decreasing as budget grows |
| Laterality check (Y3) | `laterality_consistent(report, reference)` | a left/right swap is caught |
| Global advantage norm (R26) | `normalise_global(adv)` | batch mean ≈ 0 |

These are the pieces that make the round-5 claims **checkable without a GPU**, in the same spirit as
`check_repro.py`. That matters because the paper's claims are about measurement discipline, and measurement
discipline that cannot be unit-tested is just prose.

**Skip.**

| Item | Why |
|---|---|
| MARL-Rad's agent system (Y3) | 500+ LOC and a second training regime for a citation |
| SGRA distillation (Y6) | needs a teacher; and if #10 shows RL does move vision it is unnecessary |
| SPL (Y2) | it is the failure mode, not a component |
| Box-verified reward (Y5) for the whole run | one arm, not the main path |
| Re-running all ten classical baselines | re-run three (R2Gen, R2GenCMN, METransformer) on CRRGN's split; quote the rest with labels |

**What this means for `code/conformal_decision.py`.** The existing functions map onto the new work as
follows, and nothing needs rewriting: `FindingBands.fit/classify` is where Y8's CCG-AUC reads its
per-finding decisions; `StudyGate.route_small` is the object Y9's image-sensitivity audit must be run
against; `ReportGate.fit/certify/realise_fdr` is unchanged; `assert_reward_and_certification_split` is
already the guard for #13; `plan_calibration_positive_counts` answers Y8's "which findings may have their
own threshold". The round-5 additions are **evaluation-side** and belong in a new
`code/audit_metrics.py`, not inside the decision module.

## 22. Small judgements this round makes, in one place

These are the decisions that cost minutes now and days later.

1. **Cite GRPO to R24, not to a survey and not to a note.** Same for RLOO, REINFORCE++, VinePPO, k1.5.
2. **State the F1.** Y1's 0.516 is a diagnostic-entity F1; W1's 0.283 is RadGraph F1. Putting them in one
   column is a factual error, not a formatting choice.
3. **Name the tabulating paper** when a baseline number is second-hand (CoFE T1, MLRG T2).
4. **Never mix a standard-split number with a ReXrank number** in one column.
5. **Do not claim "first to calibrate".** Y7 exists. Claim per-finding validity.
6. **Do not claim a novel clinical reward.** Y2 and Y4 exist. Claim the firewall and the normalisation.
7. **Do not claim RL improves perception.** Y6 and Y9 say it may not. Measure it (#10).
8. **Do not quote both 0.3% and 61.9–82.3% hallucination** without explaining the definitional difference
   (N4 vs N1) — this was already a rule, and Y9 gives the mechanism (what counts as a hallucination is a
   scoring-path decision).
9. **Length is a covariate, not a penalty only.** Report metrics at matched length (N1, W9, R28).
10. **Thinking off, with two citations** (Y10's null, Y9's non-visual gains), not as an unstated default.
11. **Keep the random-reward control** (M3). Y9's GRPO null is the reason a point estimate is not enough.
12. **Confidence intervals on every RL delta.** Paired bootstrap over studies, per N5's and Y9's practice.
13. **M2TR means Nooralahadeh's progressive transformer** unless the table says otherwise.
14. **CoFE means CounterFactual Explanations**, ECCV 2024.
15. **Two temperatures, two fits.** The reward-time bands (`D_design`) and the certifying bands (`D_cal`)
    are different objects; `assert_reward_and_certification_split` is not decorative.
16. **The prescription agent's reward is a rule checker**, never an LLM judge — and Y2's SPL is the counter
    example to cite.
17. **VinePPO goes on the agent, not the writer** (R27): 3–6 steps versus 300 tokens.
18. **Report the defer rate** next to every certified number, or the FDR guarantee is unreadable.
19. **Laterality, image-sensitivity and hallucination-per-severity** are three cheap metrics that each
    answer a specific reviewer objection; add all three.
20. **Sequence the SFT→RL selection by held-out best-of-8**, not the best greedy epoch (S1, and Y10's SFT
    dependence).
