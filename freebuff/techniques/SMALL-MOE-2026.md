# Small models and MoE in 2026: where the parameters actually pay

The goal is "smaller + MoE + better + better retention". This file separates what the 2026 evidence
supports from what it does not, because MoE for chest X-ray report generation has **one negative
leaderboard entry and zero positive ones**, while routed *adapters* have real retention numbers.

IDs are entries in [`../papers/PAPER-LOG.md`](../papers/PAPER-LOG.md).

---

## 1. The size question, with numbers

| System | Size | Result | Source |
|---|---|---|---|
| CARE-X | ≈4.2B (SigLIP2-so400M + Phi-4-mini 3.8B) | 1/RadCliQ-v1 **1.213**, best open-architecture on ReXrank | [W1] |
| UniRG-CXR | 9B | 1.18 | [W3] |
| CheXOne-R1 | ≈3B | 1.023, best open at ≤3B | [W7] |
| CXRMate-RRG24 | **0.2B** (SCST + RadGraph reward) | 0.887 — beats MAIRA-2 (0.694) and MedGemma (0.744) | [W5] |
| CXRG-SVLM | 1.99B loaded, **38.1M trainable (1.91%)** | ROUGE-L 0.3527, METEOR 0.2744, 5.27 s/report on one GPU | [W4] |
| MAIRA-2 | 7B | 0.694 on ReXrank | [W6] |
| RL-ACRGNet | not stated | MIMIC BLEU-4 0.124, ROUGE-L 0.274 | predecessors |

**Three lessons.**

1. A well-trained 3–4B model beats an untrained 9B. The parameter budget goes into training signal.
2. A 0.2B model with the right reward beats a 7B model with the wrong one. **Reward design dominates
   scale** at this level.
3. Lexical metrics cannot separate an LSTM from a 9B VLM: RL-ACRGNet's MIMIC BLEU-2 (0.258) already
   equals the leaders (0.259–0.271). Only clinical metrics show progress.

**Generalist vs specialist, measured.** A paired benchmark found specialist medical VLMs better
off-the-shelf, but "lightweight fine-tuning enabled generalist VLMs to match or exceed specialist
performance across most ID tasks", with better OOD transfer [M7]. So a tuned generalist Qwen3.5 is a
defensible base; the specialist's advantage is a starting point, not a moat.

**Cost, not just accuracy.** MedGemma 4B showed a **500-fold** computational cost difference against the
most expensive comparator at competitive accuracy on medical vision tasks [W8]. That single number is the
argument for the paper's size claim.

---

## 2. MoE: three places it can live, and the evidence for each

```mermaid
flowchart TD
  A["MoE in the backbone<br/>(new pretrained architecture)"] --> A1["Cannot train on 24 GB<br/>Cannot add by LoRA<br/>Verdict: escalation model only"]
  B["MoE as routed adapters<br/>(LoRA / BOFT experts over a frozen base)"] --> B1["MedQwen: 339x fewer trainable<br/>forgetting ~5% vs 20-50%<br/>MoPET: beats isolated adapters<br/>Verdict: the MoE ablation"]
  C["MoE as a router at the system level<br/>(small / large / escalate)"] --> C1["No report-generation routing study exists<br/>Verdict: novelty claim C3"]
```

### 2.1 Backbone MoE — inherit, do not train

| Model | Total / active | Note |
|---|---|---|
| Qwen3.6-35B-A3B | 35.95B / 3B | 256 experts, 8 routed + 1 shared; Apache-2.0 |
| MedGemma 2 26B-A4B | 25.2B / 3.8B | Medical; gated; beats its own 4B on CheXpert macro-F1, 51.2 vs 48.8 |
| MedGemma 2 E4B | 8.0B stored / 4.5B effective | Apache-2.0 route: Gemma 4 E4B |
| MoE-ViE (vision encoder) | — | Comparable to a **1.7× larger dense** encoder at **76% latency** [M5] |

A 4-bit 35B-A3B is ≈20 GB — it cannot sit beside a 4B writer in bf16 (≈9.3 GB). So escalation is a
**separate batched pass**, not a co-resident model. Say so in the paper; it is a real deployment
constraint, not a detail.

### 2.2 Adapter MoE — this is the real finding

**MedQwen / Sparse Spectral LoRA** [M6] initialises each routed expert from non-overlapping SVD segments
of the pretrained weight, with residual compensation and scaling for stable routing under distribution
shift. Across **23 medical datasets** covering VQA, report generation, radiology classification and
hallucination mitigation:

- approaches full fine-tuning on zero-shot classification with **339× fewer trainable parameters**;
- reduces sequential forgetting to **~5%** where strong baselines degrade by **>20–50%**.

That second bullet is the retention result this paper needs and could not find in round 1.

**MoPET** [M4] routes between a heterogeneous pool of LoRA and BOFT experts with a learned router and no
modality labels, plus a dynamic minimum-size sampler for scale imbalance and per-dataset heads for
disjoint label spaces. On 12 medical datasets, PEFT beat full end-to-end updates, and the expert mixture
beat isolated per-domain adapters.

**MedLiT** [M2] is a MoE vision model at **~2M parameters** that beats models with 10–20× more parameters
on MedMNIST subsets. Two findings worth stealing: increasing embedding size helped more than increasing
expert count, and selective routing beats scaling for compact medical vision.

### 2.3 System-level routing — still an open gap

Text-domain routers save 2×–5× in published systems (up to 98% for FrugalGPT, 85% for RouteLLM in best
cases), cascade routing beats either alone, and **no routing or cascade study exists for medical image
report generation**. That is why the conformal triage gate is a novelty claim rather than an engineering
detail.

**"Normal is easy" has direct evidence.** MedGemma's generated reports were equal or better than the
original in **68% of normal** vs **49% of abnormal** studies. So the small writer's queue is both the
biggest and the easiest part of the workload.

---

## 3. The MoE hypothesis for CRRGN, pre-registered

> **H8.** Routed LoRA experts (4 experts, top-2, frozen base as shared expert) improve **retention**
> (worst-1 held-out drop) and **rare-finding recall**, and do **not** improve average clinical quality,
> on a ≤4B chest X-ray writer trained with group RL.

**Why this shape.** The only MoE on ReXrank (MoERad, 0.726) is below a 0.2B dense model. Adapter-MoE
retention is measured on classification, not generation. RL + MoE stability is contested (GSPO vs
ScaleRL). So the honest prediction is: retention up, average flat.

**How it is tested:**

| Arm | Configuration |
|---|---|
| Dense LoRA | 1 adapter, r=32 |
| MoE-LoRA | 4 experts, top-2, shared frozen base, load-balance loss-free |
| Conformal hard routing | 2 adapters, hard-assigned per study by the triage decision ("normal" / "abnormal") |
| MoE-LoRA + Keep Routing | Same as arm 2, with DeepSeek-V3.2's routing replay |

**Metric that decides it:** worst-1 and worst-3 held-out drop, rare-finding (pneumothorax, nodule,
fracture) recall, and average CRIMSON. A negative result on average quality with a positive result on
retention is a publishable finding.

**A trap.** Do not evaluate MoE by total parameter count. Report **active** and **trainable** parameters
separately, or a 4-expert MoE looks four times bigger while using the same compute per token.

---

## 4. What to implement, in order of return

| # | Change | Effort | Expected return |
|---|---|---|---|
| 1 | 2B writer instead of 4B, same recipe | none (config) | Fits 24 GB with room; the paper's "smaller" claim becomes measurable |
| 2 | 32 visual tokens, 3×3 pixel-unshuffle on the RAD-DINO grid | low (~10 lines) | 9× fewer visual tokens, shorter rollouts, no new parameters |
| 3 | Distil the 0.8B writer with AdaOPD weighting, not plain OPD | medium | The "small model for trivial cases" claim, and plain OPD is a known failure |
| 4 | Routed LoRA experts + Keep Routing | medium | The retention claim (H8) |
| 5 | Head-only sub-tasks (view, quality, devices, follow-up flag) | low | "Small models for trivial tasks", near-zero cost |

**Pixel-unshuffle detail.** DeepSeek-V4.1-Flash folds each 3×3 neighbourhood into channels before the
projector [R23]. On a 37×37 RAD-DINO grid that is a 9× token cut and it adds no parameters beyond the
projector we already train. It is simpler than a learned convolutional compressor, so try it first.
**Caveat:** a 9× cut on chest X-ray has never been tested. Nodules and lines are small; measure
per-finding recall, not just RadGraph F1.

---

## 5. What is still unmeasured

- No MoE report generator has beaten a dense one at equal active compute on any chest X-ray benchmark.
- Adapter-MoE retention is measured on classification (MedQwen's 23 datasets include report generation,
  but the forgetting metric is classification-focused).
- MoE + LoRA + GRPO on one GPU has no published run.
- Whether the 0.8B writer's queue is large enough to matter depends on the normal/abnormal split in the
  target population, which is unknown until the triage gate is run on real data.
