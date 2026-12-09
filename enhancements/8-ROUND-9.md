# Round 9: the correction, and three narrow gaps

Two searches: the three axes nobody had checked, and every published small report generator. One finding
**corrects a claim this folder repeated three times**.

**How this was checked.** Web, 2026-12-09, with links. Numbers are the papers' own.

---

## 1. CORRECTION: a sub-1B RL report generator does exist

Rounds 6, 7 and 8 all say "no verifiable 2025–2026 RL paper for chest X-ray reports runs under 1B
parameters". **That is wrong.** The CXRMate family does, and it predates 2025.

| System | Size | Training | Headline | GPU |
|---|---|---|---|---|
| [CXRMate-RRG24](https://aclanthology.org/2024.bionlp-1.8.pdf) (BioNLP 2024) | **0.2B** (UniFormer-B + 6-layer decoder) | SFT, then **EAST = entropy-augmented SCST** with a RadGraph reward | CheXbert-F1 **59.18 / 57.73**, RadGraph-F1 **29.46 / 27.01** (findings / impression, public test) | 1× H100 |
| [CXRMate-ED](https://aclanthology.org/2025.acl-long.9.pdf) (ACL 2025) | **0.2B** | SFT → **SCST** with CXR-BERT + BERTScore + ARN reward | GREEN 0.327, RadGraph 0.223 (one protocol); GREEN 0.518 (PSB-2026 protocol) | not stated |
| [CPVB-RG](https://arxiv.org/html/2610.28289) 2610.28289 | **82M decoder** | **SFT only**, no RL | F1RadGraph **0.2847**, VLScore 0.6692; beats MAIRA-2 7B | 1× A100 |
| [DRRG](https://arxiv.org/html/2608.24105) 2608.24105 | **Qwen3-0.6B** diffusion LM | SFT only | CheXpert-F1 0.549, RadGraph-F1 0.281, GREEN 0.360 | 2× RTX 5090 |
| [ESC-RL](https://aclanthology.org/2026.acl-long.1718.pdf) (ACL 2026) | not stated (non-LLM encoder–decoder, likely <1B) | evidence-aware group RL | RadGraph 0.307, CheXbert 0.295, GREEN 0.537 | ~20 h, 2 GPUs |
| [CXRG-SVLM](https://www.nature.com/articles/s41598-026-77203-3) | 1.99B loaded, 38.1M trainable | 4-bit QLoRA SFT | entity P/R/F1 0.17/0.31/0.21 | **1× T4, 3.19 h** |

**What survives, and what the paper must now say:**

- Dead: "no RL report generator under 1B exists."
- Alive: **no one has run the 2025–26 group-RL family (GRPO, DAPO, Dr. GRPO, GSPO, CISPO) under 1B with
  clinical rewards.** Every GRPO-era system is 3B–7B (OraPO, EditGRPO, UR²-MLLM, RadHiera, REVA-PO,
  MARL-Rad). The sub-1B systems use SCST or SFT.
- Alive and stronger: **CXRMate's 0.2B with SCST beats MAIRA-2 at 7B** — which is the thesis, already half
  published, so the paper must position against it, not around it.
- Also alive: no free-tier (Kaggle/Colab) training result with clinical metrics exists. CXRG-SVLM's T4 run
  reports rule-based entity F1 only.

**The honest headline becomes:** *the 2025–26 RL family has never been tested under 1B; CXRMate shows SCST
at 0.2B already competes; the question is whether the newer objectives and rewards add anything at that
size, and what they cost on free hardware.*

Table 1 must contain CXRMate-RRG24, CXRMate-ED, CPVB-RG and DRRG. Without them the paper looks uninformed.

---

## 2. Three axes checked, one real gap

| Axis | Status | Evidence |
|---|---|---|
| **Negation reward** for generated CXR text | **No paper found** | Negation appears only in audits (2609.19093 reporting-practice taxonomy) and in metrics. No RL reward targets it. |
| **Laterality reward** | Only indirect | MARL-Rad (2603.16876) builds left/right agents and reports laterality consistency, but never rewards it; CRIMSON (2603.06183) scores it post hoc. |
| **Uncertainty / hedging reward** | Covered | ConRad (2603.29492) rewards log-scoring-rule confidence; UR²-MLLM (2608.22217) audits hedging-marker rates; CURV (NeurIPS 2025) rewards uncertainty alignment. |
| **QA-metric reward** | Covered, not a gap | MedQPA-Gen (ACL Findings 2026, no arXiv) uses a QA score as the GRPO reward; OraPO (2509.18600) uses fact entailment. |
| **RL over a controlled vocabulary** (finding–location–certainty tuples, RadGraph/ACR schema) | **No paper** | Structured reporting exists as free text with headers (SRRG, CWIRCD 2604.10410) or as supervised discrete prediction (ProtoSR 2603.11938, Rad-ReStruct F1 34.4). RadHiera (2511.10065) constrains label *sets* but still writes free text. |

**The opening.** A policy over a discrete tuple space (finding, location, certainty, change) with rewards for
negation polarity, laterality consistency under a horizontal flip, and hedging calibration. The vocabulary
exists (RadGraph, Chest ImaGenome, Rad-ReStruct), the verifiers are cheap (CRIMSON, label sets), and it is
small enough for a T4. That is a fourth paper, not a section.

---

## 3. What to add to Table 1 now

| Row | Why |
|---|---|
| CXRMate-RRG24 (0.2B, SCST + RadGraph reward) | the closest and cheapest competitor; it defines the bar |
| CXRMate-ED (0.2B, SCST, GREEN 0.327) | the only sub-1B model with a GREEN number |
| CPVB-RG (82M, SFT, priors) | smaller than us, no RL; name the prior-study difference |
| DRRG (0.6B, diffusion, SFT) | smaller than us, different decoder family |
| CXRG-SVLM (T4, 3.19 h) | the only free-hardware training cost on record |

## 4. Corrections applied to earlier files

- `4-MEMO.md` §1 and §6b now carry the correction inline.
- `2-RESEARCH-LOG.md` §1 keeps its entries but the closing paragraph names CXRMate.
- `knowledge/nodes/third-paper-round-6.md` records the correction.

## What I could not verify

- CXRMate-2's small-decoder rows (Qwen2.5-0.5B, LLaMA-3.2-1B) look like pre-RL decoder selection, so they
  are not RL results.
- ESC-RL's parameter count is never stated.
- No arXiv id for MedQPA-Gen, CURV, RRG-DPO or APO; they stay venue-only.
- Cross-paper numbers are not comparable: CXRMate-ED scores RadGraph 0.223/GREEN 0.327 under one protocol
  and 0.187/0.518 under another.
