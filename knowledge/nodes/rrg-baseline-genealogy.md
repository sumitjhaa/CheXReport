# The classical RRG baseline genealogy: what a main table must contain, and two citation traps

**How this is known.** Identifiers were confirmed on 2026-12-08 by opening `arxiv.org/abs/<id>` (or the ACL
Anthology page) and matching the title. Mechanisms are from those abstracts. **Every performance number
here is second-hand**: it is quoted from the table named beside it, never from the paper itself, and the
note says which. Numbers not quoted were not verified, and that is deliberate — a copied number with the
wrong preprocessing is worse than a blank cell.

## The ten rows

| ID | Model | arXiv | Mechanism a CXR paper inherits from it |
|---|---|---|---|
| Z1 | **R2Gen** (EMNLP'20) | 2010.16056 | relational memory in the decoder; the findings-only evaluation convention |
| Z2 | **R2GenCMN** (ACL'21) | 2204.13258 | a shared image–text memory: align before you generate |
| Z3 | **M2TR** = progressive transformer (Findings EMNLP'21) | 2102.09777 | image → global concepts → text, curriculum-style |
| Z4 | **KiUT** (CVPR'23) | 2306.11345 | clinical knowledge guiding which visual regions are used |
| Z5 | **METransformer** (CVPR'23) | 2304.02211 | multiple learnable **expert tokens** in encoder and decoder |
| Z6 | **PPKED** (CVPR'21) | 2106.06963 | posterior (disease) + prior (graph) knowledge, distilled into the generator |
| Z7 | **AlignTransformer** (MICCAI'21) | 2203.10095 | predict disease tags, then align regions to tags hierarchically |
| Z8 | **CoFE** (ECCV'24) | 2407.14474 | counterfactual image/report pairs + contrastive learning |
| Z9 | **X-REM** (MIDL'24) | 2303.17579 | retrieval-based reporting from an image–text match |
| Z10 | **RGRG** (MedIA'23) | 2112.15011 | learned knowledge base + text-guided visual alignment |

## Why the list matters more than any row

A report-generation main table without R2Gen, R2GenCMN, M2TR, KiUT and METransformer is rejected on
coverage grounds whatever the method. These rows are the **genealogy**, so each one is also the sentence
that says "ours is not the first to do X":

- finding heads ← Z6 PPKED, Z7 AlignTransformer
- two-stage findings-then-text ← Z3 M2TR
- multi-expert ← Z5 METransformer (and this is the baseline the routed-LoRA MoE arm must beat — a *token*
  ensemble is nearly free, so routed experts have to earn their parameters)
- retrieval / priors ← Z9 X-REM
- knowledge-guided regions ← Z4 KiUT
- aligned projector ← Z2, Z10

## Two traps, both real

1. **"CoFE" is *CounterFactual Explanations* (ECCV 2024)**, not "contrastive feature-level evidence fusion".
   The wrong expansion circulates in second-hand tables and would have been cited wrongly here.
2. **"M2TR" in RRG tables is Nooralahzadeh's progressive transformer**, not the deepfake-detection paper of
   the same acronym. Check which one a table means before copying its row.

## Known second-hand numbers (and their sources)

- R2Gen: IU-Xray CIDEr 0.398 / BLEU-4 0.165 / ROUGE-L 0.371 / METEOR 0.187; MIMIC-CXR CIDEr 0.253 /
  BLEU-4 0.103 / ROUGE-L 0.277 / METEOR 0.142 — **as tabulated in CoFE, ECCV 2024, Table 1**.
- PPKED: IU 0.351 / 0.168 / 0.376 / 0.190; MIMIC 0.237 / 0.106 / 0.284 / 0.149 — **CoFE Table 1**.
- RGRG: MIMIC CIDEr 0.495 / BLEU-4 0.126 / ROUGE-L 0.264 / METEOR 0.168 — **CoFE Table 1**.
- KiUT: MIMIC BLEU-4 0.113 / ROUGE-L 0.285 / RadGraph-F1 0.321; METransformer 0.124 / 0.291 / 0.311;
  CoFE 0.125 / 0.304 / 0.405 — **as tabulated in MLRG, arXiv 2502.20056, Table 2**.

**Rule.** Quote these with the tabulating paper named, or re-run. Never mix a standard-split number with a
ReXrank 1/RadCliQ-v1 number in one column, and never present a second-hand number as if it were re-run.

## Practical recipe

Re-run three on the project's own split — R2Gen, R2GenCMN, METransformer (all have usable released code) —
and quote the other seven with protocol labels. That is enough coverage for a reviewer and a week of work,
not a month.
