# RL-ACRGNet, reproduced on IU-Xray (Kaggle T4, 2026-12-08)

> **In one sentence:** the paper's direction reproduces (RL improves the writer and attention helps), but the size of its gains does not. Our final BLEU-4 is 0.172, not 0.276, which is in line with the rest of the field.

Code: [`reproduce/rl_acrgnet.py`](../../reproduce/rl_acrgnet.py). Numbers: [`reproduced/results_iu_xray_2026-12-08.json`](reproduced/results_iu_xray_2026-12-08.json). Run: one Kaggle T4 session, 85 minutes for all three variants.

## Terms
- **BLEU-n:** the share of the reference's n-word phrases that the generated report repeats (0 to 1).
- **ROUGE-L:** the longest shared word sequence, scored as an F-measure.
- **METEOR:** word matching that rewards recall.
  - The *official* METEOR 1.5 (pycocoevalcap, used by most IU-Xray papers) also matches stems and synonyms and down-weights function words.
  - Our *simple* version matches exact words only, with α = 0.9, β = 3, γ = 0.5 (NLTK's defaults).
- **CIDEr:** n-gram agreement weighted by rarity, so common boilerplate counts for little.

## Results (test split, 734 studies)

| Variant | BLEU-1 | BLEU-4 | ROUGE-L | METEOR (simple) | METEOR (official) | CIDEr |
|---|---|---|---|---|---|---|
| BASE (cross-entropy only) | 0.395 | 0.129 | 0.342 | 0.320 | 0.158 | 0.289 |
| BASE + RL, no attention | 0.451 | 0.147 | 0.372 | 0.361 | 0.183 | 0.261 |
| BASE + RL + attention | 0.481 | 0.172 | 0.385 | 0.391 | 0.195 | 0.236 |
| *Paper, final model (Table I)* | *0.592* | *0.276* | *0.518* | *0.384* | – | *not reported* |
| *Paper, BASE (Table II)* | – | *0.114* | *0.358* | *0.247* | – | – |

## What this shows
1. **The direction holds.** RL adds +0.043 BLEU-4 and +0.043 ROUGE-L over BASE, and attention adds +0.025 BLEU-4 over the no-attention RL model.
2. **The magnitude does not.**
   - BASE matches the paper (0.129 vs 0.114 BLEU-4), so the gap opens at the RL step: the paper's RL gain is +0.162 BLEU-4 against our +0.043.
   - The paper's final scores sit above everything published on IU-Xray. R2Gen reports 0.165 BLEU-4 and 0.371 ROUGE-L. On the R2Gen split, the best ReXrank BLEU-2 is 0.368 (UniRG-CXR), against the paper's 0.447. Both facts come from `research/research_notes`.
   - The protocol details that could explain this are missing from the paper (its item 10 in [EXPLAINED §8](EXPLAINED.md#8-reading-it-critically)): the split, the metric code, and the RL settings.
3. **Its METEOR is probably not the official one.** The paper's 0.384 sits next to our simple METEOR (0.391), and far from the official score for the same reports (0.195). It should not be compared with papers that report the official METEOR.
4. **RL raised BLEU but lowered CIDEr** (0.289 → 0.236). Rewarding n-gram overlap (r₂) pushes the writer toward common phrasing. This fits EXPLAINED §8 items 3–4. No clinical metric was run, so whether the findings got better is still unknown.

## How our run differs from the paper (each choice is a constant in the code)
- **Split:** a seeded 70/10/20 split by report over the 3,666 studies that have a frontal image (Nguyen et al.'s split is not public). Text is findings + impression, lower-cased.
- **Encoder:** a frozen DenseNet-121 (1,024 features per view), because the paper's 1,536 matches no DenseNet.
- **Training length:** early stopping (38 writer epochs; 14 reward-network epochs), then 6,000 RL steps with a one-word-per-100-steps curriculum. Lookahead beam B = 3, with λ = 0.5 picked on validation.

## Next
- Run CheXbert-label F1 and RadGraph F1 on these reports, using the scorers in `research/smallrl/smallrl.py`, to test item 4 clinically.
- Re-run on the R2Gen split, findings only, for a like-for-like row in the small-model study.
