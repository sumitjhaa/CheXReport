# Novelty check for the decision-aware proposal (2026-12-08)

**Question.** Has anyone already done what [the proposal](../../reports/Decision-aware%20RL%20for%20actionable%20reports.md) claims?
1. Next-step recommendations generated from a chest X-ray.
2. An RL reward that asks whether a report leads to the right decision.
3. A conformal bound on missed *actions*.

**Verdict on 2026-12-08:** no paper found for any of the three. Re-run this check before submission; the field moves monthly.

## How it was checked

1. **Seven web searches**, listed below. Results were read as titles and snippets; papers were not opened unless marked.
2. **The 198 unique papers** in [`../../PAPER-INDEX.md`](../../PAPER-INDEX.md) (both logs, before freebuff's round 5).
3. **The 70 PDFs** in `docs/crrgn/papers/pdf/`. A local model wrote a structured summary of each paper, with flags. Every paper flagged "generates recommendations" and "chest X-ray report generation" was read by hand: there were 2, and both flags were wrong.
4. **Freebuff's round 5**, which ran in parallel: its ten 2026 competitors (Y1–Y10), read from their PAPER-LOG summaries.

## Searches and what they returned

| # | Query (shortened) | Closest results | Bears on |
|---|---|---|---|
| 1 | CXR report generation + follow-up recommendation + RL, 2026 | REVA-PO, BLIX-Ray, FiR-Rad (IEEE TMI 2026), MARL-Rad, EditGRPO, HERO: all RL for reports, none with recommendations | claim 1 |
| 2 | report generation + actionable next-step + guideline reward | CRIMSON (significance-graded *evaluator*), ESC-RL/GEAR (evidence rewards), MRG-R1, SDR, RadMatch | claims 1, 2 |
| 3 | decision-aware or task-based reward for report generation | RadHiera (severity reward, findings–impression consistency), CARE-X (GREEN-based reward), HERO, MRG-R1 | claim 2 |
| 4 | LLM follow-up recommendations, Fleischner adherence | Park et al. LREC 2026 (follow-up *detection*, 6,393 reports); GPT-4o standardising follow-up in oncologic CT/MRI (Sci. Rep. 2026); a deployed extraction agent | claim 1: text only, extraction, not generation |
| 5 | process reward model or value-guided decoding for reports | Sentence-level PRM (2510.23217): verification and reranking, AUROC 0.841 at 3B | lookahead (not a claim) |
| 6 | conformal risk control for report generation | RadFlag (2411.00299), CONRep (2602.03910), SCoRE (2603.24704), a clinical evaluation of conformal prediction (2611.10288): all bound sentences or findings | claim 3 |
| 7 | speaker/listener or downstream-reader reward for report generation | RadCliQ-, CheXbert- and RadGraph-based rewards only | claim 2 |

Freebuff Y1–Y10: DiTPO, ESC-RL, MARL-Rad, MRG-R1, BoxMed-RL, the GRPO-and-vision study, ConRad, DualRead, the SFT/GRPO audit, and RadVLM + GRPO. All of them reward findings, grounding or confidence. None writes next steps.

## What would overturn the verdict

- A paper that extracts recommendation sentences from MIMIC-CXR and trains a generator on them. This would hit claim 1. **Search terms for the re-check:** "recommendation generation" MIMIC-CXR; "follow-up" "report generation"; "actionable" "chest X-ray" generation.
- A reward built on a model that predicts clinical management from report text. This would hit claim 2.
- Conformal or Learn-then-Test applied to follow-up or triage decisions from images. This would hit claim 3; the nearest work here is triage with conformal guarantees.

## Gaps in this check

- Search snippets are not papers. The search-only rows above are unread.
- MICCAI 2026 and RSNA 2026 proceedings were not searched separately.
- Patents were not searched.
