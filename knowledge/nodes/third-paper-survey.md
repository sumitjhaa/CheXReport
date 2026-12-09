# Third-paper survey: RL report generation, December 2026

> **Superseded thesis (2026-12-08):** the paper's thesis is now in [[decision-aware-thesis]]. The round-1 design below is background.

**Where it is.**
- Start at `research/README.md`.
- The memo is `research/reports/RL radiology report generation survey.md`: §4 is the design, §8 the open questions, §9 every paper.
- The eight theme logs (A to H) are in `research/research_notes/RL radiology report generation survey/`.

**How the facts below are known.** On 2026-12-07, research agents opened each kept paper at its source page. The IDs in brackets point to those notes. I have not re-checked the papers myself, and the notes' UNVERIFIED marks still stand.

## Decisions (agreed with the user, 2026-12-07)
- "Prescription" means next-step advice (follow-up imaging, tests, referrals) for a clinician to approve. Never medication.
- The compute budget is unknown, so the design targets one 24 GB GPU and shows how it scales up.

## Findings that change the design
- RL-ACRGNet's IU-Xray BLEU-4 of 0.276 is above every standard-split result in the notes (at most 0.209), so re-implement it on the same splits rather than quote it [A, B].
- Its MIMIC-CXR BLEU-2 (0.258) about equals the ReXrank leaders (0.259–0.271), so word overlap no longer separates models. Lead with clinical metrics [B].
- Under FDA's January 2026 CDS guidance, software that analyses an image is a device. Advice shown to clinicians must be produced from the signed report text [H2].
- Chest X-ray findings co-occur, so the conformal repo's independence results (the product law for the worst class, the Šidák δ_g) do not hold. Use a union bound or Learn-then-Test, and read an empty set as "No Finding" [G].
- CheXbert agreement does not track radiologists (ρ = −0.126, against 0.700 for GREEN), so do not define an "acceptable report" by CheXbert [G2].
- On adults, frozen RAD-DINO beats frozen ImageNet DenseNet-121, 92.26 against 77.60 macro-AUROC [E2]. Keep the patch tokens, because pooled features lose small lesions [E3].
- RL forgets far less than SFT, but averages hide the collapse of a single skill. Report the worst drop on held-out tasks [F3, F4].
- MoE has weak evidence for this task: treat it as an ablation, not a headline claim [B, F].

## Round 5 (2026-12-08) — coverage, not design
Ten 2026 competitors, ten classical baselines and five base-algorithm primary sources were added to the log
(149 entries, 125 in the bib, 95 PDFs on disk, all 25 new ones fetched). What changed is not the thesis but
which claims survive: see [[rrg-competitors-2026]], [[rrg-baseline-genealogy]], [[rl-base-algorithms]] and
[[technique-integration]]. The single most consequential addition is the 2026 controlled audit that finds
post-training can raise accuracy while lowering image sensitivity — so a representation control and an
image-sensitivity measure are now mandatory in the evaluation.

## Open
- Compute budget.
- Target venue.
- Ask the supervisors for RL-ACRGNet's missing details: splits, beam size, λ, margin γ, curriculum schedule.
