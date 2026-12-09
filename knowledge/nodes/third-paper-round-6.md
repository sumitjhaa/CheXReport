# Round 6 (2026-12-09): the 48-paper audit, and what it changes

**Where it is.** All of it is in `enhancements-2026-12/`: `README.md` (index), `1-GAP-AUDIT.md`,
`2-RESEARCH-LOG.md` (48 papers), `3-TECHNIQUE-MATRIX.md`, `4-MEMO.md`, `5-PLAN.md`.

**How this is known.** The 48 papers were found on the web and read at their abstract or HTML page on
2026-12-09; each has its link in the log. The repo facts come from reading `research/paper/`,
`research/smallrl/smallrl.py`, `research/smallrl/DESIGN.md`, `PROGRESS.md` and the wiki. **Nothing was
trained or run in this round.**

## The four findings that matter

1. **The gap is confirmed, with one correction (round 9).** No 2025–2026 group-RL paper runs under 1B; the
   smallest GRPO-era systems are 2B (BoxMed-RL) and 3B (OraPO, RadHiera, DiTPO, EditGRPO, UR²-MLLM). **But
   a sub-1B RL generator does exist**: CXRMate-RRG24 and CXRMate-ED, both 0.2B, both SCST-trained, with
   CheXbert-F1 59.18 / RadGraph-F1 29.46 and GREEN 0.327. So the claim is "the new objectives are untested
   at this size", not "no RL below 1B". See `enhancements-2026-12/8-ROUND-9.md`.
2. **The reward should change.** Set-distance rewards (SDR, 2606.00440) beat token/entity F1 by +6.80
   BERTScore / +7.82 RadGraph / +4.45 CheXbert relative, and exact-match GRPO scored **below SFT** at 2B.
3. **Two papers say RL may not work at 0.6B.** S-GRPO (2504.20834) found full-token GRPO under LoRA failed
   to beat the base at 1.5B; Plasticity-vs-Rigidity (2601.06677) found a specialised Qwen3-0.6B collapses
   under RL. So the first RL run is a real go/no-go, not a formality.
4. **Per-class conformal control breaks under site shift.** 2608.18193: 7 of 12 organs exceed α after
   transfer. 2606.20115: pooled CRC violates coverage at 40% of institutions. Our guarantee needs a
   per-site audit, and the audit's failure is itself a result.

## Gaps in the repo, in one line each

- `research/paper/` is the **old** decision-aware MIMIC thesis, with 204 `\tbd`. It is not the chosen study.
- No measured number exists for the study. The blocker is the T4 fp16 `inf`, not the writing.
- `freebuff/` (conformal, MoE, prescription) and `research/smallrl/` (the study) share no code.
- `smallrl.py` has 7 RL objectives and no 2026 repair: no set-distance reward, no shrinkage baseline, no
  length controller, no DoRA, no retention audit, no conformal bridge.

## Round 7 (second sweep, same day)

`enhancements-2026-12/6-ROUND-7.md`: 30 more items on cheap RL hardware, reward hacking, preference
baselines, test-time selection, metric validity, data traps, priors and fairness. Six findings:

1. **The T4 has a 2026 answer.** QeRL fits 7B RL in 5.9 GB with NF4 weights; Unsloth ran Qwen3-4B GRPO on
a T4 at 13 GiB; Sparse-RL cuts rollout KV by 35–53%; Liger cuts peak memory 40%. The probe run must test
these, because they decide which decoders fit.
2. **Our reward is hackable, measured.** RadGraph-F1 alone drove length 207 → 93 and CheXbert 49.0 → 34.1;
CheXpert-F1 caused policy collapse. Log training reward, held-out judge, length and entity count together.
3. **DPO and KTO are missing baselines.** KTO beat DPO in one study, DPO collapsed in another.
4. **CheXbert must leave the headline.** RadEval finds it misaligned with expert error counts.
5. **Perplexity-based best-of-N is worse than plain sampling**; clinical or set-distance selectors give
+4% to +16% relative. One free evaluation row.
6. **CPVB-RG (82M) beats MAIRA-2 7B, but with prior studies.** Our claim must say "single-study setting".

## Round 8 (third sweep, same day) — the statistics problem

`enhancements-2026-12/7-ROUND-8.md`: 32 items on seed variance, simple baselines, decoding, merging and
the newest objectives. The headline finding:

1. **Seed noise is bigger than the method ranking.** A 30-run, 10-seed-per-method study found run-to-run
   variation exceeded between-method differences, and one KL choice moved a seed by 30 points. A random
   reward gave +21.4 points on MATH-500. Our 7 × 3 design cannot support a ranking.
   Fix: random-reward control (mandatory), 3 methods × 10 seeds for the ranking, 7 × 1–3 for screening,
   and a pre-registered minimum detectable effect.
2. **Simple baselines are missing.** RFT and self-distillation (1 GPU-hour vs 6–10) can match RL. One
   pre-registered study gives RL +10.9 pp over a tuned RFT; both belong in the table.
3. **Decoding is free score.** CCD +17% RadGraph-F1, CWCD +3.9, both training-free; section forcing is
   nearly free.
4. **Merging is the cheap retention fix.** RL adapters lose 7.1% when merged against 19% for SFT.
5. **A retrieval baseline (RA-RRG, 18 GPU-hours) is SOTA on IU-Xray CheXbert** and must be measured.

## The three cheapest changes, in order

1. `PRECISION` default from one probe run — unblocks everything.
2. Set-distance reward + density-aware aggregation, both unit-testable on the CPU.
3. DoRA flag and a retention audit (worst-1 drop) — one config line and 40 lines of evaluation.
