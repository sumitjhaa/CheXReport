# The decision-aware thesis (proposed 2026-12-08, SUPERSEDED the same day)

**Where it is.** `research/reports/Decision-aware RL for actionable reports.md`. §0 is the summary, §3 the reward, §6 the conformal layer and §9 what was cut. The evidence trail is `research/research_notes/Decision-aware RL novelty check/novelty-check.md`.

**Status: superseded on 2026-12-08.** Once the work had to run on Kaggle, the user chose a small-model RL study instead ([[small-model-rl-study]]). Why: MIMIC may not go on Kaggle, and IU-Xray has only ~372 reports with a next-step sentence (9.7%, regex upper bound), enough for one binary action class, not eight. Keep this note for the idea's evidence trail; it was accepted earlier the same day, when the user asked for the paper to be written on it. The draft is in `research/paper/` ([[paper-draft]]). Freebuff's round-5 framing ("reward firewall + GDPO normalisation") survives inside it as the firewall rule and Eq. 4.

## The thesis
- A report is good when a reader who sees only its text would take the same next step as from the radiologist's report.
- **Contributions:**
  - the actionability gap, measured by a text-only decision reader;
  - RL with a decision-consistency reward R_dec;
  - next-step recommendations from the report text, with a conformal bound on missed actions per action class.

## Why the thesis changed (how each fact is known)
- **Conformal guarantees for CXR report generation are published:** RadFlag 2411.00299, CONRep 2602.03910, SCoRE 2603.24704, and 2611.10288. Known from web search results on 2026-12-08, plus the SCoRE PDF title check. The papers themselves were not opened.
- **CXRMate-2 (2604.18967) already combines a small model, priors and GRPO.** Abstract read in the PDF on 2026-12-08.
- **No paper writes next steps from a CXR, rewards decisions, or bounds missed actions.** This rests on 7 web searches, the 221-paper index and freebuff Y1–Y10. A negative result: re-check before submission.

## Facts that are easy to get wrong
- **The decision reader must read stripped text,** with the recommendation and communication sentences removed. Otherwise the writer earns R_dec by appending "CT recommended".
- **Routing guarantee:** P(sent to the small writer | the study needs action a) ≤ α_a. It holds because routing requires every action score to be below its threshold. It is relative to written labels, not outcomes.
- **A0 means "nothing written", not "nothing needed".**
- **R_dec sums over A1–A8 only.** Scoring A0 as a class counts every invented action twice ("A0 missed" plus invented), which breaks the 3:1 miss-to-invention ratio. Found while checking a local critique on 2026-12-08; the critique's own bound arithmetic was wrong.
- **freebuff's `conformal_decision.py` needs no code change for actions.** `FindingBands` and `StudyGate` take any (N, K) score matrix. Checked by reading the signatures on 2026-12-08; not run, because pytest is missing for Python 3.15.
- **"Prescription" in a title reads as drugs to clinicians.** Prefer "next-step recommendation".

## Unverified
- Prevalence of written recommendation and communication sentences in MIMIC-CXR. Milestone M0 measures it, and it decides which action classes survive.
- The "LoRA Without Regret" rank-1 claim for RL. It comes from memory of a 2025 blog post.
