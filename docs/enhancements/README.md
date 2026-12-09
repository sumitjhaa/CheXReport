# Third-paper enhancements: December 2026 research round

A separate, self-contained round. It does not change `papers/`, `research/`, `reproduce/` or `docs/crrgn/`.
It reads them, audits them, and adds the newest literature.

**Why this folder exists.** The user asked four things:
1. check the whole repo and the paper;
2. say what is missing and where the gaps are;
3. research at least 30 new papers on RL and related techniques that can land the third paper;
4. write a memo, so the next session does not have to search again.

## Read in this order

| # | File | What it answers |
|---|---|---|
| 1 | [`1-GAP-AUDIT.md`](1-GAP-AUDIT.md) | What is broken or missing in the repo and in the paper, ranked by cost. |
| 2 | [`2-RESEARCH-LOG.md`](2-RESEARCH-LOG.md) | 45 papers found in this round, each with method, number, source link and use. |
| 3 | [`3-TECHNIQUE-MATRIX.md`](3-TECHNIQUE-MATRIX.md) | For every technique: adopt, adapt, test or reject, and the test that proves it. |
| 4 | [`4-MEMO.md`](4-MEMO.md) | The short memo: what changed, what the third paper now claims, what is still unproven. |
| 5 | [`5-PLAN.md`](5-PLAN.md) | The work in order, with the file each step touches. |
| 6 | [`6-ROUND-7.md`](6-ROUND-7.md) | The second sweep: cheap-RL hardware, reward hacking, preference baselines, test-time selection, metric validity, data traps, priors and fairness. |
| 7 | [`7-ROUND-8.md`](7-ROUND-8.md) | The third sweep: seed variance and the random-reward control, simple baselines, decoding-time gains, merging, and the newest objectives. **Read §1 first — it changes the study design.** |
| 8 | [`8-ROUND-9.md`](8-ROUND-9.md) | The fourth sweep: correction to the "no RL under 1B" claim, negation/laterality/structured-choice gaps. |
| 9 | [`9-ROADMAP-PIPELINE.md`](9-ROADMAP-PIPELINE.md) | The roadmap and pipeline: goal, stages, techniques coded vs planned, Kaggle plan, order of work. |
| 10 | [`10-ARCHITECTURE.md`](10-ARCHITECTURE.md) | The full end-to-end architecture: data flow, components, RL loop, config knobs, jargon glossary. |

## The one-screen result

- **The paper on disk is the wrong paper.** `research/paper/` is the decision-aware MIMIC-CXR draft. The
  chosen thesis (`PROGRESS.md`, 2026-12-08) is the small-model RL study on IU-Xray and Kaggle. The draft
  has 204 `\tbd` placeholders and needs MIMIC-IV and PhysioNet access that is not confirmed.
- **No result exists yet.** The repo has code, tests and probes, and zero measured numbers for the study.
  The blocking item is the T4 fp16 `inf` problem, not the writing.
- **The gap in the literature is real and now checkable.** No 2025–2026 RL-for-CXR-report paper found in
  this round runs under 1B parameters. The smallest verified RL runs are 2B (BoxMed-RL) and 3B (OraPO,
  RadHiera, DiTPO, EditGRPO, UR²-MLLM). The sub-1B slot is open.
- **45 papers are logged, plus 30 more in round 7.** 20 of the first 45 change a design choice; 6 change
  an evaluation choice; 3 threaten an existing claim. Round 7 adds the guards: a measured reward-hacking
  risk on our own reward, two missing baselines, a wrong headline metric, and cheaper ways to fit the T4.

## How the findings were checked

- Every paper in `2-RESEARCH-LOG.md` was found on the web on **2026-12-09** and has its URL in the entry.
  Method and numbers come from the abstract or the HTML page, **not** from the full tables, unless the
  entry says otherwise. Treat every number as *reported by the paper*, not *reproduced*.
- The repo facts come from reading the files listed in each section of `1-GAP-AUDIT.md`.
- Nothing here was trained or run.

## Rules carried over

1. A number is quoted with its source and its protocol.
2. `D_design` tunes, `D_cal` sets thresholds, `D_test` is opened once.
3. A reward metric is never a headline metric (the firewall).
4. A `\tbd` is filled by a script, never by hand.
