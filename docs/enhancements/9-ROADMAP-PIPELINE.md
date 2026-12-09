# Roadmap and Pipeline: Small-Model RL for Chest X-Ray Report Generation

This file is the working roadmap. It lists what we build, why, in what order, and which paper or method drives each step. Read this before starting work.

## 1. Goal

Build a study that trains small (under 1 billion parameters) models to write chest X-ray reports. Train them with reinforcement learning. Run on free Kaggle T4 GPUs. Produce a paper.

The open question is narrow: the 2025-2026 group-RL family (GRPO, DAPO, Dr. GRPO and others) is untested under 1 billion parameters. CheXmate-RRG24 and CheXmate-ED are 0.2 billion parameter models trained with SCST, but they predate that family. We test whether the newer methods help at small size, and which of them do.

## 2. Dataset and model

- Dataset: IU-Xray (Indiana University chest X-rays), R2Gen split. Loaded by `research/smallrl/smallrl.py`.
- Encoder: frozen RAD-DINO, cached to disk. It does not train.
- Writer: a sub-1B language model with a small projection head. Loaded by `base.build_writer()`.
- Scorers: CheXbert and RadGraph. `v2/scorers.py` picks `radgraph` (smaller) by default to save GPU memory.
- Precision: fp16 on T4.

## 3. End-to-end pipeline

Each run is one stage. Stages are chosen by the `STAGE` env var. Each stage writes one JSON record that carries its settings.

1. `checks` - six assertions, no data, no GPU. About 10 seconds. Confirms the math of rewards, advantages and mixing.
2. `canary` - end-to-end smoke on real data: features, one SFT epoch, two RL steps, one evaluation. Measures seconds per RL step and peak GPU memory. This number sets the whole budget.
3. `sft` - supervised fine-tuning of the writer on report text.
4. `rft` - rejection-sampling fine-tuning. Generate many reports, keep the best, train on them.
5. `rl` - group reinforcement learning. Seven objectives available: grpo, drgrpo, dapo, gspo, cipo, reinforce++, shrink.
6. `seeds` - reads every JSON in the output folder and prints a seed table (mean, s.d., n, range).

The entry point is `research/smallrl/v2/entry.py`. The canary is `research/smallrl/kaggle_v2.py`.

## 4. Techniques already coded

Twelve items are in the code today.

| # | Technique | Paper | File |
|---|---|---|---|
| 1 | Set-distance reward between report sentences | 2606.00440 | `v2/rewards.py` (`set_similarity`) |
| 2 | Random-reward control, deterministic in study id | 2506.10947 | `v2/rewards.py` (`Book`, `random`) |
| 3 | Density-aware reward mixing (DARA), beside GDPO | 2610.00574 | `v2/rewards.py` (`mix`) |
| 4 | Entity-stuffing length guard | 2607.10147 | `v2/rewards.py` (`stuffing_penalty`) |
| 5 | Shrinkage baseline beside group mean | 2511.03710 | `v2/algos.py` (`advantages`, `shrink`) |
| 6 | Seven RL objectives, shared loss shapes | group-RL family | `v2/algos.py` |
| 7 | Rejection-sampling baseline (RFT) | 2610.25812, 2609.18600 | `v2/drivers.py` (`train_rft`) |
| 8 | Audit curves per RL step | 2512.10691 | `v2/drivers.py` (`train_rl`) |
| 9 | Seed table: mean, s.d., n, range | 2612.04560 | `v2/evals.py` (`seed_table`) |
| 10 | Six unit checks, no data, no GPU | - | `v2/checks.py` |
| 11 | Scorer with a memory-safe model choice | - | `v2/scorers.py` |
| 12 | One stage per run, one JSON record | - | `v2/entry.py` |

## 5. Techniques planned but not coded

Seven items are specified with a file and a test. None is written yet.

| # | Technique | Paper | Where it goes | Status |
|---|---|---|---|---|
| 1 | DPO and KTO baselines | 2410.07025 | `v2/algos.py` | not started |
| 2 | Contrastive decoding and section forcing | 2509.23379, 2604.10410, 2507.17234 | `base.generate` | not started |
| 3 | Retention audit, worst-1 drop | 2607.12048 | new held-out text set | not started |
| 4 | Omission-aware labels (omitted finding is unlabelled, not negative) | 2608.05341 | scorer labels | not started |
| 5 | Adapter merge or checkpoint soup | 2607.22039 | end of training | not started |
| 6 | QA-style primary metric | 2606.15037 | `v2/evals.py` | not started |
| 7 | Conformal bridge to `docs/crrgn/code/conformal_decision.py` | - | new module | not started |

Items 2, 3 and 4 need new code. Items 5 and 6 need a decision about the paper headline.

## 6. Papers cited only, by design

About 100 of the 119 papers are background, comparisons or warnings. They belong in related work, not in this pipeline. Examples:

- Priors and longitudinal reporting need MIMIC (we use IU-Xray).
- MoE backbones do not fit a T4.
- Model-merging theory is background for item 5 above.
- Fairness audits are out of scope for this study.

The full list is in `docs/enhancements/2-RESEARCH-LOG.md` and `docs/wiki/papers/INVENTORY.md`.

## 7. Kaggle run plan

- Credentials: `~/.kaggle/access_token`, CLI at `~/.venvs/kaggle/bin/kaggle` (2.2.5).
- GPU hours: 30 per week, refresh 2026-12-12.
- Kernel slug must equal the metadata title, or Kaggle renames it.
- Canary env: `STAGE=canary MAX_STUDIES=32 SFT_EPOCHS=1 BATCH_SFT=2 MICRO=1 MAX_NEW=64 B_STUDIES=4 GROUP=4 RL_STEPS=2 EVAL_BATCH=4 REWARD=setdist+chexbert+radgraph ALGO=dapo PRECISION=fp16 RADGRAPH_MODEL=radgraph`.
- Watcher: `scripts/kaggle_watch.sh` prints only status changes and exits on timeout.
- Stop the session when not in use to save GPU hours. Save session tokens.

## 8. Paper gaps

- `research/paper/` is still the old decision-aware MIMIC draft with 212 `\tbd` placeholders.
- The thesis needs to change from the old one to the small-model RL study.
- PhysioNet access is unconfirmed.
- No measured number exists yet. The canary result is the first number.

## 9. Order of work

1. Wait for the running canary to finish. Read its JSON record. Record seconds per RL step and peak memory.
2. If it errors, fix the cause (likely scorers on CPU or lower batch), re-push.
3. Size the real grid from the canary number: 3 methods times 10 seeds for ranking, 7 methods times 1-3 seeds for screening.
4. Push the last local commit.
5. Launch the SFT data run.
6. Add the seven missing techniques one at a time, each with its check.
7. Rewrite the paper draft around the measured results.

## 10. Files to read first

- `docs/enhancements/README.md` - index of the research folder.
- `docs/enhancements/4-MEMO.md` - the memo with two addenda.
- `docs/enhancements/5-PLAN.md` - the plan.
- `research/smallrl/v2/README.md` - the v2 module guide.
- `research/smallrl/smallrl.py` - the tested engine.
- `PROGRESS.md` - the running progress log (untracked on purpose).