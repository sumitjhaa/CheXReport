# PROGRESS (not committed)

**Goal (2026-12-08):** small-model RL study for CXR report generation: which 2025–26 RL methods let a <1B writer, trained on free Kaggle T4s, match 2–8B models on clinical accuracy; does RL improve seeing or only wording. Target: IEEE journal. Design: `research/smallrl/DESIGN.md`; wiki `small-model-rl-study`.

**Decisions (user, 2026-12-08):** thesis = small-model RL study (decision-aware dropped); IU-Xray on Kaggle now, MIMIC later on this Mac only (PhysioNet access unconfirmed); ReXrank external test (email; needs the user's OK); IEEE journal. Local AI for volume work; unload LM Studio models after use (memory).

**Built and tested (2026-12-08)**
- `research/smallrl/smallrl.py`: data (R2Gen split, findings), RAD-DINO cache, writer (projector + LoRA), SFT, RL loop (7 methods in `ALGOS`, 4 optimiser steps per rollout batch, GDPO reward mix, SFT model as KL reference), CheXbert/RadGraph scorers (batched; package code read), NLG metrics, bootstrap CIs, floors, seeing checks. `SMOKE=1 STAGE=sft|rl` runs locally.
- Tests: `research/smallrl/tests` 38 pass (losses vs spec, data views, GDPO, floors). `reproduce` 13 pass.
- `research/smallrl/data/iu_r2gen_split.json`: 2,069/296/590 uids (text = findings, verified vs Kaggle CSV).
- `research/smallrl/kaggle_job.py OUT STAGE=sft|rl ALGO= REWARD= SEED=`: job folder; push with `kaggle kernels push -p OUT --accelerator NvidiaTeslaT4`.
- Kaggle CLI: scratchpad venv; `kaggle quota` shows 0.53/30 GPU-h used (refresh 2026-12-12). Without `--accelerator` runs sat QUEUED 2+ h (P100 retired); re-pushed with T4 at 20:45 IST.

**Done 2026-12-09:** RL-ACRGNet reproduced (`papers/3-rl-acrgnet/REPRODUCED.md`). M0 spike v2 read: SmolLM2 inf on the T4, scorers broken under transformers 5. Pinned transformers 4.57.6, and both scorers were verified on known sentences. `PRECISION` setting added (fp16 / fp32w / fp32); NLL is NaN-safe; METEOR hang fixed; image decoding runs on all CPUs. The `fp16_probe.py` result on the Mac is in the wiki. Committed and pushed: branch `smallrl-study` on GitHub (7 commits; the user asked).

**Running:** Kaggle `smallrl-probe-t4` (watcher). Mac smoke test of both stages (`SMOKE=1`, tests the threaded encoder).

**Next**
1. Read the probe: which precision is finite and its cost per decoder → set the `PRECISION` default and decoder; budget the RL runs (30 GPU-h/week).
2. Push the SFT job (STAGE=sft) → floors + SFT numbers; then the RL runs (7 methods × 3 seeds), reward ablation, size curve.
3. Rewrite the paper (`research/paper/`) around the study; add the recent citations.

**Done 2026-12-09 (round 6):** repo and paper audited; 48 new papers logged in `docs/enhancements/` (gap audit, technique matrix, memo, plan). Two gaps stand out: `research/paper/` is still the old decision-aware draft, and `smallrl` and `freebuff` share no code. Cheapest next changes: set-distance reward, density-aware reward aggregation, DoRA adapter, retention audit, conformal bridge with a per-site check.

**Round 8 (2026-12-09):** statistics question raised. 30-run study says the RL-objective ranking is inside seed noise at 1.5B, and a random reward gave +21.4 points. So: random-reward control mandatory, 3 methods × 10 seeds for the ranking (7 × 1–3 for screening), RFT and self-distillation as baselines, one contrastive-decoding arm, adapter merge for retention, RA-RRG baseline. Files: `docs/enhancements/`.

**Open:** PhysioNet access. Merge `smallrl-study` into main? "Get papers online" might also mean downloading the cited PDFs (freebuff has 95 of 125 locally).
