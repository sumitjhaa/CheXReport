# Plan: the order of work

Ordered by what unblocks the most. Each step names the file it touches and the check that proves it.
Steps 1–3 cost no GPU time.

---

## Step 1 — Record this round (done in this round)

| | |
|---|---|
| Files | `docs/enhancements/*`, `docs/wiki/nodes/third-paper-round-6.md`, `docs/wiki/INDEX.md`, `PROGRESS.md` |
| Check | every link in the folder resolves; `PROGRESS.md` is under 30 lines |

## Step 2 — Settle the T4 precision question (one Kaggle run)

| | |
|---|---|
| File | `research/smallrl/fp16_probe.py`, job `smallrl-probe-t4` |
| Read | which of fp16 / fp16-no-reduction / fp32w / fp32 stays finite, and the seconds per decoder step |
| Then | set the `PRECISION` default in `smallrl.py`; write the cost per RL run into `PROGRESS.md` |
| Check | the probe log lists finite loss and non-zero reward for at least one setting on each of the three decoders |

**If nothing is finite on CUDA:** drop SmolLM2, use Qwen3-0.6B-Base as the small decoder, and say so in the
paper's setup section. This is a real result about free hardware, not a failure.

## Step 3 — Implement the four cheap code changes, with unit tests, before any GPU run

All four are testable on synthetic data on the CPU.

| # | Change | File | Test |
|---|---|---|---|
| 3a | Set-distance reward | `smallrl.py`, next to `reward_components` | a paraphrase with the same findings scores ≥ the current RadGraph term; a flipped finding scores lower |
| 3b | Shrinkage baseline | `group_advantages` | variance of the advantage falls on a 3-reward toy batch |
| 3c | Density-aware aggregation | `combine_rewards` | a 10:1 activity imbalance keeps the rare term's advantage non-zero |
| 3d | Length controller | `train_rl` | the length trajectory is bounded and matched-length scores are computed |

Keep the existing 38 tests green. Add one test per change; do not rewrite the loss.

## Step 4 — One SFT run, then one RL run (the go/no-go)

| | |
|---|---|
| File | `research/smallrl/kaggle_job.py` (`STAGE=sft`, then `STAGE=rl ALGO=dapo`) |
| Check | SFT beats both floors (most-common report, nearest-neighbour) on CheXbert-F1 and RadGraph | 
| Go/no-go | **Does RL beat SFT on a clinical metric?** If no, see `4-MEMO.md` §5 before spending more hours |

## Step 5 — Write the study paper, reusing the old draft

| | |
|---|---|
| New | `research/paper2/` or a branch of `research/paper/` (decide before editing: do not overwrite the decision-aware draft) |
| Reuse | §2 related work (add the 20 papers from `2-RESEARCH-LOG.md`), the TikZ system figure, the appendix proof style |
| Drop | MIMIC-CXR and MIMIC-IV as main data; the annotation study; the action-space tables |
| Fill | T1–T6 in `research/smallrl/PAPER-OUTLINE.md` from scripts only |
| Check | `check_paper.py` passes with `\tbd` counts falling, and no number is typed by hand |

## Step 6 — Connect the conformal module to the study scores

| | |
|---|---|
| File | new `research/smallrl/conformal_bridge.py`; imports `docs/crrgn/code/conformal_decision.py` |
| Work | take the finding head's cached per-finding scores, run `FindingBands.fit` on `D_design`, `classify` on `D_cal`/`D_test` |
| New this round | a **per-site** split of the test set, because per-class control breaks under site shift (2608.18193, 2606.20115) |
| Check | `docs/crrgn/code/test_conformal_decision.py` still passes; the bridge test shows the guarantee holds in-distribution and fails per-site without recalibration. **The failure is the result.** |

## Step 7 — The full method grid, in this order

Each row is one Kaggle job per seed. Stop the grid when the GPU-hours run out; the paper reports what ran.

1. `ALGO` ∈ {scst, rloo, grpo, drgrpo, dapo, gspo, cispo} × 3 seeds — the main table.
2. `REWARD` ∈ {chexbert, radgraph, set-distance, composite} × best algorithm.
3. `DECODER` ∈ {0.36B, 0.6B, 1.7B} — the cost curve.
4. DoRA vs LoRA at r=16.
5. Retention audit and adapter-scale sweep.

## Step 8 — Decide about MIMIC

Only if PhysioNet access is confirmed. It changes the venue, not the thesis. Until then, every claim is
IU-Xray + ReXrank external.

---

## What not to do yet

- Do not add a second generative model for normal studies. It needs the conformal gate to be safe, and
  that belongs to the paper that owns the guarantee.
- Do not implement the prescription module. It needs an annotated set that does not exist.
- Do not add more RL algorithms to the seven. Add the repairs as flags.
- Do not touch `research/paper/` until the study has numbers.
