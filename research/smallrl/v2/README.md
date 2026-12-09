# v2: the study as small modules

`v2` is the same study as `../smallrl.py`, cut into small files and extended with the four things the
December literature sweep said a reviewer will ask for. `smallrl.py` stays the tested engine: data loading,
the frozen encoder, the writer, the clinical scorers and the metrics. `v2` owns the reward, the advantage
rules, the three training loops and the reporting.

Nothing in `../` is changed. A v2 run is comparable with an earlier run because the loss shapes are shared.

## Files

| File | Job | Lines |
|---|---|---|
| `config.py` | every knob, read once from the environment, frozen in one dataclass | 130 |
| `rewards.py` | reward terms (`chexbert`, `radgraph`, `setdist`, `unigram`, `random`), mixing (`sum`, `gdpo`, `dara`), the length guard | 160 |
| `algos.py` | advantage rules (seven objectives plus `shrink` and `random`) and the loss shape each uses | 80 |
| `drivers.py` | SFT, rejection-sampling (RFT), group RL, each with its own logging | 130 |
| `evals.py` | metrics, floors, seeing checks, and the seed table | 60 |
| `checks.py` | six assertions that run with no data and no GPU | 110 |
| `entry.py` | one stage per run: `checks`, `canary`, `sft`, `rft`, `rl`, `seeds` | 150 |

## What v2 adds, and why

| Addition | Source | Where |
|---|---|---|
| **Set-distance reward** between the sentences of two reports, instead of token or entity overlap | 2606.00440 | `rewards.set_similarity` |
| **Random-reward control**, deterministic in the study id | 2506.10947 | `rewards.Book` (`random`) |
| **Density-aware reward mixing** (`dara`), beside GDPO | 2610.00574 | `rewards.mix` |
| **Shrinkage baseline** (`shrink`), beside the group mean | 2511.03710 | `algos.advantages` |
| **Length guard** against entity stuffing | 2607.10147 | `rewards.stuffing_penalty` |
| **Rejection-sampling baseline** (`rft`) | 2610.25812, 2609.18600 | `drivers.train_rft` |
| **Seed table**: mean, s.d., n, range per setting | 2612.04560 | `evals.seed_table` |
| **Audit curves** per RL step: reward, length, words, per-term mean and activity, clip fraction | 2512.10691 | `drivers.train_rl` |

## Run it

```bash
# assertions only: no data, no GPU, about 10 seconds
python -m v2.entry STAGE=checks

# end-to-end canary on 64 studies: features, one SFT epoch, two RL steps, one evaluation
python -m v2.entry STAGE=canary MAX_STUDIES=64 RL_STEPS=2 B_STUDIES=8 GROUP=4 SFT_EPOCHS=1

# the real stages
python -m v2.entry STAGE=sft
python -m v2.entry STAGE=rft  REWARD=setdist+chexbert+radgraph
python -m v2.entry STAGE=rl   ALGO=dapo REWARD=setdist+chexbert+radgraph SEED=0
python -m v2.entry STAGE=seeds        # reads every JSON in OUT_DIR
```

On Kaggle:

```bash
python kaggle_v2.py /tmp/job STAGE=canary MAX_STUDIES=64
cd /tmp/job && kaggle kernels push -p . --accelerator NvidiaTeslaT4
```

## Still missing, and it blocks the paper

1. **Contrastive decoding and section forcing** (2509.23379, 2604.10410, 2507.17234). `base.generate` uses a
   plain `GenerationConfig`; there is no second decode and no section budget.
2. **Retention audit** (general-text NLL before and after RL, worst-1 drop). No held-out text set is wired in.
3. **Adapter merge / checkpoint soup** at the end of training.
4. **Omission-aware labels** (an omitted finding counts as unlabelled, not negative) - 2608.05341.
5. **QA-style primary metric**. The clinical metrics still come from `smallrl.evaluate`, which reports
   CheXbert and RadGraph, both known to be misaligned with expert error counts (2509.18030).

Numbers 1, 2 and 4 need new code. Numbers 3 and 5 need a decision about what the paper's headline is.
