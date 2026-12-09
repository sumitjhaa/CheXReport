"""v2: the small-model RL study, split into small modules.

    python -m v2.entry STAGE=checks     # assertions only, no data, no GPU
    python -m v2.entry STAGE=canary MAX_STUDIES=64
    python -m v2.entry STAGE=sft        # supervised baseline
    python -m v2.entry STAGE=rft        # rejection-sampling baseline
    python -m v2.entry STAGE=rl ALGO=dapo REWARD=setdist+chexbert+radgraph
    python -m v2.entry STAGE=seeds      # mean and s.d. over every result file in OUT_DIR

Layout: `config` holds the knobs, `rewards` the terms and their mixing, `algos` the advantage rules and the
loss shape, `drivers` the three training loops, `evals` the metrics and the seed table, `checks` the
assertions. `smallrl.py` (the tested library) supplies data, the frozen encoder, the writer and the scorers.
"""

__all__ = ["config", "rewards", "algos", "drivers", "evals", "checks"]
