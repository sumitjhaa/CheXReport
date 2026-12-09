"""Every knob in one place: environment in, one frozen object out.

Defaults are the values the study runs with. A canary or a test overrides them through the
environment, so no file is edited between runs and every job records what it used.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict


def _str(name: str, default: str) -> str:
    return os.environ.get(name) or default


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name) or default)


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name) or default)


def _bool(name: str, default: bool = False) -> bool:
    return (os.environ.get(name) or str(int(default))) == "1"


@dataclass(frozen=True)
class Config:
    """Immutable run settings. `describe()` is written into every result file."""

    stage: str
    decoder: str
    algo: str            # one of algos.ALGOS
    rewards: tuple       # e.g. ("setdist", "chexbert", "radgraph")
    mix: str             # "gdpo" | "dara" | "sum"
    seed: int
    precision: str       # fp16 | fp32w | fp32
    out_dir: str
    split_file: str
    smoke: bool
    # data and encoder
    pool: int
    max_studies: int     # 0 = all; a canary sets 64
    # writer
    lora_r: int
    lr_sft: float
    batch_sft: int
    sft_epochs: int
    patience: int
    lr_rl: float
    b_studies: int
    group: int
    minibatches: int
    rl_steps: int
    max_new: int
    micro: int
    eval_batch: int
    n_boot: int
    # rejection-sampling baseline
    rft_samples: int
    rft_keep: float
    radgraph_model: str   # "radgraph" fits a 15 GB card; "radgraph-xl" does not
    # guards
    guard_length: float  # penalty when a report exceeds this multiple of the reference length
    audit: bool          # log the hacking curves (reward, length, entity count)

    def describe(self) -> dict:
        return asdict(self)


def load() -> Config:
    smoke = _bool("SMOKE")
    return Config(
        stage=_str("STAGE", "canary"),
        decoder=_str("DECODER", "HuggingFaceTB/SmolLM-135M" if smoke else "Qwen/Qwen3-0.6B-Base"),
        algo=_str("ALGO", "dapo"),
        rewards=tuple(_str("REWARD", "unigram" if smoke else "setdist+chexbert+radgraph").split("+")),
        mix=_str("MIX", "gdpo"),
        seed=_int("SEED", 0),
        precision=_str("PRECISION", "fp32w"),
        out_dir=_str("OUT_DIR", "/kaggle/working" if os.path.isdir("/kaggle/working") else "/tmp/v2_out"),
        split_file=_str("SPLIT_FILE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                   "data", "iu_r2gen_split.json")),
        smoke=smoke,
        pool=_int("POOL", 12),
        max_studies=_int("MAX_STUDIES", 0),
        lora_r=_int("LORA_R", 16),
        lr_sft=_float("LR_SFT", 2e-4),
        batch_sft=_int("BATCH_SFT", 2 if smoke else 4),   # 4, not 16: attention is quadratic and a T4 is 15 GB
        sft_epochs=_int("SFT_EPOCHS", 2 if smoke else 15),
        patience=_int("PATIENCE", 2),
        lr_rl=_float("LR_RL", 1e-5),
        b_studies=_int("B_STUDIES", 2 if smoke else 16),
        group=_int("GROUP", 2 if smoke else 8),
        minibatches=_int("MINIBATCHES", 4),
        rl_steps=_int("RL_STEPS", 2 if smoke else 300),
        max_new=_int("MAX_NEW", 16 if smoke else 96),
        micro=_int("MICRO", 2 if smoke else 16),
        eval_batch=_int("EVAL_BATCH", 4 if smoke else 32),
        n_boot=_int("N_BOOT", 20 if smoke else 1000),
        rft_samples=_int("RFT_SAMPLES", 2 if smoke else 6),
        rft_keep=_float("RFT_KEEP", 0.5),
        radgraph_model=_str("RADGRAPH_MODEL", "radgraph"),
        guard_length=_float("GUARD_LENGTH", 1.6),
        audit=_bool("AUDIT", True),
    )
