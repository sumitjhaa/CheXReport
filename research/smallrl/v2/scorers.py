"""Clinical scorers, with the one knob that matters on a 15 GB card: which RadGraph model to load.

`smallrl.Scorer` hard-codes `model_type="radgraph-xl"`. That model, plus a CheXbert checkpoint, plus the
writer, does not fit a T4: the first supervised step died with 14.5 GiB already allocated (run of
2026-12-09, `smallrl-v2-canary-dapo` version 2). The default here is the base RadGraph model; `XL` is one
environment variable away when a bigger card is available.
"""
from __future__ import annotations

import smallrl as base


class Scorer(base.Scorer):
    """Same interface as `smallrl.Scorer`, with `model_type` chosen by the caller."""

    def __init__(self, need, model_type: str = "radgraph", batch_size: int = 8):
        need = set(need)
        super().__init__(need - {"radgraph"})          # loads CheXbert, if asked
        if "radgraph" in need:
            from radgraph import F1RadGraph
            self.rg = F1RadGraph(reward_level="partial", model_type=model_type, batch_size=batch_size)


def make(need, cfg) -> Scorer | None:
    need = set(need) & {"chexbert", "radgraph"}
    return Scorer(need, cfg.radgraph_model) if need else None
