"""Advantage rules and the loss shape each one uses.

The seven objectives of the study keep the loss shape of `smallrl.ALGOS`, so a v2 run is comparable with an
earlier run. Two additions from the December sweep:

* `shrink`: the group mean pulled toward the batch mean (a Stein-style shrinkage baseline, 2511.03710).
* `random`: no baseline change; it exists so the reward layer can pass a random reward through an unchanged
  optimiser, which is the control the 30-run study says is mandatory (2506.10947).

The loss itself is delegated to `smallrl.policy_loss` through `LOSS_SHAPE`, so the clipping and the
aggregation are the tested ones. `checks.advantage_parity` proves this module agrees with `smallrl` for all
seven original objectives.
"""
from __future__ import annotations

import numpy as np
import torch

import smallrl as base

# advantage rule -> (loss shape in smallrl.ALGOS, shrink weight k; 0 = no shrinkage)
ALGOS = {
    "scst":   ("scst", 0.0),
    "rloo":   ("rloo", 0.0),
    "grpo":   ("grpo", 0.0),
    "drgrpo": ("drgrpo", 0.0),
    "dapo":   ("dapo", 0.0),
    "gspo":   ("gspo", 0.0),
    "cispo":  ("cispo", 0.0),
    "shrink": ("dapo", 2.0),   # dapo loss, shrinkage baseline
    "random": ("dapo", 0.0),   # control: a random reward, unchanged optimiser
}
LOSS_SHAPE = {name: shape for name, (shape, _) in ALGOS.items()}


def advantages(r: torch.Tensor, algo: str, r_greedy: torch.Tensor | None = None,
               global_mean: torch.Tensor | None = None) -> torch.Tensor:
    """(B, G) rewards -> (B, G) advantages under the rule named by `algo`.

    `global_mean` is used only by the shrinkage rule; without it, shrinkage falls back to the group mean,
    which makes the call safe on a single group.
    """
    shape, k = ALGOS[algo]
    base_name, by_std = base.ALGOS[shape][:2]
    if base_name == "greedy":
        if r_greedy is None:
            raise ValueError("scst needs the greedy report's reward")
        a = r - r_greedy.reshape(-1, 1)
    elif base_name == "loo":
        a = r - (r.sum(1, keepdim=True) - r) / max(r.shape[1] - 1, 1)
    elif k > 0 and global_mean is not None:
        # Stein-style shrinkage: weight the group mean by G/(G+k), the batch mean takes the rest.
        g = r.shape[1]
        w = g / (g + k)
        m = w * r.mean(1, keepdim=True) + (1 - w) * global_mean.reshape(-1, 1)
        a = r - m
    else:
        a = r - r.mean(1, keepdim=True)
    return a / (r.std(1, keepdim=True) + base.STD_EPS) if by_std else a


def loss(new: torch.Tensor, old: torch.Tensor, adv: torch.Tensor, mask: torch.Tensor, algo: str,
         denom: torch.Tensor, ref: torch.Tensor | None = None) -> torch.Tensor:
    """The clipped surrogate from `smallrl`, chosen by the loss shape of `algo`."""
    return base.policy_loss(new, old, adv, mask, LOSS_SHAPE[algo], denom, ref)


def informative(r: torch.Tensor) -> torch.Tensor:
    """Groups whose rewards are all equal carry no gradient (DAPO's dynamic sampling, 2505.01441)."""
    return base.keep_informative(r)


def numerator(algo: str, mask: torch.Tensor, max_len: int) -> torch.Tensor:
    return base.loss_denominator(LOSS_SHAPE[algo], mask, max_len)


__all__ = ["ALGOS", "LOSS_SHAPE", "advantages", "loss", "informative", "numerator", "np"]
