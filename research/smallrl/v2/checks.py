"""Self-checks: every claim from the sweep that can be asserted without a training run.

Run with `python -m v2.entry STAGE=checks`. Each check returns (name, ok, detail) and the entry point exits
non-zero on the first failure, so the same file is a unit test and the canary's first stage.
"""
from __future__ import annotations

import numpy as np
import torch


def advantage_parity() -> tuple:
    """v2's advantage rules must reproduce `smallrl.group_advantages` for the seven original objectives."""
    import smallrl as base
    from . import algos

    torch.manual_seed(0)
    r = torch.rand(4, 8, dtype=torch.float32)
    greedy = torch.rand(4)
    worst = 0.0
    for name in base.ALGOS:
        mine = algos.advantages(r, name, greedy if name == "scst" else None)
        theirs = base.group_advantages(r, name, greedy if name == "scst" else None)
        worst = max(worst, float((mine - theirs).abs().max()))
    return "advantages match smallrl", worst < 1e-5, f"max abs diff {worst:.2e} over {len(base.ALGOS)} objectives"


def shrinkage_baseline() -> tuple:
    """The shrinkage baseline must sit between the group mean and the batch mean, never outside."""
    from . import algos

    r = torch.tensor([[1.0, 2.0, 3.0, 4.0], [10.0, 11.0, 12.0, 13.0]])
    global_mean = r.mean(dim=1, keepdim=True) * 0 + r.mean()          # batch mean, one value per group
    adv = algos.advantages(r, "shrink", None, global_mean)
    base_ = r - adv * (r.std(1, keepdim=True) + 1e-4)                # recover the baseline that was used
    group, batch = r.mean(1, keepdim=True), r.mean()
    lo, hi = torch.minimum(group, batch.expand_as(group)), torch.maximum(group, batch.expand_as(group))
    ok = bool(((base_ >= lo - 1e-5) & (base_ <= hi + 1e-5)).all()) and not torch.allclose(base_, group, atol=1e-3)
    return "shrinkage baseline interpolates", ok, f"baseline {base_.flatten().tolist()} between {lo.flatten().tolist()} and {hi.flatten().tolist()}"


def dara_keeps_rare_term() -> tuple:
    """A term active in one group out of four must still move the reward under `dara`."""
    from . import rewards

    g = 2
    rare = np.zeros(8)
    rare[0:2] = [1.0, 0.0]                                            # varies in the first group only
    dense = np.array([1.0, 0.0] * 4)                                  # varies everywhere
    comps = {"rare": rare, "dense": dense}
    z = rewards.mix(comps, g, "gdpo").reshape(-1, g)
    d = rewards.mix(comps, g, "dara").reshape(-1, g)
    share_gdpo = float(z[0].std() / (z[0].std() + 1e-9))
    ok = bool(np.isfinite(d).all()) and float(d[0].std()) > 0.0 and rewards.activity(comps, g)["rare"] < 0.5
    return "dara keeps the rare term", ok, f"rare activity {rewards.activity(comps, g)['rare']:.2f}, group-0 spread gdpo {share_gdpo:.2f} dara {float(d[0].std()):.2f}"


def stuffing_guard() -> tuple:
    """A stuffed report must score lower than a normal one, all else equal."""
    from . import rewards

    ref = "small right pleural effusion with adjacent atelectasis"
    short = "small right pleural effusion with adjacent atelectasis"
    stuffed = short + " effusion effusion effusion effusion effusion effusion effusion effusion"
    pen = rewards.stuffing_penalty([short, stuffed], [ref, ref], limit=1.6)
    return "entity stuffing is penalised", bool(pen[0] == 0 and pen[1] < 0), f"penalties {pen.tolist()}"


def setdist_orders_paraphrase() -> tuple:
    """A paraphrase with the same findings must score above a report with the opposite finding."""
    from . import rewards

    ref = "There is a small right pleural effusion. The heart size is normal."
    good = "Small right pleural effusion is present. Heart size is within normal limits."
    bad = "No pleural effusion. The heart is enlarged."
    emb = rewards.Embedder("cpu")
    scores = rewards.set_similarity([good, bad], [ref, ref], emb)
    return "set distance prefers the paraphrase", bool(scores[0] > scores[1]), f"paraphrase {scores[0]:.3f} vs flipped {scores[1]:.3f}"


def random_reward_is_noise() -> tuple:
    """The control must carry no information: its correlation with a real term must be near zero."""
    from . import rewards

    ref = "no acute cardiopulmonary abnormality"
    words = ref.split()
    studies = [{"uid": i, "report": ref} for i in range(64)]
    hyps = [" ".join(words[:1 + i % 4]) for i in range(64)]        # the real term varies with i
    book = rewards.Book(("random", "unigram"), seed=0)
    comps = book.components(hyps, studies)
    real, noise = comps["unigram"], comps["random"]
    if float(np.std(real)) == 0.0 or float(np.std(noise)) == 0.0:
        return "random reward is uncorrelated", False, "one side is constant; the check cannot speak"
    corr = float(np.corrcoef(noise, real)[0, 1])
    return "random reward is uncorrelated", abs(corr) < 0.35, f"pearson r = {corr:.3f} over 64 samples"


ALL = [advantage_parity, shrinkage_baseline, dara_keeps_rare_term, stuffing_guard, random_reward_is_noise]
HEAVY = [setdist_orders_paraphrase]


def run(full: bool = False) -> list:
    """Run every light check, then the encoder-backed one when `full` (it downloads a 22M model)."""
    out = []
    for fn in ALL + (HEAVY if full else []):
        try:
            out.append(fn())
        except Exception as exc:                                       # a check that cannot run is a failure
            out.append((fn.__name__, False, f"raised {type(exc).__name__}: {exc}"))
    return out
