"""The RL objectives against the spec research/smallrl/tasks/rl-objectives-tests.md (hand-computed values)."""
import math

import pytest
import torch
from torch.testing import assert_close

NOTEBOOK = "smallrl.py"
ALL = ["scst", "rloo", "grpo", "drgrpo", "dapo", "gspo", "cispo"]
T = lambda *rows: torch.tensor(rows, dtype=torch.float64)  # noqa: E731


def grad_of(nb, algo, new, old, adv, mask, denom, ref=None):
    new = new.clone().requires_grad_(True)
    nb["policy_loss"](new, old, adv, mask, algo, denom, ref).backward()
    return new.grad


def test_drgrpo_advantages_subtract_the_mean_only(nb):
    assert_close(nb["group_advantages"](T([1., 0., 0., 1.]), "drgrpo"), T([0.5, -0.5, -0.5, 0.5]))


def test_grpo_advantages_divide_by_unbiased_std(nb):
    expected = T([0.5, -0.5, -0.5, 0.5]) / (math.sqrt(1 / 3) + 1e-4)
    assert_close(nb["group_advantages"](T([1., 0., 0., 1.]), "grpo"), expected)


def test_rloo_baseline_is_the_mean_of_the_others(nb):
    assert_close(nb["group_advantages"](T([1., 2., 3.]), "rloo"), T([-1.5, 0., 1.5]))


def test_scst_baseline_is_the_greedy_reward(nb):
    adv = nb["group_advantages"](T([1., 2.]), "scst", r_greedy=torch.tensor([1.5], dtype=torch.float64))
    assert_close(adv, T([-0.5, 0.5]))


def test_reward_scale(nb):
    """std division makes grpo scale-free; drgrpo advantages follow the reward's scale."""
    r = T([1., 2., 3., 4.])
    g = nb["group_advantages"]
    assert_close(g(10 * r, "grpo"), g(r, "grpo"), rtol=1e-3, atol=0)
    assert_close(g(10 * r, "drgrpo"), 10 * g(r, "drgrpo"))


def test_keep_informative_drops_constant_groups(nb):
    assert nb["keep_informative"](T([1., 1., 1.], [0., 1., 0.])).tolist() == [False, True]


@pytest.mark.parametrize("algo,expected", [("dapo", 3), ("cispo", 3), ("drgrpo", 6), ("grpo", 2), ("gspo", 2),
                                           ("scst", 2), ("rloo", 2)])
def test_loss_denominator(nb, algo, expected):
    assert float(nb["loss_denominator"](algo, T([1, 1, 0], [1, 0, 0]), 3)) == expected


def test_grpo_on_policy_gradient(nb):
    """Per-report token mean, sum over reports, / denom: -A_i / (len_i * denom) on valid tokens."""
    z = torch.zeros(2, 2, dtype=torch.float64)
    g = grad_of(nb, "grpo", z, z, T(1., -1.), T([1, 1], [1, 0]), 2.0)
    assert_close(g, T([-0.25, -0.25], [0.5, 0.]))


def test_clip_contrast_at_ratio_1_25(nb):
    """1.25 is outside grpo's 1.2 but inside dapo's clip-higher 1.28."""
    new, old, one = T([math.log(1.25)]), torch.zeros(1, 1, dtype=torch.float64), T([1.])
    assert float(grad_of(nb, "grpo", new, old, T(1.), one, 1.0).abs().sum()) == 0.0
    assert float(grad_of(nb, "dapo", new, old, T(1.), one, 1.0).abs().sum()) > 0.0


def test_negative_advantage_is_not_clipped_from_above(nb):
    new, old, one = T([math.log(1.5)]), torch.zeros(1, 1, dtype=torch.float64), T([1.])
    loss = nb["policy_loss"](new, old, T(-1.), one, "dapo", 1.0)
    assert float(loss) == pytest.approx(1.5)
    assert float(grad_of(nb, "dapo", new, old, T(-1.), one, 1.0).abs().sum()) > 0.0


def test_gspo_clips_the_length_normalised_sequence_ratio(nb):
    old, mask = torch.zeros(1, 2, dtype=torch.float64), T([1., 1.])
    assert float(grad_of(nb, "gspo", T([0.1, 0.3]), old, T(1.), mask, 1.0).abs().sum()) == 0.0   # exp(0.2) > 1+4e-4
    assert float(grad_of(nb, "gspo", T([1e-5, 1e-5]), old, T(1.), mask, 1.0).abs().sum()) > 0.0


def test_cispo_keeps_the_gradient_with_a_capped_weight(nb):
    g = grad_of(nb, "cispo", T([math.log(10.)]), torch.zeros(1, 1, dtype=torch.float64), T(1.), T([1.]), 1.0)
    assert_close(g, T([-4.0]))


def test_drgrpo_weighs_tokens_equally_grpo_favours_short_reports(nb):
    z, mask, adv = torch.zeros(2, 4, dtype=torch.float64), T([1, 1, 1, 1], [1, 0, 0, 0]), T(1., 1.)
    gd = grad_of(nb, "drgrpo", z, z, adv, mask, nb["loss_denominator"]("drgrpo", mask, 4))
    assert torch.unique(gd[mask.bool()]).numel() == 1
    gg = grad_of(nb, "grpo", z, z, adv, mask, nb["loss_denominator"]("grpo", mask, 4))
    assert_close(gg[1, 0], 4 * gg[0, 0])


def test_grpo_kl_term(nb):
    new = T([0.3, -0.2])
    mask, loss = T([1., 1.]), nb["policy_loss"]
    assert_close(loss(new, new, T(1.), mask, "grpo", 1.0, ref=new), loss(new, new, T(1.), mask, "grpo", 1.0))
    k3 = 0.04 * (math.exp(-0.5) + 0.5 - 1)          # per token; the report's token mean is the same value
    assert float(loss(new, new, T(0.), mask, "grpo", 1.0, ref=new - 0.5)) == pytest.approx(k3)


@pytest.mark.parametrize("algo", ALL)
def test_micro_batches_add_up(nb, algo):
    torch.manual_seed(0)
    new = torch.randn(4, 5, dtype=torch.float64)
    old = new + 0.01 * torch.randn(4, 5, dtype=torch.float64)
    adv, mask = torch.randn(4, dtype=torch.float64), (torch.rand(4, 5) > 0.4).double()
    mask[:, 0] = 1
    denom, f = nb["loss_denominator"](algo, mask, 5), nb["policy_loss"]
    whole = f(new, old, adv, mask, algo, denom, ref=old)
    halves = sum(f(new[s], old[s], adv[s], mask[s], algo, denom, ref=old[s]) for s in (slice(0, 2), slice(2, 4)))
    assert_close(halves, whole)


@pytest.mark.parametrize("algo", ALL)
def test_masked_positions_do_not_matter(nb, algo):
    """float32 on purpose: exp(100) overflows there, so unmasked padding would give inf * 0 = nan."""
    torch.manual_seed(1)
    new = torch.randn(3, 4)
    old = new + 0.01 * torch.randn(3, 4)
    adv, mask = torch.randn(3), T([1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]).float()
    denom, f = nb["loss_denominator"](algo, mask, 4), nb["policy_loss"]
    junk_new, junk_old = new.masked_fill(mask == 0, 50.), old.masked_fill(mask == 0, -50.)
    assert_close(f(junk_new, junk_old, adv, mask, algo, denom, ref=junk_old),
                 f(new, old, adv, mask, algo, denom, ref=old))
