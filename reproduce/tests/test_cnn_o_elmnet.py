import math

import pytest
import torch

NOTEBOOK = "cnn_o_elmnet.py"


def sphere(v):
    return float((v ** 2).sum())


def run_ica(nb, seed=0, iters=30):
    return nb["ica_optimize"](sphere, 20, 30, 5, iters, 2.0, math.pi / 4, 0.1, 1.0, seed, "cpu")


def test_elm_fits_a_linear_teacher(nb):
    g = torch.Generator().manual_seed(0)
    X = torch.randn(200, 10, generator=g)
    y = (X @ torch.randn(10, generator=g) > 0).long()
    T = torch.nn.functional.one_hot(y, 2).float()
    W, b = torch.rand(10, 50, generator=g) * 2 - 1, torch.rand(50, generator=g) * 2 - 1
    C, mse = nb["elm_fit"](X, T, W, b)
    out = nb["elm_predict"](X, W, b, C)
    assert (out.argmax(1) == y).float().mean() >= 0.95
    assert mse == pytest.approx(((out - T) ** 2).mean().item(), rel=1e-5)


def test_pack_unpack_round_trip(nb):
    W, b = torch.randn(7, 3), torch.randn(3)
    W2, b2 = nb["unpack"](nb["pack"](W, b), 7, 3)
    assert torch.equal(W, W2) and torch.equal(b, b2)


def test_ica_lowers_the_cost_and_never_goes_back(nb):
    _, best, history = run_ica(nb)
    assert all(later <= earlier for earlier, later in zip(history, history[1:]))
    assert history[-1] == best
    assert best < history[0] / 2


def test_ica_is_deterministic(nb):
    assert run_ica(nb, seed=3)[2] == run_ica(nb, seed=3)[2]


def test_ica_with_no_iterations_returns_the_best_start(nb):
    v, best, history = run_ica(nb, iters=0)
    assert history == [best]
    assert sphere(v) == pytest.approx(best)


def test_metrics_binary(nb):
    m = nb["metrics_binary"]([1] * 10 + [0] * 10, [1] * 8 + [0] * 2 + [1] + [0] * 9)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (8, 2, 1, 9)
    assert m["sensitivity"] == pytest.approx(0.8)
    assert m["precision"] == pytest.approx(8 / 9)
    assert m["accuracy"] == pytest.approx(0.85)
    assert m["mcc"] == pytest.approx(0.70353, abs=1e-5)


def test_too_many_imperialists_is_an_error(nb):
    with pytest.raises(ValueError):
        nb["ica_optimize"](sphere, 5, 5, 5, 1, 2.0, 0.5, 0.1, 1.0, 0, "cpu")
