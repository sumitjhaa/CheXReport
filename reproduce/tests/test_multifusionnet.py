import numpy as np
import pytest

NOTEBOOK = "multifusionnet.py"


def test_parameter_counts_match_the_paper(nb):
    m = nb["build_full_m4"](3, weights=None)
    assert m.count_params() == 61_393_699
    assert nb["trainable_count"](m) == 16_011_011


def test_tap_shapes(nb):
    r, i = nb["tap_model"](None).outputs
    assert tuple(r.shape[1:]) == (7, 7, 3968)
    assert tuple(i.shape[1:]) == (5, 5, 3584)


@pytest.mark.parametrize("k", [2, 3])
def test_every_variant_outputs_probabilities(nb, k):
    rng = np.random.default_rng(0)
    x = [rng.standard_normal((2, 7, 7, 3968)).astype("float32"),
         rng.standard_normal((2, 5, 5, 3584)).astype("float32")]
    for name in nb["VARIANTS"]:
        p = np.asarray(nb["build_variant"](name, k).predict(x, verbose=0))
        assert p.shape == (2, k)
        assert np.allclose(p.sum(1), 1, atol=1e-5)
    with pytest.raises(ValueError):
        nb["build_variant"]("M9", k)
