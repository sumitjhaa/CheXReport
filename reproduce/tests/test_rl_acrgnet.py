import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

NOTEBOOK = "rl_acrgnet.py"
REF = "the heart is normal in size there is no pleural effusion".split()
A = "the heart is normal in size no pleural effusion is seen".split()
B = "the heart is normal in size there is a pleural effusion".split()


@pytest.mark.parametrize("cand, expected", [   # papers/3-rl-acrgnet/EXPLAINED.md §5.4, "r2 by hand"
    (A, [0.909, 0.798, 0.707, 0.603, 0.818, 0.897, 0.810]),
    (B, [0.909, 0.853, 0.786, 0.742, 0.909, 0.905, 0.865]),
])
def test_metrics_match_the_hand_example(nb, cand, expected):
    got = [nb["bleu"](cand, REF, n) for n in (1, 2, 3, 4)]
    got += [nb["rouge_l"](cand, REF), nb["meteor"](cand, REF), nb["r2"](cand, REF)]
    assert got == pytest.approx(expected, abs=6e-4)


def test_metric_edge_cases(nb):
    assert nb["bleu"]([], REF, 4) == 0 and nb["rouge_l"]([], REF) == 0 and nb["meteor"]([], REF) == 0
    assert nb["bleu"](REF, REF, 4) == pytest.approx(1) and nb["meteor"](REF, REF) == pytest.approx(1 - 0.5 / 11 ** 3)
    short = "no effusion".split()
    assert nb["bleu"](short, REF, 4) == 0 and nb["bleu"](short, REF, 4, smooth=0.1) > 0   # r2 still gets a signal


def test_corpus_bleu_pools_counts(nb):
    assert nb["corpus_bleu"]([A], [REF], 4) == pytest.approx(nb["bleu"](A, REF, 4))
    pooled = nb["corpus_bleu"]([A, B], [REF, REF], 4)
    assert min(nb["bleu"](A, REF, 4), nb["bleu"](B, REF, 4)) < pooled < max(nb["bleu"](A, REF, 4), nb["bleu"](B, REF, 4))


def test_text_round_trip(nb):
    itos = nb["build_vocab"](["The heart is normal. No effusion!"])
    stoi = {w: i for i, w in enumerate(itos)}
    ids = nb["encode"]("The heart is enlarged.", stoi)
    assert len(ids) == nb["MAX_LEN"] and ids[0] == nb["START"]
    assert nb["decode"](ids, itos) == ["the", "heart", "is", "<unk>", "."]


@pytest.mark.parametrize("attention", [True, False])
def test_networks(nb, attention):
    V, D, Bsz, T = 30, 16, 3, 7
    f, tok = torch.randn(Bsz, 2, D), torch.randint(4, V, (Bsz, T))
    tok[:, 0] = nb["START"]
    pol = nb["Policy"](V, D, attention).eval()
    logits = pol(f, tok)
    assert logits.shape == (Bsz, T, V)
    assert (logits.softmax(-1)[..., [nb["PAD"], nb["START"]]] < 1e-6).all()   # never written as words
    r1 = nb["RewardNet"](V, D).r1(f, tok)
    assert r1.shape == (Bsz,) and (r1.abs() <= 1 + 1e-6).all()
    assert nb["ValueNet"](V, D)(f, tok).shape == (Bsz, T)


def test_ranking_loss(nb):
    e = torch.eye(4)
    assert nb["ranking_loss"](e, e).item() == 0                         # every pair beats the others by > margin
    assert nb["ranking_loss"](e, e.roll(1, 0)).item() > 0               # every image matched to the wrong text


def test_rollout_copies_the_given_beginning_and_masks_it(nb):
    V, D, n = 30, 16, 5
    torch.manual_seed(0)
    f = torch.randn(2, 2, D)
    ref = torch.zeros(2, nb["MAX_LEN"], dtype=torch.long)
    ref[:, 0], ref[:, 1:n + 1], ref[:, n + 1] = nb["START"], torch.randint(4, V, (2, n)), nb["END"]
    plen = torch.tensor([n + 1, 1])                                     # write only endseq / write everything
    seq = nb["rollout"](nb["Policy"](V, D).eval(), f, ref, plen)
    assert torch.equal(seq[0, :n + 1], ref[0, :n + 1])
    mask = nb["gen_mask"](seq, plen)
    assert mask[0, :n].sum() == 0 and mask[0, n] == 1                   # token n + 1 is the first the policy wrote
    assert mask[1, 0] == 1


def test_lookahead_beam(nb):
    V, D = 30, 16
    pol, val = nb["Policy"](V, D).eval(), nb["ValueNet"](V, D).eval()
    f1 = torch.randn(1, 2, D)
    for lam in (0.0, 0.5, 1.0):
        out = nb["lookahead_beam"](pol, val, f1, lam)
        assert out[0] == nb["START"] and 1 < len(out) <= nb["MAX_LEN"]
        assert all(t not in (nb["PAD"], nb["START"]) for t in out[1:])


def test_smoke_run_end_to_end(tmp_path):
    """The whole notebook on synthetic data: both variants train, decode and are scored against the paper."""
    nbfile = Path(__file__).resolve().parents[1] / NOTEBOOK
    env = os.environ | {"SMOKE": "1", "OUT_DIR": str(tmp_path)}
    run = subprocess.run([sys.executable, str(nbfile)], env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    res = json.loads((tmp_path / "results.json").read_text())["results"]
    assert set(res) == {"BASE", "BASE+RL+attention", "BASE+RL, no attention"}
    assert all(0 <= v <= 1 for r in res.values() for k, v in r.items() if k != "lambda")


def test_rl_trains_rnns_in_train_mode_with_dropout_off(nb, monkeypatch):
    """cuDNN backpropagates RNNs only in train mode (the first Kaggle run died on it); CPUs do not care, so check the
    modes directly. Dropout must stay off so pi and the behaviour policy are comparable."""
    monkeypatch.setitem(nb, "RL_STEPS", 2)
    studies, f = nb["synthetic_data"](n=16)
    itos = nb["build_vocab"]([s["report"] for s in studies])
    stoi = {w: i for i, w in enumerate(itos)}
    tok, F = torch.tensor([nb["encode"](s["report"], stoi) for s in studies]), torch.tensor(f)
    d = F.shape[-1]
    pol, val, rn = nb["Policy"](len(itos), d).eval(), nb["ValueNet"](len(itos), d).eval(), nb["RewardNet"](len(itos), d)
    seen, orig = [], nb["token_logp"]

    def spy(model, *args):
        if torch.is_grad_enabled():
            drop = any(m.training for m in model.modules() if isinstance(m, torch.nn.Dropout))
            seen.append((model.training, val.training, drop))
        return orig(model, *args)

    monkeypatch.setitem(nb, "token_logp", spy)
    nb["train_rl"](pol, val, rn, F, tok, itos)
    assert seen and all(s == (True, True, False) for s in seen)
    assert not pol.training and not val.training


def test_it_learns_the_synthetic_task(nb, monkeypatch):
    """Given enough steps, the writer picks the right report from the image, RL keeps it, and r1 prefers the
    true report over the other one: the training code learns, not just runs (about 15 s on a CPU)."""
    for k, v in dict(PATIENCE=150, VALUE_STEPS=200, RL_STEPS=200, CURRICULUM_EVERY=10, REFRESH=20).items():
        monkeypatch.setitem(nb, k, v)
    torch.manual_seed(0)
    nb["np"].random.seed(0)
    studies, f = nb["synthetic_data"](n=160)
    itos = nb["build_vocab"]([s["report"] for s in studies])
    stoi = {w: i for i, w in enumerate(itos)}
    tok, F = torch.tensor([nb["encode"](s["report"], stoi) for s in studies]), torch.tensor(f)
    tr, te, d = (F[:120], tok[:120]), (F[120:], tok[120:]), F.shape[-1]
    rn = nb["fit"](nb["RewardNet"](len(itos), d), nb["reward_loss"], tr, te, 1e-3, 150, "reward")
    other = tok[[s["report"] != studies[0]["report"] for s in studies].index(True)]
    wrong = torch.where((te[1] == tok[0]).all(1, keepdim=True), other, tok[0])
    assert (rn.r1(*te) > rn.r1(te[0], wrong)).float().mean() > 0.75
    pol = nb["fit"](nb["Policy"](len(itos), d), nb["xe_loss"], tr, te, 3e-3, 150, "writer")
    val = nb["train_value"](nb["ValueNet"](len(itos), d), pol, rn, *tr, itos)
    assert nb["evaluate"](pol, val, *te, itos, 1.0)["BLEU-4"] > 0.9
    nb["train_rl"](pol, val, rn, *tr, itos)
    assert nb["evaluate"](pol, val, *te, itos, 0.5)["BLEU-4"] > 0.9
