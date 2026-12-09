"""Data, reward and floor helpers of research/smallrl/smallrl.py (CPU, seconds)."""
import json

import numpy as np
import torch

NOTEBOOK = "smallrl.py"


def test_load_iu_picks_views_and_keeps_the_split(nb, tmp_path):
    """Frontal first and lateral second; two laterals when there is no frontal; a lone frontal is repeated."""
    from PIL import Image
    (tmp_path / "images").mkdir()
    rows = [(1, "f1.png", "Frontal"), (1, "l1.png", "Lateral"), (2, "l2a.png", "Lateral"), (2, "l2b.png", "Lateral"),
            (3, "f3.png", "Frontal")]
    for _, name, _ in rows:
        Image.new("RGB", (4, 4)).save(tmp_path / "images" / name)
    (tmp_path / "indiana_projections.csv").write_text("uid,filename,projection\n" +
                                                      "".join(f"{u},{n},{p}\n" for u, n, p in rows))
    (tmp_path / "indiana_reports.csv").write_text(
        "uid,findings,impression\n1,Heart  normal.,x\n2,Lungs clear.,y\n3,No effusion.,z\n")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": [1, 2], "val": [], "test": [3]}))
    out = nb["load_iu"](tmp_path, str(split))
    names = {s["uid"]: [p.name for p in s["images"]] for v in out.values() for s in v}
    assert names == {1: ["f1.png", "l1.png"], 2: ["l2a.png", "l2b.png"], 3: ["f3.png", "f3.png"]}
    assert [s["uid"] for s in out["train"]] == [1, 2] and out["train"][0]["report"] == "Heart normal."


def test_example_f1_conventions(nb):
    h = np.array([[1, 0, 0], [0, 0, 0], [1, 1, 0]])
    r = np.array([[1, 0, 0], [0, 0, 0], [1, 0, 1]])
    assert np.allclose(nb["example_f1"](h, r), [1.0, 1.0, 0.5])      # both empty = agreement; 2*1/(2+2)


def test_combine_rewards_normalises_each_component_per_group(nb):
    """GDPO: a component on a large scale must not drown a small one; SCST takes the plain sum."""
    comps = {"a": np.array([0., 1., 0., 1.]), "b": np.array([0., 100., 100., 0.])}
    z = nb["combine_rewards"](comps, 2)
    per = lambda v: (v - v.mean()) / (v.std(ddof=1) + 1e-4)  # noqa: E731
    expected = np.concatenate([per(comps["a"][:2]) + per(comps["b"][:2]), per(comps["a"][2:]) + per(comps["b"][2:])])
    assert np.allclose(z, expected)
    assert np.allclose(nb["combine_rewards"](comps, 2, gdpo=False), comps["a"] + comps["b"])
    assert np.allclose(nb["combine_rewards"]({"a": comps["a"]}, 2), comps["a"])


def test_floors(nb):
    """The nearest neighbour is found by cosine on mean-pooled features; the other floor is the modal report."""
    feats = {i: torch.zeros(2, 4, 3, dtype=torch.float16) for i in range(4)}
    for i, axis in enumerate([0, 1, 1, 0]):
        feats[i][..., axis] = 1.0
    splits = {"train": [{"uid": 0, "report": "A"}, {"uid": 1, "report": "B"}, {"uid": 2, "report": "B"}],
              "test": [{"uid": 3, "report": "?"}]}
    floors = nb["floor_reports"](feats, splits)
    assert floors["nearest_neighbour"] == ["A"] and floors["most_common"] == ["B"]


def test_image_tokens_sit_at_word_vector_scale(nb):
    """Image tokens are RMS-scaled to the LM's word vectors, whatever the projector does. Unscaled, a N(0,1) view
    vector made them 8-33x larger, and SmolLM2's activations then overflowed fp16 on a T4."""
    class TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(50, 16)
            torch.nn.init.normal_(self.emb.weight, std=0.03)

        def get_input_embeddings(self):
            return self.emb

    torch.manual_seed(0)
    w = nb["Writer"](TinyLM(), d_img=8)
    assert torch.all(w.view.weight == 0)
    w.proj[2].weight.data *= 100.0                       # a projector that has drifted far from word scale
    f = torch.randn(3, 2, 4, 8) * 7
    out = w.prefix(f, torch.tensor([[1, 2]]))
    assert out.shape == (3, 2 * 4 + 2, 16)
    vis_rms = out[:, :8].pow(2).mean(-1).sqrt()          # per image token
    word_rms = w.lm.emb.weight.pow(2).mean().sqrt()
    assert torch.allclose(vis_rms, word_rms.expand_as(vis_rms), rtol=1e-3)
    assert torch.equal(out[:, 8:], w.lm.emb(torch.tensor([[1, 2]])).expand(3, -1, -1))   # prompt untouched
