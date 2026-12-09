"""Reward terms, their mixing, and the guards for the known hacks.

Three ideas from the December sweep live here:

* `setdist` - a set-to-set distance between the sentences of two reports, which beat token and entity F1
  in the published comparison (2606.00440). It is cheap: one frozen 22M sentence encoder.
* `random` - a reward with no information. It is the control that decides whether any gain is real
  (2506.10947: a random reward gave +21.4 points on MATH-500).
* `dara` mixing - per-term normalisation (GDPO) still lets a term that is almost always zero be drowned
  out; the density correction rescales each term by how often it is active (2610.00574).
"""
from __future__ import annotations

import re

import numpy as np
import torch

import smallrl as base

_SPLIT = re.compile(r"(?<=[.!?])\s+")


def sentences(text: str) -> list:
    """A report as a list of non-empty sentences. Empty text is one empty sentence."""
    return [s.strip() for s in _SPLIT.split(text.strip()) if s.strip()] or [""]


class Embedder:
    """Frozen sentence encoder, mean-pooled and L2-normalised. Default is a 22M MiniLM."""
    name = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, device: str = "cpu"):
        from transformers import AutoModel, AutoTokenizer
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModel.from_pretrained(self.name).to(device).eval()

    @torch.no_grad()
    def __call__(self, texts: list, batch: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            chunk = [t if t.strip() else "." for t in texts[i:i + batch]]
            enc = self.tok(chunk, padding=True, truncation=True, max_length=64, return_tensors="pt")
            hidden = self.model(**{k: v.to(self.device) for k, v in enc.items()}).last_hidden_state
            mask = enc["attention_mask"].to(self.device).unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            out.append(torch.nn.functional.normalize(pooled, dim=-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 384), np.float32)


def set_similarity(hyps: list, refs: list, embedder: Embedder) -> np.ndarray:
    """Symmetric set distance mapped to [0, 1].

    For each report: average over hypothesis sentences of the best cosine to any reference sentence, and
    the same in the other direction; the mean of the two is the score. Order does not matter, a repeated
    sentence does not help, and a paraphrase with the same content scores high - which is the point.
    """
    h_sents = [sentences(t) for t in hyps]
    r_sents = [sentences(t) for t in refs]
    flat = [s for group in (h_sents, r_sents) for sents in group for s in sents]
    if not flat:
        return np.zeros(len(hyps), np.float32)
    emb = embedder(flat)
    pos, out = 0, np.zeros(len(hyps), np.float32)
    h_vecs, r_vecs, cursor = [], [], 0
    for sents in h_sents:
        h_vecs.append(emb[cursor:cursor + len(sents)])
        cursor += len(sents)
    for sents in r_sents:
        r_vecs.append(emb[cursor:cursor + len(sents)])
        cursor += len(sents)
    for h, r in zip(h_vecs, r_vecs):
        sim = h @ r.T                                   # (|h|, |r|) cosine, both sides normalised
        out[pos] = float(0.5 * (sim.max(1).mean() + sim.max(0).mean()))
        pos += 1
    return np.clip(out, 0.0, 1.0)


class Book:
    """Computes the named reward terms for a batch of reports.

    Names understood: `chexbert`, `radgraph`, `setdist`, `unigram`, `random`. Any other name is an error, so a
    typo fails loudly instead of silently scoring zero.
    """

    def __init__(self, names, scorer=None, embedder=None, seed: int = 0):
        self.names = tuple(names)
        self.scorer = scorer
        self.embedder = embedder
        self.seed = seed

    def components(self, hyps: list, studies: list) -> dict:
        refs = [s["report"] for s in studies]
        out = {}
        for name in self.names:
            if name == "chexbert":
                out[name] = self.scorer.chexbert(hyps, studies)
            elif name == "radgraph":
                out[name] = self.scorer.radgraph(hyps, studies)
            elif name == "setdist":
                out[name] = set_similarity(hyps, refs, self.embedder)
            elif name == "unigram":
                out[name] = np.array([base.unigram_f1(h, r) for h, r in zip(hyps, refs)], np.float32)
            elif name == "random":
                # Deterministic in the uid and the seed, so a re-run of the control reproduces exactly.
                gen = np.random.default_rng([self.seed, int(studies[0]["uid"]) if studies else 0])
                out[name] = gen.random(len(hyps)).astype(np.float32)
            else:
                raise ValueError(f"unknown reward term {name!r}; known: chexbert radgraph setdist unigram random")
        return out


def activity(comps: dict, g: int) -> dict:
    """Share of groups in which each term actually varies. A term that is 0 everywhere teaches nothing."""
    out = {}
    for name, v in comps.items():
        v = np.asarray(v, np.float64).reshape(-1, g)
        out[name] = float((v.std(1) > 0).mean())
    return out


def mix(comps: dict, g: int, mode: str = "gdpo", eps: float = 1e-4) -> np.ndarray:
    """Combine terms into one reward per sample.

    `sum`   - plain addition (only valid for one term, or for SCST's greedy baseline).
    `gdpo`  - z-score each term within its group, then add (2601.05242).
    `dara`  - GDPO, then each term scaled by 1/sqrt(activity) and renormalised, so a rare term is not
              drowned by a term that is active in every group (2610.00574).
    """
    if len(comps) == 1 or mode == "sum":
        return np.sum(list(comps.values()), axis=0)
    z, weights = {}, {}
    act = activity(comps, g)
    for name, v in comps.items():
        v = np.asarray(v, np.float64).reshape(-1, g)
        z[name] = (v - v.mean(1, keepdims=True)) / (v.std(1, ddof=1, keepdims=True) + eps)
        weights[name] = 1.0 / np.sqrt(max(act[name], 1.0 / max(g, 1))) if mode == "dara" else 1.0
    total = sum(w * z[name] for name, w in weights.items())
    scale = np.mean(list(weights.values()))
    return (total / scale).reshape(-1)


def stuffing_penalty(hyps: list, refs: list, limit: float = 1.6) -> np.ndarray:
    """Non-positive penalty for a report that is much longer than its reference.

    RadGraph-F1 can be raised by repeating entities; a reward with no length control will do it
    (2607.10147, 2512.10691). This is the cheap guard: every 10% over `limit` costs 0.1.
    """
    out = np.zeros(len(hyps), np.float32)
    for i, (h, r) in enumerate(zip(hyps, refs)):
        ratio = (len(h.split()) + 1) / (len(r.split()) + 1)
        if ratio > limit:
            out[i] = -0.1 * (ratio - limit) / 0.1
    return np.maximum(out, -1.0)
