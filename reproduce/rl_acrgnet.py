# %% [markdown]
# # RL-ACRGNet, reproduced
#
# Rebuilds **RL-ACRGNet** (Meena, Agarwal & Arya, arXiv 2606.02035, 2026) from `papers/3-rl-acrgnet/EXPLAINED.md` and
# checks its IU-Xray numbers: Table I (the final model) and Table II (BASE, BASE + RL without attention, BASE + RL with
# attention). No official code exists (`papers/3-rl-acrgnet/code/SOURCE.md`).
#
# **The method.**
# - Frozen CNN features, cached once.
# - A two-LSTM writer with attention, pre-trained with cross-entropy (phase 1).
# - A reward network trained with a bidirectional ranking loss. It gives r1: does the text describe this image?
# - r2: weighted BLEU-1..4, ROUGE-L and METEOR against the reference.
# - A value network that predicts the final reward of a partial report.
# - Phase 2: an off-policy actor–critic on r = r1 + r2. It generates only the last words of each reference at first,
#   then longer endings (the curriculum).
# - Reports are written with value-guided ("lookahead") beam search.
#
# **Choices the paper leaves open (each is a constant below):**
# - **Encoder:** DenseNet-121, as the text says (1,024 features per view). The paper's 1,536 features match no DenseNet;
#   `ENCODER = "efficientnet_b3"` gives 1,536 and is the check.
# - **Views:** the frontal and lateral features stay two vectors, and attention runs over them. A missing lateral repeats
#   the frontal. Attention over a single pooled vector would do nothing, which may be why the paper's attention adds
#   little.
# - **Split:** seeded 70/10/20 by report, R2Gen's convention. Nguyen et al.'s split files are not public.
# - **Text:** findings + impression, lower-cased, punctuation removed except full stops. 1,004 words kept; at most
#   60 tokens.
# - **Training length:**
#   - Epochs with early stopping on validation loss, not "~100k steps", which on about 2,800 reports would be thousands of
#     passes.
#   - Reward-network learning rate 1e-4, not 1e-6: 1e-6 barely moves a randomly initialised network in 50k steps.
# - **Off-policy update:** the behaviour policy is refreshed every `REFRESH` updates. A truncated importance weight
#   min(1, π/μ) corrects the mismatch. Dropout is off during RL, so π and μ are comparable.
# - **Curriculum:** the policy writes one more final word every `CURRICULUM_EVERY` updates.
# - **Beam search:** B = 3. Candidates are scored λ·(mean log π) + (1 − λ)·V, Ren et al.'s form, with λ picked on
#   validation BLEU-4.
# - **Metrics:**
#   - Our own BLEU (corpus-level for evaluation), ROUGE-L (β = 1.2) and exact-match METEOR (α = 0.9, β = 3, γ = 0.5).
#   - Measured on Kaggle (2026-12-08): this METEOR is about twice the official one (0.391 vs 0.195 for the final
#     model). It matches fewer words (no stems or synonyms), but its parameters and its lack of function-word
#     weighting push it up. The paper's 0.384 sits next to this version, not the official one.
#   - `pycocoevalcap` scores are added when it is installed. Its METEOR also needs Java.
#
# **Runtime (estimate, not measured; Kaggle T4):** about 5 min to cache the features, then 1–2 h for both variants.
#
# **Kaggle:**
# 1. Add Input → "Chest X-rays (Indiana University)" (raddar).
# 2. Settings → GPU on, Internet on (needed for the ImageNet weights).
#
# **Colab or local:** set `IU_XRAY_DIR` to the folder holding `indiana_reports.csv`.
#
# **`SMOKE=1`:** runs everything on tiny synthetic data in under a minute on a CPU. The numbers mean nothing; it proves
# the pipeline runs.

# %%
import copy
import json
import math
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get("SMOKE") == "1"
SEED = 0
DATA_DIR = os.environ.get("IU_XRAY_DIR", "")
OUT_DIR = Path(os.environ.get("OUT_DIR") or ("/tmp/rl_acrgnet_smoke" if SMOKE else
               "/kaggle/working" if Path("/kaggle/working").exists() else "rl_acrgnet_out"))
ENCODER, IMG_SIZE = "densenet121", 224
VOCAB_SIZE, MAX_LEN, SPLIT = 1004, 60, (0.7, 0.1, 0.2)
EMB, H1, H2, HEADS, DROPOUT, JOINT, MARGIN = 256, 256, 512, 4, 0.3, 512, 0.2
LR_POLICY, LR_REWARD, LR_VALUE, LR_RL = 1e-4, 1e-4, 1e-5, 1e-5
BATCH, XE_EPOCHS, REWARD_EPOCHS, PATIENCE = 64, 60, 60, 5
VALUE_STEPS, RL_STEPS, REFRESH, CURRICULUM_EVERY = 3000, 6000, 100, 100
BEAM, LAMBDAS, LAMBDA_VAL_N = 3, (0.0, 0.25, 0.5, 0.75, 1.0), 200
R2_WEIGHTS = (0.175, 0.075, 0.075, 0.175, 0.2, 0.3)   # BLEU-1..4, ROUGE-L, METEOR (§IV-E); Eq. 8's 1/6 is not applied
RUN_ABLATION = True                                    # also train the no-attention variant (Table II)
PAD, UNK, START, END = 0, 1, 2, 3
PUBLISHED = {   # IU-Xray: Table II rows, and Table I for the final model
    "BASE": {"BLEU-4": 0.114, "METEOR": 0.247, "ROUGE-L": 0.358},
    "BASE+RL, no attention": {"BLEU-4": 0.287, "METEOR": 0.389, "ROUGE-L": 0.512},
    "BASE+RL+attention": {"BLEU-1": 0.592, "BLEU-2": 0.447, "BLEU-3": 0.387, "BLEU-4": 0.276,
                          "METEOR": 0.384, "ROUGE-L": 0.518},
}
if SMOKE:
    VOCAB_SIZE, MAX_LEN, EMB, H1, H2, JOINT = 40, 16, 32, 32, 64, 64
    BATCH, XE_EPOCHS, REWARD_EPOCHS, PATIENCE = 8, 2, 2, 2
    VALUE_STEPS, RL_STEPS, REFRESH, CURRICULUM_EVERY, LAMBDAS, LAMBDA_VAL_N = 4, 6, 2, 2, (0.5, 1.0), 4

# %% [markdown]
# ## Text

# %%
def tokenize(text) -> list[str]:
    return re.sub(r"[^a-z0-9. ]", " ", str(text).lower()).replace(".", " . ").split()


def build_vocab(texts) -> list[str]:
    counts = Counter(w for t in texts for w in tokenize(t))
    return ["<pad>", "<unk>", "startseq", "endseq"] + [w for w, _ in counts.most_common(VOCAB_SIZE)]


def encode(text, stoi) -> list[int]:
    ids = [stoi.get(w, UNK) for w in tokenize(text)][: MAX_LEN - 2]
    return [START] + ids + [END] + [PAD] * (MAX_LEN - 2 - len(ids))


def decode(ids, itos) -> list[str]:
    words = []
    for i in map(int, ids):
        if i == END:
            break
        if i not in (PAD, START):
            words.append(itos[i])
    return words


# %% [markdown]
# ## Metrics and the reward r2

# %%
def _ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def _bleu_counts(c, r, n_max):
    return [(sum((_ngrams(c, n) & _ngrams(r, n)).values()), max(len(c) - n + 1, 0)) for n in range(1, n_max + 1)]


def _bleu(counts, c_len, r_len, smooth):
    logp = 0.0
    for m, t in counts:
        if m == 0 and not smooth:
            return 0.0
        logp += math.log((m or smooth) / max(t, 1)) / len(counts)   # as NLTK's method 1, for drafts shorter than n
    return (1.0 if c_len > r_len else math.exp(1 - r_len / max(c_len, 1))) * math.exp(logp)


def bleu(c, r, n, smooth=0.0) -> float:
    """Sentence BLEU-n (cumulative). smooth > 0 replaces a zero match count (Chen and Cherry's method 1)."""
    return _bleu(_bleu_counts(c, r, n), len(c), len(r), smooth) if c else 0.0


def corpus_bleu(cands, refs, n) -> float:
    """Counts pooled over the test set, as pycocoevalcap does."""
    tot = np.zeros((n, 2))
    for c, r in zip(cands, refs):
        tot += np.array(_bleu_counts(c, r, n), float)
    return _bleu([tuple(x) for x in tot], sum(map(len, cands)), sum(map(len, refs)), 0.0)


def rouge_l(c, r, beta=1.2) -> float:
    prev = [0] * (len(r) + 1)
    for x in c:
        cur = [0]
        for j, y in enumerate(r):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    if prev[-1] == 0:
        return 0.0
    p, rec = prev[-1] / len(c), prev[-1] / len(r)
    return (1 + beta ** 2) * p * rec / (rec + beta ** 2 * p)


def meteor(c, r, alpha=0.9, beta=3.0, gamma=0.5) -> float:
    """Exact matches only, greedy alignment: Fmean x (1 - gamma (chunks / matches)^beta)."""
    used, align = set(), []
    for i, w in enumerate(c):
        j = next((j for j, x in enumerate(r) if x == w and j not in used), None)
        if j is not None:
            used.add(j)
            align.append((i, j))
    m = len(align)
    if m == 0:
        return 0.0
    p, rec = m / len(c), m / len(r)
    chunks = 1 + sum(not (i1 == i0 + 1 and j1 == j0 + 1) for (i0, j0), (i1, j1) in zip(align, align[1:]))
    return p * rec / (alpha * p + (1 - alpha) * rec) * (1 - gamma * (chunks / m) ** beta)


def r2(c, r) -> float:
    """Eq. 8 with the §IV-E weights (smoothed BLEU, so a short draft still gets a signal)."""
    return float(np.dot(R2_WEIGHTS, [bleu(c, r, n, smooth=0.1) for n in (1, 2, 3, 4)] + [rouge_l(c, r), meteor(c, r)]))


def coco_scores(cands, refs) -> dict:
    """Official pycocoevalcap CIDEr and METEOR when installed (METEOR needs Java); {} otherwise."""
    try:
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.meteor.meteor import Meteor
    except ImportError:
        return {}
    gts = {i: [" ".join(r)] for i, r in enumerate(refs)}
    res = {i: [" ".join(c) or "."] for i, c in enumerate(cands)}
    out = {}
    for name, scorer in (("coco_CIDEr", Cider), ("coco_METEOR", Meteor)):
        m = None
        try:
            m = scorer()
            out[name] = float(m.compute_score(gts, res)[0])
        except Exception as e:   # no Java, for example
            print(f"{name} skipped: {e}")
            if getattr(m, "lock", None) is not None and m.lock.locked():
                m.lock.release()   # pycocoevalcap's Meteor keeps it after a failure; its __del__ would wait forever
    return out


def corpus_scores(cands, refs) -> dict:
    out = {f"BLEU-{n}": corpus_bleu(cands, refs, n) for n in (1, 2, 3, 4)}
    out["METEOR"] = float(np.mean([meteor(c, r) for c, r in zip(cands, refs)]))
    out["ROUGE-L"] = float(np.mean([rouge_l(c, r) for c, r in zip(cands, refs)]))
    return out | coco_scores(cands, refs)


# %% [markdown]
# ## The three networks

# %%
class Policy(nn.Module):
    """The writer (Fig. 1-2): image as the first LSTM input (Eq. 1), LSTM 256 -> LSTM 512, attention over the views."""

    def __init__(self, vocab, d_img, attention=True):
        super().__init__()
        self.img_in = nn.Linear(2 * d_img, EMB)
        self.emb = nn.Embedding(vocab, EMB, padding_idx=PAD)
        self.lstm1, self.lstm2 = nn.LSTM(EMB, H1, batch_first=True), nn.LSTM(H1, H2, batch_first=True)
        self.attn = nn.MultiheadAttention(H2, HEADS, kdim=d_img, vdim=d_img, batch_first=True) if attention else None
        self.out = nn.Sequential(nn.Linear(2 * H2 if attention else H2, 512), nn.ReLU(), nn.Dropout(DROPOUT),
                                 nn.Linear(512, vocab))
        banned = torch.zeros(vocab, dtype=torch.bool)
        banned[[PAD, START]] = True                   # never written as a word
        self.register_buffer("banned", banned)

    def start(self, feats):
        o1, s1 = self.lstm1(self.img_in(feats.flatten(1)).unsqueeze(1))
        _, s2 = self.lstm2(o1)
        return s1, s2

    def step(self, feats, tokens, state):
        """tokens (B, T) -> logits (B, T, V) and the new state; T = 1 when decoding."""
        o1, s1 = self.lstm1(self.emb(tokens), state[0])
        o2, s2 = self.lstm2(o1, state[1])
        h = o2 if self.attn is None else torch.cat([o2, self.attn(o2, feats, feats)[0]], -1)
        return self.out(h).masked_fill(self.banned, -1e9), (s1, s2)

    def forward(self, feats, tokens):
        return self.step(feats, tokens, self.start(feats))[0]


class RewardNet(nn.Module):
    """The grader (Fig. 4): lml(image) and h_T(text) in one space; r1 is their cosine (Eq. 7)."""

    def __init__(self, vocab, d_img):
        super().__init__()
        self.lml = nn.Linear(2 * d_img, JOINT)
        self.emb = nn.Embedding(vocab, EMB, padding_idx=PAD)
        self.rnn = nn.GRU(EMB, JOINT, batch_first=True)

    def img(self, feats):
        return F.normalize(self.lml(feats.flatten(1)), dim=-1)

    def txt(self, tokens):
        last = (tokens != PAD).sum(1).clamp(min=1) - 1
        return F.normalize(self.rnn(self.emb(tokens))[0][torch.arange(len(tokens)), last], dim=-1)

    def r1(self, feats, tokens):
        return (self.img(feats) * self.txt(tokens)).sum(-1)


def ranking_loss(img, txt, margin=MARGIN):
    """Eq. 6: both directions, summed over the other pairs in the batch."""
    s = img @ txt.T
    d = s.diag()
    off = ~torch.eye(len(s), dtype=torch.bool, device=s.device)
    return (((margin - d[:, None] + s).clamp(min=0) + (margin - d[None, :] + s).clamp(min=0)) * off).sum() / len(s)


class ValueNet(nn.Module):
    """The forecaster (Fig. 3, Eq. 5): V for every prefix of a report, (B, T) -> (B, T)."""

    def __init__(self, vocab, d_img):
        super().__init__()
        self.img = nn.Linear(2 * d_img, 256)
        self.emb = nn.Embedding(vocab, EMB, padding_idx=PAD)
        self.rnn = nn.GRU(EMB, 256, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, feats, tokens):
        out = self.rnn(self.emb(tokens))[0]
        im = self.img(feats.flatten(1)).unsqueeze(1).expand(-1, out.size(1), -1)
        return self.mlp(torch.cat([im, out], -1)).squeeze(-1)


# %% [markdown]
# ## Training and inference

# %%
def batches(n, size, shuffle=True):
    idx = np.random.permutation(n) if shuffle else np.arange(n)
    return [torch.as_tensor(idx[i:i + size]) for i in range(0, n, size)]


def xe_loss(policy, feats, tok):
    logits = policy(feats, tok[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tok[:, 1:].reshape(-1), ignore_index=PAD)


def reward_loss(net, feats, tok):
    return ranking_loss(net.img(feats), net.txt(tok))


def fit(model, loss_fn, train, val, lr, epochs, name):
    """Adam, keeping the best validation checkpoint and stopping after PATIENCE epochs without one."""
    opt, best, wait, state = torch.optim.Adam(model.parameters(), lr), float("inf"), 0, None
    for ep in range(epochs):
        model.train()
        for b in batches(len(train[0]), BATCH):
            loss = loss_fn(model, *(x[b] for x in train))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(np.mean([loss_fn(model, *(x[b] for x in val)).item() for b in batches(len(val[0]), BATCH, False)]))
        if v < best:
            best, wait, state = v, 0, copy.deepcopy(model.state_dict())
        elif (wait := wait + 1) >= PATIENCE:
            break
    model.load_state_dict(state)
    print(f"{name}: best validation loss {best:.4f}, {ep + 1} epochs")
    return model.eval()


@torch.no_grad()
def rollout(policy, feats, ref, plen, greedy=False):
    """Copy the reference for positions < plen (the curriculum's given beginning), then let the policy write."""
    seq = torch.zeros(len(ref), MAX_LEN, dtype=torch.long, device=ref.device)
    seq[:, 0] = START
    done = torch.zeros(len(ref), dtype=torch.bool, device=ref.device)
    state, tok = policy.start(feats), seq[:, :1]
    for t in range(1, MAX_LEN):
        logits, state = policy.step(feats, tok, state)
        nxt = logits[:, -1].argmax(-1) if greedy else torch.distributions.Categorical(logits=logits[:, -1]).sample()
        nxt = torch.where(t < plen, ref[:, t], nxt)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        seq[:, t], done, tok = nxt, done | (nxt == END), nxt[:, None]
        if done.all():
            break
    return seq


def token_logp(policy, feats, seq):
    """log pi of every token after startseq: (B, MAX_LEN - 1)."""
    return policy(feats, seq[:, :-1]).log_softmax(-1).gather(-1, seq[:, 1:, None]).squeeze(-1)


def gen_mask(seq, plen):
    """1 where the policy wrote the target token itself (index >= plen), up to and including endseq."""
    pos = torch.arange(1, seq.size(1), device=seq.device)[None]
    return ((pos >= plen[:, None]) & (seq[:, 1:] != PAD)).float()


@torch.no_grad()
def rewards(reward_net, feats, seq, ref, itos):
    """r = r1 + r2 (Eq. 9)."""
    r2s = [r2(decode(s, itos), decode(t, itos)) for s, t in zip(seq.tolist(), ref.tolist())]
    return reward_net.r1(feats, seq) + torch.tensor(r2s, device=seq.device)


def train_value(value, policy, reward_net, feats, tok, itos):
    """Phase 1 for the forecaster: MSE between V(prefix) and the reward of whole sampled reports."""
    opt = torch.optim.Adam(value.parameters(), LR_VALUE)
    for _ in range(VALUE_STEPS):
        b = torch.as_tensor(np.random.randint(0, len(tok), BATCH))
        seq = rollout(policy, feats[b], tok[b], torch.ones(len(b), dtype=torch.long, device=tok.device))
        r, mask = rewards(reward_net, feats[b], seq, tok[b], itos), (seq[:, 1:] != PAD).float()
        loss = (((r[:, None] - value(feats[b], seq[:, :-1])) ** 2) * mask).sum() / mask.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return value.eval()


def train_rl(policy, value, reward_net, feats, tok, itos):
    """Phase 2: off-policy actor-critic, A = r - V(state), last words first."""
    policy.train(), value.train()                   # cuDNN backpropagates RNNs only in train mode
    for m in policy.modules():                      # dropout off, so pi and the behaviour policy are comparable
        if isinstance(m, nn.Dropout):
            m.eval()
    behaviour = copy.deepcopy(policy).eval()
    opt_p, opt_v = torch.optim.Adam(policy.parameters(), LR_RL), torch.optim.Adam(value.parameters(), LR_VALUE)
    lengths, log = (tok != PAD).sum(1), []
    for step in range(RL_STEPS):
        if step % REFRESH == 0:
            behaviour.load_state_dict(policy.state_dict())
        m = 1 + step // CURRICULUM_EVERY            # words the policy writes itself
        b = torch.as_tensor(np.random.randint(0, len(tok), BATCH))
        f, ref = feats[b], tok[b]
        plen = (lengths[b] - m).clamp(min=1)
        seq = rollout(behaviour, f, ref, plen)
        r = rewards(reward_net, f, seq, ref, itos)
        logp = token_logp(policy, f, seq)
        with torch.no_grad():
            rho = (logp - token_logp(behaviour, f, seq)).exp().clamp(max=1.0)
        v, mask = value(f, seq[:, :-1]), gen_mask(seq, plen)
        actor = -(rho * (r[:, None] - v).detach() * logp * mask).sum() / mask.sum()
        critic = (((r[:, None] - v) ** 2) * mask).sum() / mask.sum()
        opt_p.zero_grad()
        opt_v.zero_grad()
        (actor + critic).backward()
        opt_p.step()
        opt_v.step()
        log.append(float(r.mean()))
        if step % max(RL_STEPS // 10, 1) == 0:
            print(f"RL step {step}: the policy writes the last {m} words, mean reward {np.mean(log[-50:]):.3f}")
    value.eval()
    return policy.eval()


@torch.no_grad()
def lookahead_beam(policy, value, f1, lam, beam=BEAM) -> list[int]:
    """One study f1 (1, 2, D). Keep the B candidates with the best lam * mean log pi + (1 - lam) * V.
    lam = 1 is plain beam search."""
    dev, beams = f1.device, [([START], 0.0, policy.start(f1))]
    for _ in range(MAX_LEN - 1):
        cands = []
        for toks, lp, st in beams:
            if toks[-1] == END:
                cands.append((toks, lp, st))
                continue
            logits, st2 = policy.step(f1, torch.tensor([[toks[-1]]], device=dev), st)
            top = logits[0, -1].log_softmax(-1).topk(beam)
            cands += [(toks + [w], lp + l, st2) for l, w in zip(top.values.tolist(), top.indices.tolist())]
        score = np.array([c[1] / (len(c[0]) - 1) for c in cands])
        if lam < 1:
            seqs = torch.zeros(len(cands), max(len(c[0]) for c in cands), dtype=torch.long, device=dev)
            for i, c in enumerate(cands):
                seqs[i, :len(c[0])] = torch.tensor(c[0])
            last = torch.tensor([len(c[0]) - 1 for c in cands], device=dev)
            v = value(f1.expand(len(cands), -1, -1), seqs)[torch.arange(len(cands), device=dev), last]
            score = lam * score + (1 - lam) * v.cpu().numpy()
        beams = [cands[i] for i in np.argsort(-score)[:beam]]
        if all(b[0][-1] == END for b in beams):
            break
    return beams[0][0]


def evaluate(policy, value, feats, tok, itos, lam) -> dict:
    hyps = [decode(lookahead_beam(policy, value, feats[i:i + 1], lam), itos) for i in range(len(feats))]
    return corpus_scores(hyps, [decode(t, itos) for t in tok.tolist()])


def pick_lambda(policy, value, feats, tok, itos) -> float:
    n = min(LAMBDA_VAL_N, len(feats))
    scores = {lam: evaluate(policy, value, feats[:n], tok[:n], itos, lam)["BLEU-4"] for lam in LAMBDAS}
    print("lambda -> validation BLEU-4:", {k: round(v, 4) for k, v in scores.items()})
    return max(scores, key=scores.get)


# %% [markdown]
# ## Data

# %%
def synthetic_data(n=48, d=32):
    """SMOKE only: a fake 'finding' shifts both the features and the report, so there is something to learn."""
    rng = np.random.default_rng(SEED)
    y = rng.random(n) < 0.5
    feats = rng.normal(size=(n, 2, d)).astype(np.float32)
    feats[y, :, :4] += 2.0
    normal = "The heart is normal in size. The lungs are clear. No pleural effusion."
    abnormal = "The heart is enlarged. There is a small right pleural effusion."
    return [{"uid": i, "report": abnormal if v else normal} for i, v in enumerate(y)], feats


def find_iu_xray() -> Path:
    roots = [Path(DATA_DIR)] if DATA_DIR else [Path("/kaggle/input"), Path.cwd()]
    for root in roots:
        hits = sorted(root.glob("**/indiana_reports.csv")) if root.exists() else []
        if hits:
            return hits[0].parent
    raise FileNotFoundError("IU-Xray not found. On Kaggle add the dataset 'raddar/chest-xrays-indiana-university'; "
                            "elsewhere set IU_XRAY_DIR to the folder holding indiana_reports.csv.")


def load_iu_xray(root: Path) -> list[dict]:
    import pandas as pd
    rep, proj = pd.read_csv(root / "indiana_reports.csv"), pd.read_csv(root / "indiana_projections.csv")
    files = {p.name: p for p in root.glob("**/*.png")}
    views = dict(tuple(proj.groupby("uid")))
    studies = []
    for row in rep.itertuples():
        text = " ".join(x for x in (row.findings, row.impression) if isinstance(x, str)).strip()
        g = views.get(row.uid)
        if not text or g is None:
            continue
        fr = [f for f in g[g.projection == "Frontal"].filename if f in files]
        la = [f for f in g[g.projection == "Lateral"].filename if f in files]
        if fr:
            studies.append({"uid": int(row.uid), "report": text, "images": [files[fr[0]], files[(la or fr)[0]]]})
    print(f"IU-Xray: {len(studies)} studies with a frontal image and a report")
    return studies


@torch.no_grad()
def encode_images(studies, device) -> np.ndarray:
    """Frozen ImageNet CNN + global average pooling, frontal and lateral: (N, 2, D)."""
    import torchvision
    from PIL import Image
    tv, T = torchvision.models, torchvision.transforms
    if ENCODER == "densenet121":
        net = tv.densenet121(weights=tv.DenseNet121_Weights.IMAGENET1K_V1)
        body = nn.Sequential(net.features, nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    else:
        net = tv.efficientnet_b3(weights=tv.EfficientNet_B3_Weights.IMAGENET1K_V1)
        body = nn.Sequential(net.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    body = body.eval().to(device)
    tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = []
    for i in range(0, len(studies), 32):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for s in studies[i:i + 32] for p in s["images"]])
        f = body(x.to(device))
        out.append(f.view(-1, 2, f.shape[-1]).cpu())
    return torch.cat(out).numpy().astype(np.float32)


# %% [markdown]
# ## Run

# %%
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = "cpu" if SMOKE else "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
OUT_DIR.mkdir(parents=True, exist_ok=True)
t0 = time.time()
if SMOKE:
    studies, feats_np = synthetic_data()
else:
    studies = load_iu_xray(find_iu_xray())
    cache, uids = OUT_DIR / f"features_{ENCODER}.npz", [s["uid"] for s in studies]
    if cache.exists() and np.load(cache)["uids"].tolist() == uids:
        feats_np = np.load(cache)["feats"]
    else:
        feats_np = encode_images(studies, DEVICE)
        np.savez(cache, feats=feats_np, uids=uids)
order = np.random.default_rng(SEED).permutation(len(studies))
n_tr, n_va = int(SPLIT[0] * len(order)), int(SPLIT[1] * len(order))
split = {"train": order[:n_tr], "val": order[n_tr:n_tr + n_va], "test": order[n_tr + n_va:]}
itos = build_vocab([studies[i]["report"] for i in split["train"]])
stoi = {w: i for i, w in enumerate(itos)}
TOK = torch.tensor([encode(s["report"], stoi) for s in studies], device=DEVICE)
FEATS = torch.tensor(feats_np, device=DEVICE)
data = {k: (FEATS[torch.as_tensor(v)], TOK[torch.as_tensor(v)]) for k, v in split.items()}
print(f"{len(studies)} studies {[len(v) for v in split.values()]}, vocabulary {len(itos)}, "
      f"features {tuple(FEATS.shape)}, {DEVICE}")

# %% [markdown]
# ## Phase 1, phase 2 and evaluation for each variant

# %%
reward_net = fit(RewardNet(len(itos), FEATS.shape[-1]).to(DEVICE), reward_loss, data["train"], data["val"],
                 LR_REWARD, REWARD_EPOCHS, "reward network")
variants = {"BASE+RL+attention": True} | ({"BASE+RL, no attention": False} if RUN_ABLATION else {})
results = {}
for name, attention in variants.items():
    policy = fit(Policy(len(itos), FEATS.shape[-1], attention).to(DEVICE), xe_loss, data["train"], data["val"],
                 LR_POLICY, XE_EPOCHS, f"writer, {name}, cross-entropy")
    value = train_value(ValueNet(len(itos), FEATS.shape[-1]).to(DEVICE), policy, reward_net, *data["train"], itos)
    if attention:
        results["BASE"] = evaluate(policy, value, *data["test"], itos, lam=1.0)   # the supervised writer, plain beam
    train_rl(policy, value, reward_net, *data["train"], itos)
    lam = pick_lambda(policy, value, *data["val"], itos)
    results[name] = evaluate(policy, value, *data["test"], itos, lam) | {"lambda": lam}
    torch.save(policy.state_dict(), OUT_DIR / f"writer_{'attention' if attention else 'no_attention'}.pt")

# %% [markdown]
# ## Ours against the paper (IU-Xray, Tables I and II)
#
# Our METEOR (alpha 0.9, beta 3, gamma 0.5, exact match) runs about 2x the official `coco_METEOR` on IU-Xray; compare both.

# %%
print(f"{'variant':24s} {'metric':8s} {'ours':>7s} {'paper':>7s}")
for name, pub in PUBLISHED.items():
    for metric, value_pub in pub.items():
        if name in results:
            print(f"{name:24s} {metric:8s} {results[name][metric]:7.3f} {value_pub:7.3f}")
(OUT_DIR / "results.json").write_text(json.dumps({
    "results": results, "published": PUBLISHED, "smoke": SMOKE, "encoder": ENCODER, "seed": SEED,
    "minutes": round((time.time() - t0) / 60, 1)}, indent=1))
print(f"done in {(time.time() - t0) / 60:.1f} min; results in {OUT_DIR / 'results.json'}")
