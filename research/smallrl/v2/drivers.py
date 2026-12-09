"""Training drivers: supervised, rejection-sampling, and group RL.

Each driver owns one stage and writes a record per step. The RL driver logs the three curves that the
December sweep says decide whether a gain is real: reward, length, and the share of samples that hit the
clipping bound. A reward that rises while length falls is the published hacking signature
(2512.10691: length 207 -> 93 tokens and CheXbert 49.0 -> 34.1 under a RadGraph-only reward).
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch

import smallrl as base
from . import algos, rewards


def _device():
    return base.DEV


def train_sft(w, tok, p_ids, feats, splits, log):
    """Plain supervised training on the findings text. Delegated: this path is already tested."""
    return base.train_sft(w, tok, p_ids, feats, splits, log)


def _rewards_from(book, texts, studies, cfg):
    """Mixed reward (numpy, one per sample) plus the per-term dictionary for the audit."""
    comps = book.components(texts, studies)
    if cfg.guard_length > 0:
        comps["guard"] = rewards.stuffing_penalty(texts, [s["report"] for s in studies], cfg.guard_length)
    return rewards.mix(comps, cfg.group if len(texts) > 1 else 1, cfg.mix), comps


def train_rft(w, tok, p_ids, feats, splits, book, cfg, log):
    """Rejection-sampling fine-tuning: sample, keep the best half, then supervised-train on the keepers.

    This is the simple baseline the reader will ask for (2610.25812 reports RL ahead by 10.9 points over a
    tuned version of it; 2508.19576 reports RL ahead; 2509.18600 and 2607.13643 report simple methods
    matching RL at a fraction of the compute). Running it answers the question for this dataset.
    """
    train = splits["train"]
    pseudo, rng = [], random.Random(cfg.seed)
    for i in range(0, len(train), cfg.batch_sft):
        chunk = train[i:i + cfg.batch_sft]
        f = base.stack(feats, chunk)
        texts = base.generate(w, tok, p_ids, f, sample=True, n=cfg.rft_samples)[2]
        rep = [s for s in chunk for _ in range(cfg.rft_samples)]
        r, _ = _rewards_from(book, texts, rep, cfg)
        r = r.reshape(len(chunk), cfg.rft_samples)
        keep = max(1, int(round(cfg.rft_keep * cfg.rft_samples)))
        for j, study in enumerate(chunk):
            best = r[j].argsort()[::-1][:keep]
            pseudo.append({**study, "report": texts[j * cfg.rft_samples + int(rng.choice(list(best)))]})
        log.append({"phase": "collect", "chunk": i // cfg.batch_sft, "mean_reward": float(r.mean()),
                    "kept": keep})
    log.append({"phase": "collect_done", "examples": len(pseudo)})
    return train_sft(w, tok, p_ids, feats, {"train": pseudo, "val": splits["val"]}, log)


def train_rl(w, tok, p_ids, feats, splits, book, cfg, log):
    """Group RL with one of `algos.ALGOS`, on the mixed reward, optionally off-policy within a batch."""
    opt = torch.optim.AdamW(base.trainable(w), lr=cfg.lr_rl)
    scaler = torch.amp.GradScaler("cuda", enabled=base.CUDA)
    train, g = splits["train"], cfg.group
    for step in range(cfg.rl_steps):
        t0 = time.time()
        studies = random.sample(train, min(cfg.b_studies, len(train)))
        gen, valid, texts = base.generate(w, tok, p_ids, base.stack(feats, studies), sample=True, n=g)
        rep = [s for s in studies for _ in range(g)]
        r_np, comps = _rewards_from(book, texts, rep, cfg)
        r = torch.tensor(r_np, dtype=torch.float32, device=_device()).view(len(studies), g)
        global_mean = r.mean() if algos.ALGOS[cfg.algo][1] > 0 else None
        r_greedy = None
        if cfg.algo == "scst":
            greedy = base.generate(w, tok, p_ids, base.stack(feats, studies))[2]
            r_greedy = torch.tensor(rewards.mix(book.components(greedy, studies), 1, "sum"),
                                    dtype=torch.float32, device=_device())
        adv = algos.advantages(r, cfg.algo, r_greedy, global_mean)
        keep = algos.informative(r) if cfg.algo in {"dapo", "drgrpo", "shrink"} else \
            torch.ones(len(studies), dtype=torch.bool, device=_device())
        rows = keep.repeat_interleave(g).nonzero().flatten()
        rec = {"phase": "rl", "step": step, "mean_reward": float(r.mean()), "mean_len": float(valid.sum(1).mean()),
               "kept_groups": int(keep.sum()), "mean_words": float(np.mean([len(t.split()) for t in texts])),
               **{f"r_{k}": float(np.mean(v)) for k, v in comps.items()},
               **{f"a_{k}": v for k, v in rewards.activity(comps, g).items()}}
        if len(rows):
            f_rep = base.stack(feats, rep)[rows]
            gen, valid, f_rep, adv_r = gen[rows], valid[rows], f_rep, adv.reshape(-1)[rows]
            with torch.no_grad():
                old = base.rollout_logp(w, p_ids, f_rep, gen, valid)
                ref = base.rollout_logp(w, p_ids, f_rep, gen, valid, reference=True) if base.ALGOS[algos.LOSS_SHAPE[cfg.algo]][5] else None
            w.train()
            clipped = total = 0.0
            perm = torch.randperm(len(rows), device=_device())
            for mb in perm.chunk(cfg.minibatches):
                denom = algos.numerator(cfg.algo, valid[mb], cfg.max_new)
                for i in range(0, len(mb), cfg.micro):
                    j = mb[i:i + cfg.micro]
                    new = base.rollout_logp(w, p_ids, f_rep[j], gen[j], valid[j])
                    loss = algos.loss(new, old[j], adv_r[j], valid[j], cfg.algo, denom,
                                      None if ref is None else ref[j])
                    scaler.scale(loss).backward()
                    total += float(loss)
                    clip = base.ALGOS[algos.LOSS_SHAPE[cfg.algo]][4]
                    if algos.LOSS_SHAPE[cfg.algo] and clip and base.ALGOS[algos.LOSS_SHAPE[cfg.algo]][3] == "token":
                        ratio = ((new.detach() - old[j]) * valid[j]).exp()
                        clipped += float((((ratio < 1 - clip[0]) | (ratio > 1 + clip[0])).float() * valid[j]).sum())
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            rec.update(loss=total, clip_frac=clipped / max(float(valid.sum()), 1.0),
                       entropy_proxy=float(-(old * valid).sum() / valid.sum()))
        rec.update(seconds=round(time.time() - t0, 1), peak_gb=base.peak_gb())
        log.append(rec)
        if step % max(cfg.rl_steps // 20, 1) == 0:
            print(rec, flush=True)
    return w
