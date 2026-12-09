"""The single entry point. One stage per run, one JSON record out.

A stage is chosen by `STAGE` and never by editing a file, so every record carries the settings that made it
(`config.describe()`), and two runs can be compared without guessing what changed.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

import smallrl as base
from . import checks, config, drivers, evals, rewards


def _splits(cfg):
    """IU-Xray on its R2Gen split, cut to `max_studies` per split when a canary asks for it."""
    try:
        splits = base.load_iu(base.find_iu_xray(), cfg.split_file)
    except FileNotFoundError:
        if not cfg.smoke:
            raise
        splits = base.synthetic_splits()
    if cfg.max_studies:
        splits = {k: v[:cfg.max_studies] for k, v in splits.items()}
    return splits


def _book(cfg):
    """The reward terms named in `REWARD`, with the scorer and the encoder loaded only if they are used."""
    need = set(cfg.rewards)
    scorer = base.Scorer(need & {"chexbert", "radgraph"}) if need & {"chexbert", "radgraph"} else None
    embedder = rewards.Embedder(base.DEV if base.CUDA else "cpu") if "setdist" in need else None
    return rewards.Book(cfg.rewards, scorer, embedder, seed=cfg.seed), scorer


def _evaluate(cfg, w, tok, p_ids, feats, splits, scorer, train_reports, name):
    hyps = base.write_reports(w, tok, p_ids, feats, splits["test"])
    return {"metrics": base.evaluate(scorer, hyps, splits["test"], train_reports) if scorer else {},
            "seeing": base.seeing_checks(w, tok, p_ids, feats, splits["test"], scorer, hyps),
            "hyps": hyps}


def canary(cfg) -> dict:
    """End-to-end smoke on real data: checks, features, writer, one epoch, two RL steps, one evaluation.

    It answers three questions at once that no unit test can: does the pipeline run on this machine, which
    precision is finite, and how many seconds per RL step - which is the number that sets the whole budget.
    """
    t0 = time.time()
    out = {"stage": "canary", **cfg.describe(), "torch": torch.__version__,
           "device": base.DEV, "gpu": torch.cuda.get_device_name(0) if base.CUDA else None}
    out["checks"] = checks.run(full=bool(cfg.rewards and "setdist" in cfg.rewards))
    out["checks_passed"] = all(ok for _, ok, _ in out["checks"])
    splits = _splits(cfg)
    t_feat = time.time()
    feats = base.get_features(splits)
    if base.CUDA:                     # the encoder's cache stays reserved otherwise, and the T4 is 15 GB
        torch.cuda.empty_cache()
    out["seconds_features"] = round(time.time() - t_feat, 1)
    out["peak_gb_after_features"] = base.peak_gb()
    book, scorer = _book(cfg)
    t_build = time.time()
    w, tok, p_ids = base.build_writer()
    out["seconds_build"] = round(time.time() - t_build, 1)
    out["params_m"] = {"total": round(sum(p.numel() for p in w.parameters()) / 1e6, 1),
                      "trainable": round(sum(p.numel() for p in base.trainable(w)) / 1e6, 2)}
    log = []
    t_sft = time.time()
    out["best_val_nll"] = float(drivers.train_sft(w, tok, p_ids, feats, splits, log))
    out["seconds_sft"] = round(time.time() - t_sft, 1)
    out["peak_gb_after_sft"] = base.peak_gb()
    t_rl = time.time()
    drivers.train_rl(w, tok, p_ids, feats, splits, book, cfg, log)
    out["seconds_rl"] = round(time.time() - t_rl, 1)
    out["seconds_per_rl_step"] = round((time.time() - t_rl) / max(cfg.rl_steps, 1), 1)
    out["train_log"] = log[-8:]
    out["test"] = _evaluate(cfg, w, tok, p_ids, feats, splits, scorer,
                            [s["report"] for s in splits["train"]], "canary")
    out["floors"] = {k: base.evaluate(scorer, v, splits["test"], [s["report"] for s in splits["train"]])
                     for k, v in base.floor_reports(feats, splits).items()} if scorer else {}
    out["minutes"], out["peak_gb"] = round((time.time() - t0) / 60, 1), base.peak_gb()
    return out


def one_stage(cfg) -> dict:
    """sft | rft | rl. The SFT adapter of the same decoder is attached for rft and rl, as the design requires."""
    t0 = time.time()
    splits = _splits(cfg)
    feats = base.get_features(splits)
    book, scorer = _book(cfg)
    short = cfg.decoder.split("/")[-1]
    log = []
    if cfg.stage == "sft":
        w, tok, p_ids = base.build_writer()
        best = drivers.train_sft(w, tok, p_ids, feats, splits, log)
        name = f"sft_{short}"
    else:
        sft = base.find_output(str(Path(f"sft_{short}") / "proj.pt"))
        if sft is None:
            raise FileNotFoundError(f"sft_{short}/proj.pt not found: run STAGE=sft first, or attach its output")
        w, tok, p_ids = base.build_writer(sft.parent)
        best = None
        (drivers.train_rft if cfg.stage == "rft" else drivers.train_rl)(w, tok, p_ids, feats, splits, book, cfg, log)
        name = f"{cfg.stage}_{short}_{cfg.algo}_{'-'.join(cfg.rewards)}_s{cfg.seed}"
    base.save_writer(w, Path(cfg.out_dir) / name)
    train_reports = [s["report"] for s in splits["train"]]
    res = {"stage": cfg.stage, **cfg.describe(), "device": base.DEV, "best_val_nll": best, "name": name,
           "params_m": {"total": round(sum(p.numel() for p in w.parameters()) / 1e6, 1),
                        "trainable": round(sum(p.numel() for p in base.trainable(w)) / 1e6, 2)},
           **{k: v for k, v in _evaluate(cfg, w, tok, p_ids, feats, splits, scorer, train_reports, name).items()
              if k != "hyps"},
           "floors": {k: base.evaluate(scorer, v, splits["test"], train_reports)
                      for k, v in base.floor_reports(feats, splits).items()} if scorer else {},
           "log": log, "minutes": round((time.time() - t0) / 60, 1), "peak_gb": base.peak_gb()}
    return res


def main(argv=None) -> int:
    cfg = config.load()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    if cfg.stage == "checks":
        results = checks.run(full=True)
        for name, ok, detail in results:
            print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        return 0 if all(ok for _, ok, _ in results) else 1
    if cfg.stage == "seeds":
        table = evals.seed_table(cfg.out_dir)
        Path(cfg.out_dir, "seeds.json").write_text(json.dumps(table, indent=1))
        print(json.dumps(table, indent=1))
        return 0
    res = canary(cfg) if cfg.stage == "canary" else one_stage(cfg)
    tag = f"{cfg.stage}_{cfg.algo}_s{cfg.seed}" if cfg.stage != "canary" else "canary"
    path = Path(cfg.out_dir, f"{tag}.json")
    path.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in res if k not in ("log", "train_log", "test")}, indent=1, default=str))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
