"""Can a T4 (fp16, no bf16) train each decoder, and at what cost? One decoder and precision per process.

The M0 spike saw SmolLM2-360M turn inf at layer 30 on a T4 in fp16, with fp16 and with fp32 weights. The same
model stays finite in fp16 on Apple's GPU, and its fp32 peaks are ~20k (fp16 max 65,504). First suspect: cuBLAS
summing partial products in fp16 (allow_fp16_reduced_precision_reduction). T4 run 1 (2026-12-09) refuted it: in fp32
the visual prefix gave 83,047. The N(0,1) view vector made image tokens 8-33x the word vectors' scale, and the Mac
reproduces this with the same seed. Fixed in smallrl.Writer (zero init, image tokens RMS-scaled to word vectors).

Parent (no PROBE_CHILD): runs every decoder x config below as a child and writes results.json after each.
Child: PROBE_CHILD=1 DECODER=... PRECISION=fp16|fp32w|fp32 NO_FP16_REDUCTION=0|1 fp16_probe.py FEATS.pt OUT.json
  1. forward: largest |value| per sublayer, first non-finite sublayer, for four inputs:
     text (prompt + report), visual (RAD-DINO prefix, random projector), eos_run (visual + report + 40 end-of-text
     tokens, as a finished row sees while others still sample), padded_batch (16 right-padded reports, as in SFT);
  2. sft: one epoch of smallrl.train_sft on the 128 cached studies (batch 16);
  3. rl: RL_STEPS steps of smallrl.train_rl (DAPO, CheXbert + RadGraph reward, 16 studies x 8 samples).
  Each step is saved as soon as it ends: a CUDA assert (NaN while sampling) ends the process.
FEATS.pt holds {"feats": (N, 2, 144, 768), "reports": [str]} (written by m0_spike.py).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smallrl  # noqa: E402

FP16_MAX = 65504.0
N_REPORTS = 16
DECODERS = ["HuggingFaceTB/SmolLM2-360M", "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base"]
CONFIGS = [("fp16", "0"), ("fp32w", "0")]   # (PRECISION, NO_FP16_REDUCTION); run 1 also tried fp16 reduction off, and fp32


def forward_probe(w, tok, p_ids, feats, reports):
    lm, peak, first_bad = w.lm, {}, []

    def keep(key, t):
        peak[key] = max(peak.get(key, 0.0), float(t.detach().float().abs().amax()))
        if not first_bad and not bool(torch.isfinite(t).all()):
            first_bad.append(key)

    def hook(mod_name):
        def f(m, inp, out):
            keep(mod_name, out[0] if isinstance(out, tuple) else out)
            if isinstance(m, nn.Linear):
                keep(mod_name + ".input", inp[0])
        return f

    handles = [m.register_forward_hook(hook(n)) for n, m in lm.named_modules()
               if isinstance(m, nn.Linear) or type(m).__name__.endswith("DecoderLayer")]
    dev, emb_of = smallrl.DEV, lm.get_input_embeddings()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos = torch.full((1, 40), tok.eos_token_id, device=dev)
    out = {}
    for mode in ("text", "visual", "eos_run", "padded_batch"):
        peak.clear()
        first_bad.clear()
        with torch.no_grad(), smallrl.amp():
            if mode == "padded_batch":
                ids = [tok(r, add_special_tokens=False).input_ids + [tok.eos_token_id] for r in reports[:N_REPORTS]]
                n = max(map(len, ids))
                t = torch.tensor([x + [pad] * (n - len(x)) for x in ids], device=dev)
                m = (torch.arange(n, device=dev)[None] < torch.tensor([len(x) for x in ids], device=dev)[:, None]).long()
                pre = w.prefix(feats[:len(ids)].to(dev), p_ids)
                lm(inputs_embeds=torch.cat([pre, emb_of(t)], 1), logits_to_keep=1,
                   attention_mask=torch.cat([torch.ones(pre.shape[:2], dtype=torch.long, device=dev), m], 1))
            for i, r in enumerate(reports[:N_REPORTS] if mode != "padded_batch" else []):
                ids = tok(r, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
                if mode == "text":
                    emb = emb_of(torch.cat([p_ids, ids], 1))
                else:
                    ids = torch.cat([ids, eos], 1) if mode == "eos_run" else ids
                    emb = torch.cat([w.prefix(feats[i:i + 1].to(dev), p_ids), emb_of(ids)], 1)
                lm(inputs_embeds=emb, logits_to_keep=1)
        finite = [v for v in peak.values() if v < float("inf")]
        out[mode] = {"first_nonfinite": first_bad[0] if first_bad else None, "max_finite": round(max(finite, default=0)),
                     "over_fp16": {k: round(v) if v < float("inf") else "inf" for k, v in peak.items() if v > FP16_MAX}}
    for h in handles:
        h.remove()
    return out


def child(feats_path, out_path):
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = os.environ.get("NO_FP16_REDUCTION") != "1"
    data = torch.load(feats_path, weights_only=True)
    studies = [{"uid": f"s{i}", "report": r} for i, r in enumerate(data["reports"])]
    feats = {s["uid"]: data["feats"][i] for i, s in enumerate(studies)}
    splits = {"train": studies, "val": studies[:32]}
    res = {"decoder": smallrl.DECODER, "precision": smallrl.PRECISION,
           "fp16_reduction_allowed": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction}
    save = lambda: Path(out_path).write_text(json.dumps(res, indent=1, default=str))  # noqa: E731
    torch.manual_seed(0)
    w, tok, p_ids = smallrl.build_writer()
    res["forward"] = forward_probe(w, tok, p_ids, data["feats"], data["reports"])
    save()
    smallrl.SFT_EPOCHS, log = 1, []
    t0 = time.time()
    try:
        smallrl.train_sft(w, tok, p_ids, feats, splits, log)
    finally:
        res["sft"] = {**(log[0] if log else {}), "s_total": round(time.time() - t0, 1), "batch": smallrl.BATCH_SFT,
                      "train_studies": len(studies)}
        save()
    scorer, log = smallrl.Scorer(set(smallrl.REWARD.split("+"))), []
    res["rl_log"] = log                      # filled step by step; saved below even if a later step crashes
    try:
        smallrl.train_rl(w, tok, p_ids, feats, splits, scorer, log)
    finally:
        save()


def parent(feats_path):
    out_dir, results = smallrl.OUT_DIR, {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for dec in DECODERS:
        for prec, nored in CONFIGS:
            key = f"{dec} | {prec} | no_fp16_reduction={nored}"
            out = out_dir / f"probe_{dec.split('/')[-1]}_{prec}_{nored}.json"
            env = {**os.environ, "PROBE_CHILD": "1", "DECODER": dec, "PRECISION": prec, "NO_FP16_REDUCTION": nored,
                   "RL_STEPS": os.environ.get("RL_STEPS", "2"), "ALGO": "dapo", "REWARD": "chexbert+radgraph"}
            t0 = time.time()
            try:
                p = subprocess.run([sys.executable, str(Path(__file__).resolve()), feats_path, str(out)], env=env,
                                   capture_output=True, text=True, timeout=1500, check=False)
                rc, err = p.returncode, p.stderr
            except subprocess.TimeoutExpired as e:
                rc, err = "timeout", str(e.stderr or "")
            rec = json.loads(out.read_text()) if out.exists() else {}
            rec.update(returncode=rc, seconds=round(time.time() - t0, 1))
            if rc:
                rec["stderr_tail"] = err[-1500:]
            results[key] = rec
            (out_dir / "results.json").write_text(json.dumps(results, indent=1, default=str))
            f = rec.get("forward", {})
            print(key, "rc", rc, "| first non-finite:", {m: v["first_nonfinite"] for m, v in f.items()},
                  "| sft:", {k: rec.get("sft", {}).get(k) for k in ("train_nll", "s", "peak_gb")},
                  "| rl s:", [x.get("s") for x in rec.get("rl_log", [])], flush=True)


if __name__ == "__main__":
    if os.environ.get("PROBE_CHILD") == "1":
        child(*sys.argv[1:3])
    else:
        parent(sys.argv[1])
