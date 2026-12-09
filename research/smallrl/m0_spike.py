# M0 feasibility spike for the small-model RL study (spec: research/smallrl/tasks/m0-spike.md).
#
# Measures, on one Kaggle T4 (16 GB, fp16 only): RAD-DINO feature speed, then for each small decoder a short LoRA SFT
# and one GRPO step (memory, speed, finite losses, fp16 train/inference log-prob mismatch), then the speed of the
# clinical reward scorers. It trains nothing real. A failed part records its error and the script goes on.
#
# Kaggle: add the dataset "raddar/chest-xrays-indiana-university"; GPU on; internet on.
# Local: SMOKE=1 runs tiny settings on CPU/MPS (synthetic images when IU-Xray is absent).
import contextlib
import gc
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get("SMOKE") == "1"
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
CUDA = DEV == "cuda"
OUT_DIR = Path(os.environ.get("OUT_DIR") or ("/kaggle/working" if Path("/kaggle/working").exists() else "m0_out"))
N_IMG_STUDIES, N_STUDY, POOL = (4, 4, 12) if SMOKE else (128, 64, 12)   # 2 images per study
DECODERS = (["HuggingFaceTB/SmolLM-135M"] if SMOKE else
            ["HuggingFaceTB/SmolLM2-360M", "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base"])
STEPS_SFT, BATCH_SFT = (3, 2) if SMOKE else (30, 8)
B_PROMPT, G, MAX_NEW, MICRO = (2, 2, 16, 2) if SMOKE else (16, 8, 120, 16)
R_N = 8 if SMOKE else 256
PROMPT = "Findings and impression:"
# fp16: fp16 weights + fp16 autocast. fp32w: fp32 weights (fp32 residual stream) + fp16 autocast for matmuls.
PRECISIONS = ["fp32w", "fp16"]


def amp():
    return torch.autocast("cuda", dtype=torch.float16) if CUDA else contextlib.nullcontext()


def sync():
    if CUDA:
        torch.cuda.synchronize()
    elif DEV == "mps":
        torch.mps.synchronize()


def peak_gb():
    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if CUDA else None


def free():
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def part(results, key, fn, *args):
    """Run one part; record its numbers, or its error, plus seconds; never raise."""
    rec, t0, out = {}, time.time(), None
    try:
        out = fn(rec, *args)
    except Exception as e:  # a spike reports failures instead of stopping
        rec["error"] = f"{type(e).__name__}: {e}"[:2000]
        rec["trace"] = traceback.format_exc(limit=6)[-3000:]
    rec["seconds"] = round(time.time() - t0, 1)
    results[key] = rec
    print(f"{key}: {rec['seconds']} s, {'error: ' + rec['error'][:300] if 'error' in rec else 'ok'}", flush=True)
    return out


# ---------------------------------------------------------------- data (loader as in reproduce/rl_acrgnet.py)
def find_iu_xray() -> Path:
    roots = ([Path(os.environ["IU_XRAY_DIR"])] if os.environ.get("IU_XRAY_DIR") else
             [Path("/kaggle/input"), Path.cwd()])
    for root in roots:
        hits = sorted(root.glob("**/indiana_reports.csv")) if root.exists() else []
        if hits:
            return hits[0].parent
    raise FileNotFoundError("IU-Xray not found: attach raddar/chest-xrays-indiana-university or set IU_XRAY_DIR")


def part_data(rec):
    try:
        root = find_iu_xray()
    except FileNotFoundError:
        if not SMOKE:
            raise
        from PIL import Image
        reports = ["The heart is normal in size. The lungs are clear.", "There is a small right pleural effusion."]
        studies = [{"report": reports[i % 2], "images": [Image.new("RGB", (518, 518), (i * 20,) * 3)] * 2}
                   for i in range(N_IMG_STUDIES)]
        rec.update(source="synthetic", n=len(studies))
        return studies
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
            studies.append({"report": text, "images": [files[fr[0]], files[(la or fr)[0]]]})
        if len(studies) == N_IMG_STUDIES:
            break
    rec.update(source=str(root), n=len(studies), png_files=len(files))
    return studies


# ---------------------------------------------------------------- part 1: frozen RAD-DINO features
def part_encoder(rec, studies):
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    dtype = torch.float16 if CUDA else torch.float32
    proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
    enc = AutoModel.from_pretrained("microsoft/rad-dino", dtype=dtype).to(DEV).eval()
    imgs = [im for s in studies for im in s["images"]]          # frontal, lateral, frontal, lateral, ...
    feats, g = [], None
    sync()
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(imgs), 32):
            batch = [Image.open(p).convert("RGB") if isinstance(p, Path) else p for p in imgs[i:i + 32]]
            px = proc(images=batch, return_tensors="pt")["pixel_values"].to(DEV, dtype)
            tok = enc(pixel_values=px).last_hidden_state[:, 1:]  # drop CLS
            g = math.isqrt(tok.shape[1])
            assert g * g == tok.shape[1], f"patch tokens {tok.shape[1]} are not a square grid"
            grid = tok.float().reshape(len(batch), g, g, -1).permute(0, 3, 1, 2)
            grid = grid if CUDA else grid.cpu()                   # MPS cannot pool 37 -> 12 (non-divisible)
            feats.append(F.adaptive_avg_pool2d(grid, POOL).flatten(2).transpose(1, 2).cpu())
    sync()
    sec = time.time() - t0
    f = torch.cat(feats).view(len(studies), 2, POOL * POOL, -1)
    rec.update(images=len(imgs), images_per_s=round(len(imgs) / sec, 1), input_px=list(px.shape[-2:]), grid=g,
               pooled_tokens_per_view=POOL * POOL, finite=bool(torch.isfinite(f).all()),
               abs_max=round(float(f.abs().max()), 2), peak_gb=peak_gb(), mb_per_image_fp16_pooled=round(
                   POOL * POOL * f.shape[-1] * 2 / 2**20, 3), mb_per_image_fp16_full=round(g * g * f.shape[-1] * 2 / 2**20, 3))
    del enc
    free()
    return f[:N_STUDY]


# ---------------------------------------------------------------- the writer: visual prefix + small LM with LoRA
class Writer(nn.Module):
    def __init__(self, lm, d_img=768):
        super().__init__()
        self.lm = lm
        d = lm.get_input_embeddings().embedding_dim
        self.proj = nn.Sequential(nn.Linear(d_img, d), nn.GELU(), nn.Linear(d, d))
        self.view = nn.Embedding(2, d)

    def prefix(self, f, p_ids):
        """f (B, 2, P, 768) -> embeddings of [frontal tokens, lateral tokens, prompt] (B, 2P + Lp, d)."""
        with amp():
            vis = (self.proj(f) + self.view.weight[None, :, None, :]).flatten(1, 2)
        e = self.lm.get_input_embeddings()(p_ids.expand(len(f), -1))
        return torch.cat([vis.to(e.dtype), e], 1)


def gen_logp(w, pre, gen, valid):
    """Log-prob of each generated token by teacher forcing on [prefix, gen]; logits only where needed."""
    emb = torch.cat([pre, w.lm.get_input_embeddings()(gen)], 1)
    mask = torch.cat([torch.ones(pre.shape[:2], dtype=torch.long, device=DEV), valid.long()], 1)
    with amp():
        logits = w.lm(inputs_embeds=emb, attention_mask=mask, logits_to_keep=gen.shape[1] + 1).logits
    return -F.cross_entropy(logits[:, :-1].float().transpose(1, 2), gen, reduction="none")


def up_to_first_eos(gen, eos):
    is_eos = (gen == eos).long()
    return ((is_eos.cumsum(1) - is_eos) == 0).float()


def unigram_f1(a, b):
    x, y = Counter(a.lower().split()), Counter(b.lower().split())
    common = sum((x & y).values())
    if not common:
        return 0.0
    p, r = common / sum(x.values()), common / sum(y.values())
    return 2 * p * r / (p + r)


# ---------------------------------------------------------------- part 2: short LoRA SFT
def part_sft(rec, name, feats, reports, precision="fp32w"):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    free()
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "right"
    lm = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float16 if CUDA and precision == "fp16" else torch.float32).to(DEV)
    lm = get_peft_model(lm, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear",
                                       task_type="CAUSAL_LM"))
    w = Writer(lm).to(DEV)
    train = [p for p in w.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in train), "trainable parameters must be fp32 (GradScaler)"
    p_ids = tok(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids.to(DEV)
    opt, scaler = torch.optim.AdamW(train, lr=2e-4), torch.amp.GradScaler("cuda", enabled=CUDA)
    times, losses = [], []
    w.train()
    for _ in range(STEPS_SFT):
        idx = random.sample(range(len(feats)), min(BATCH_SFT, len(feats)))
        tgt = tok([reports[i] + tok.eos_token for i in idx], add_special_tokens=False, padding=True,
                  truncation=True, max_length=160, return_tensors="pt").to(DEV)
        sync()
        t0 = time.time()
        pre = w.prefix(feats[idx].to(DEV), p_ids)
        emb = torch.cat([pre, lm.get_input_embeddings()(tgt.input_ids)], 1)
        mask = torch.cat([torch.ones(pre.shape[:2], dtype=torch.long, device=DEV), tgt.attention_mask], 1)
        labels = torch.cat([torch.full(pre.shape[:2], -100, device=DEV),
                            tgt.input_ids.masked_fill(tgt.attention_mask == 0, -100)], 1)
        with amp():
            loss = lm(inputs_embeds=emb, attention_mask=mask, labels=labels).loss
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sync()
        times.append(time.time() - t0)
        losses.append(loss.item())
    with torch.no_grad(), amp():                         # where does fp16 overflow, if it does?
        out = lm(inputs_embeds=emb, attention_mask=mask, output_hidden_states=True)
    hs = [float(h.float().abs().amax()) for h in out.hidden_states]
    rec.update(hidden_abs_max_per_layer=[round(x, 1) for x in hs], nonfinite_hidden_layers=sum(not math.isfinite(x) for x in hs),
               logits_finite=bool(torch.isfinite(out.logits).all()))
    rec.update(total_m=round(sum(p.numel() for p in w.parameters()) / 1e6, 1),
               trainable_m=round(sum(p.numel() for p in train) / 1e6, 2),
               s_per_step=round(statistics.median(times[1:] or times), 3), batch=BATCH_SFT,
               visual_tokens=pre.shape[1] - p_ids.shape[1], loss_first=round(losses[0], 3),
               loss_last=round(losses[-1], 3), all_finite=all(math.isfinite(x) for x in losses), peak_gb=peak_gb())
    return w, tok, p_ids


# ---------------------------------------------------------------- part 3: rollouts and one GRPO step
def part_rl(rec, w, tok, p_ids, feats, reports):
    from transformers import GenerationConfig
    free()
    f, refs = feats[:B_PROMPT].to(DEV), reports[:B_PROMPT]
    cfg = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=MAX_NEW,
                           num_return_sequences=G, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    w.eval()
    with torch.no_grad():
        pre = w.prefix(f, p_ids)
        ones = torch.ones(pre.shape[:2], dtype=torch.long, device=DEV)
        sync()
        t0 = time.time()
        with amp():
            gen = w.lm.generate(inputs_embeds=pre, attention_mask=ones, generation_config=cfg)
        sync()
        gen_s = time.time() - t0
    valid = up_to_first_eos(gen, tok.eos_token_id)
    texts = tok.batch_decode(gen, skip_special_tokens=True)
    r = torch.tensor([unigram_f1(t, refs[i // G]) for i, t in enumerate(texts)], device=DEV)  # grouped per prompt
    rec.update(sequences=len(gen), gen_s=round(gen_s, 2), gen_tokens=int(valid.sum()),
               tokens_per_s=round(float(valid.sum()) / gen_s, 1), mean_len=round(float(valid.sum(1).mean()), 1),
               peak_gb_generate=peak_gb(), samples=[t[:200] for t in texts[:2]])

    # fp16 train/inference mismatch: sampler log-probs vs teacher-forced log-probs of the same tokens
    with torch.no_grad():
        with amp():
            o = w.lm.generate(inputs_embeds=pre[:1], attention_mask=ones[:1], generation_config=cfg,
                              return_dict_in_generate=True, output_scores=True)
        lp_gen = torch.log_softmax(torch.stack(o.scores, 1).float(), -1).gather(-1, o.sequences[..., None])[..., 0]
        v1 = up_to_first_eos(o.sequences, tok.eos_token_id)
        lp_tf = gen_logp(w, pre[:1].repeat_interleave(G, 0), o.sequences, v1)
        d = (lp_gen - lp_tf).abs() * v1
        rec.update(mismatch_mean_abs=float(d.sum() / v1.sum()), mismatch_max_abs=float(d.max()))

    r2 = r.view(-1, G)
    adv = ((r2 - r2.mean(1, keepdim=True)) / (r2.std(1, keepdim=True) + 1e-4)).view(-1, 1)
    fr = f.repeat_interleave(G, 0)
    with torch.no_grad():
        old = torch.cat([gen_logp(w, w.prefix(fr[i:i + MICRO], p_ids), gen[i:i + MICRO], valid[i:i + MICRO])
                         for i in range(0, len(gen), MICRO)])
    train = [p for p in w.parameters() if p.requires_grad]
    opt, scaler = torch.optim.AdamW(train, lr=1e-5), torch.amp.GradScaler("cuda", enabled=CUDA)
    w.train()
    sync()
    t0, diff, total = time.time(), 0.0, 0.0
    for i in range(0, len(gen), MICRO):
        v = valid[i:i + MICRO]
        new = gen_logp(w, w.prefix(fr[i:i + MICRO], p_ids), gen[i:i + MICRO], v)
        diff = max(diff, float(((new.detach() - old[i:i + MICRO]).abs() * v).max()))
        ratio = (new - old[i:i + MICRO]).exp()
        a = adv[i:i + MICRO]
        loss = -(torch.minimum(ratio * a, ratio.clamp(0.8, 1.28) * a) * v).sum() / valid.sum()
        scaler.scale(loss).backward()
        total += loss.item()
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    sync()
    rec.update(grpo_step_s=round(time.time() - t0, 2), micro_batch=MICRO, loss=round(total, 4),
               loss_finite=math.isfinite(total), max_abs_logp_diff_grad_vs_nograd=diff, reward_mean=round(float(r.mean()), 3),
               peak_gb_train=peak_gb())


# ---------------------------------------------------------------- part 4: clinical reward scorers (own process)
REWARD_CODE = r'''
import json, sys, time
pairs = json.load(open(sys.argv[1]))
hyps, refs = pairs["hyps"], pairs["refs"]
out = {}
def timed(name, make):
    try:
        t0 = time.time(); scorer = make(); t1 = time.time()
        res = scorer(hyps=hyps, refs=refs); t2 = time.time()
        out[name] = {"load_s": round(t1 - t0, 1), "s_per_100": round(100 * (t2 - t1) / len(hyps), 2),
                     "returns": type(res).__name__, "len": len(res) if hasattr(res, "__len__") else None,
                     "items": [repr(x)[:200] for x in (res if isinstance(res, (tuple, list)) else [res])][:4]}
    except Exception as e:
        out[name] = {"error": f"{type(e).__name__}: {e}"[:1500]}
def chexbert():
    from f1chexbert import F1CheXbert
    return F1CheXbert(device="cuda")
def radgraph():
    from radgraph import F1RadGraph
    return F1RadGraph(reward_level="partial", model_type="radgraph-xl")
timed("f1chexbert", chexbert)
timed("radgraph", radgraph)
print("JSON:" + json.dumps(out))
'''


def part_rewards(rec, reports):
    if SMOKE or not CUDA:
        rec["skipped"] = "SMOKE or no CUDA"
        return
    pip = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "f1chexbert", "radgraph"],
                         capture_output=True, text=True, check=False)
    rec["pip_returncode"] = pip.returncode
    rec["pip_stderr_tail"] = pip.stderr[-800:]
    refs = (reports * (R_N // max(len(reports), 1) + 1))[:R_N]
    hyps = refs[1:] + refs[:1]                                      # mismatched pairs, so scores are not all 1
    pairs = OUT_DIR / "reward_pairs.json"
    pairs.write_text(json.dumps({"hyps": hyps, "refs": refs}))
    p = subprocess.run([sys.executable, "-c", REWARD_CODE, str(pairs)], capture_output=True, text=True,
                       timeout=2400, check=False)
    line = next((x for x in p.stdout.splitlines() if x.startswith("JSON:")), None)
    rec.update(json.loads(line[5:]) if line else {"error": "no result", "stderr_tail": p.stderr[-2000:]})
    rec["pairs"] = len(refs)


def part_env(rec, t_start):
    import peft
    import transformers
    rec.update(torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__, device=DEV,
               gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if CUDA else [],
               total_min=round((time.time() - t_start) / 60, 1), smoke=SMOKE)


def save(results):
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=1, default=str))


def child():
    """One (decoder, precision) in its own process: a CUDA device-side assert cannot poison the other runs."""
    name, precision = os.environ["ONLY_DECODER"], os.environ["PRECISION"]
    data = torch.load(OUT_DIR / "spike_feats.pt")
    res = {}
    path = OUT_DIR / f"child_{name.replace('/', '_')}_{precision}.json"
    out = part(res, "sft", part_sft, name, data["feats"], data["reports"], precision)
    path.write_text(json.dumps(res, default=str))
    if out:
        part(res, "rl", part_rl, *out, data["feats"], data["reports"])
    path.write_text(json.dumps(res, default=str))


def main():
    t_start = time.time()
    torch.manual_seed(0)
    random.seed(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if os.environ.get("ONLY_DECODER"):
        return child()
    results = {"decoders": {}}
    studies = part(results, "data", part_data) or []
    save(results)
    feats = part(results, "encoder", part_encoder, studies) if studies else None
    save(results)
    if feats is not None:
        torch.save({"feats": feats, "reports": [s["report"] for s in studies[:len(feats)]]}, OUT_DIR / "spike_feats.pt")
        script = Path(globals().get("__file__") or sys.argv[0]).resolve()
        for name in DECODERS:
            for precision in (PRECISIONS if CUDA else ["fp32w"]):
                key, t0 = f"{name} | {precision}", time.time()
                p = subprocess.run([sys.executable, str(script)], env={**os.environ, "ONLY_DECODER": name,
                                   "PRECISION": precision}, capture_output=True, text=True, timeout=1800, check=False)
                path = OUT_DIR / f"child_{name.replace('/', '_')}_{precision}.json"
                rec = json.loads(path.read_text()) if path.exists() else {}
                rec.update(returncode=p.returncode, seconds=round(time.time() - t0, 1))
                if p.returncode:
                    rec["stderr_tail"] = p.stderr[-1500:]
                results["decoders"][key] = rec
                print(f"{key}: rc={p.returncode}, sft={'error' not in rec.get('sft', {'error': 1})}, "
                      f"rl={'error' not in rec.get('rl', {'error': 1})}", flush=True)
                save(results)
    part(results, "rewards", part_rewards, [s["report"] for s in studies])
    part(results, "env", part_env, t_start)
    save(results)
    print(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
