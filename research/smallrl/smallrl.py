# %% [markdown]
# # Small-model RL for chest X-ray reports (design: research/smallrl/DESIGN.md)
#
# A frozen RAD-DINO encoder (features cached once) feeds a small LM with LoRA through a 2-layer projector. Stages:
# `STAGE=sft` trains projector + LoRA on IU-Xray findings (R2Gen split) and evaluates it next to two floors;
# `STAGE=rl` merges the SFT adapter, trains a fresh LoRA with one of the RL methods in `ALGOS`, and evaluates.
# One loss covers every RL method; each is a row of flags in `ALGOS`, checked against the papers on 2026-12-08.
#
# Kaggle: attach "raddar/chest-xrays-indiana-university"; GPU and internet on; for `rl`, also attach the output of
# the `sft` run. Local: `SMOKE=1` runs everything tiny on CPU/MPS with synthetic images and a unigram reward.

# %%
import json
import math
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get("SMOKE") == "1"
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
CUDA = DEV == "cuda"
OUT_DIR = Path(os.environ.get("OUT_DIR") or ("/kaggle/working" if Path("/kaggle/working").exists() else
                                             "/tmp/smallrl_smoke" if SMOKE else "smallrl_out"))
SPLIT_FILE = os.environ.get("SPLIT_FILE") or str(Path(__file__).resolve().parent / "data" / "iu_r2gen_split.json")
STAGE = os.environ.get("STAGE", "sft")
DECODER = os.environ.get("DECODER") or ("HuggingFaceTB/SmolLM-135M" if SMOKE else "Qwen/Qwen3-0.6B-Base")
ALGO = os.environ.get("ALGO", "dapo")
REWARD = os.environ.get("REWARD") or ("unigram" if SMOKE else "chexbert+radgraph")   # components joined by "+"
SEED = int(os.environ.get("SEED", "0"))
# fp16: fp16 weights. fp32w: fp32 weights, fp16 autocast. fp32: no fp16 anywhere (T4 has no bf16).
PRECISION = os.environ.get("PRECISION", "fp16")
POOL, LORA_R, PROMPT = 12, 16, "Findings:"
LR_SFT, BATCH_SFT, SFT_EPOCHS, PATIENCE = 2e-4, 16, (2 if SMOKE else 15), 2
LR_RL, B_STUDIES, G, MINIBATCHES = 1e-5, (2 if SMOKE else 16), (2 if SMOKE else 8), 4
RL_STEPS = int(os.environ.get("RL_STEPS") or (2 if SMOKE else 300))
MAX_NEW, MICRO, EVAL_BATCH = (16 if SMOKE else 150), (2 if SMOKE else 16), (4 if SMOKE else 32)
N_BOOT = 20 if SMOKE else 1000
CHEXBERT_14 = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
               "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
               "Support Devices", "No Finding"]
TOP5 = [1, 4, 5, 7, 9]   # Cardiomegaly, Edema, Consolidation, Atelectasis, Pleural Effusion


def amp():
    return torch.autocast("cuda", dtype=torch.float16) if CUDA and PRECISION != "fp32" else nullcontext()


def peak_gb():
    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if CUDA else None

# %% [markdown]
# ## RL objectives
# Inputs, for N sampled reports of at most T tokens:
# - `new`: (N, T) token log-probs under the policy being trained (with gradient);
# - `old`: (N, T) the same under the policy that sampled them (no gradient);
# - `ref`: (N, T) under the frozen SFT model, only for the KL term (no gradient);
# - `mask`: (N, T) 1 for the report's tokens up to and including the end token;
# - rewards `r`: (B, G), G samples for each of B studies, row-major (sample j of study i is row i*G + j).

# %%
# baseline, divide by group std, loss aggregation, importance ratio, clip (low, high), KL weight
ALGOS = {
    "scst":   ("greedy", False, "seq_sum",  None,    None,          0.0),   # Rennie 2017 (1612.00563)
    "rloo":   ("loo",    False, "seq_sum",  None,    None,          0.0),   # Ahmadian 2024 (2402.14740)
    "grpo":   ("mean",   True,  "seq_mean", "token", (0.2, 0.2),    0.04),  # Shao 2024 (2402.03300)
    "drgrpo": ("mean",   False, "const",    "token", (0.2, 0.2),    0.0),   # Liu 2025: no std, no length division
    "dapo":   ("mean",   True,  "token",    "token", (0.2, 0.28),   0.0),   # Yu 2025: clip-higher, token-level loss
    "gspo":   ("mean",   True,  "seq_mean", "seq",   (3e-4, 4e-4),  0.0),   # Zheng 2025 §5.1: clip 3e-4 / 4e-4
    "cispo":  ("mean",   True,  "token",    "is",    (None, 4.0),   0.0),   # MiniMax-M1 Eq. 4-5; ScaleRL eps_max
}
STD_EPS = 1e-4


def group_advantages(r, algo, r_greedy=None):
    """(B, G) rewards -> (B, G) advantages. `r_greedy` (B,) is the greedy decode's reward, used by SCST only."""
    base, by_std = ALGOS[algo][:2]
    if base == "greedy":
        a = r - r_greedy[:, None]
    elif base == "loo":
        a = r - (r.sum(1, keepdim=True) - r) / (r.shape[1] - 1)
    else:
        a = r - r.mean(1, keepdim=True)
    return a / (r.std(1, keepdim=True) + STD_EPS) if by_std else a


def keep_informative(r):
    """DAPO dynamic sampling: a group whose rewards are all equal has zero advantage, so it only dilutes the batch.
    shortcut: the caller drops such groups instead of resampling to refill the batch; refill if many are dropped."""
    return r.std(1) > 0


def loss_denominator(algo, mask, max_len):
    """Computed once over the whole batch, so micro-batches add up to the same loss as one big batch."""
    agg = ALGOS[algo][2]
    if agg == "token":
        return mask.sum().clamp(min=1)
    if agg == "const":                       # Dr. GRPO: a constant, so long and short reports weigh the same per token
        return torch.tensor(float(mask.shape[0] * max_len), device=mask.device)
    return torch.tensor(float(mask.shape[0]), device=mask.device)


def policy_loss(new, old, adv, mask, algo, denom, ref=None):
    """Loss of one micro-batch; `adv` (N,) per report; `denom` from `loss_denominator` over the whole batch."""
    _, _, agg, ratio_kind, clip, beta = ALGOS[algo]
    a, lr = adv[:, None], (new - old) * mask     # masked log-ratio: padding can never overflow exp into inf * 0 = nan
    if ratio_kind == "seq":                  # GSPO: one length-normalised ratio per report, clipped per report
        n = mask.sum(1).clamp(min=1)
        s = (lr.sum(1) / n).exp()
        per_seq = -torch.minimum(s * adv, s.clamp(1 - clip[0], 1 + clip[1]) * adv)
        return per_seq.sum() / denom
    if ratio_kind is None:                   # REINFORCE (SCST, RLOO): on-policy, no ratio
        per_tok = -a * new * mask
    elif ratio_kind == "token":              # PPO-style clipped surrogate per token
        ratio = lr.exp()
        per_tok = -torch.minimum(ratio * a, ratio.clamp(1 - clip[0], 1 + clip[1]) * a)
    else:                                    # CISPO: clip the importance weight, keep every token's gradient
        w = lr.exp().clamp(max=clip[1]).detach()
        per_tok = -w * a * new
    if beta and ref is not None:             # k3 estimator of KL(pi || ref), as in GRPO
        d = (ref - new) * mask
        per_tok = per_tok + beta * (d.exp() - d - 1)
    per_tok = per_tok * mask
    if agg == "seq_mean":
        return (per_tok.sum(1) / mask.sum(1).clamp(min=1)).sum() / denom
    return per_tok.sum() / denom             # seq_sum, token, const


# %% [markdown]
# ## Data: IU-Xray findings on the R2Gen split (2,069 / 296 / 590)

# %%
def find_iu_xray() -> Path:
    roots = ([Path(os.environ["IU_XRAY_DIR"])] if os.environ.get("IU_XRAY_DIR") else
             [Path("/kaggle/input"), Path.cwd()])
    for root in roots:
        hits = sorted(root.glob("**/indiana_reports.csv")) if root.exists() else []
        if hits:
            return hits[0].parent
    raise FileNotFoundError("IU-Xray not found: attach raddar/chest-xrays-indiana-university or set IU_XRAY_DIR")


def load_iu(root: Path, split_file: str) -> dict:
    """{split: [{"uid", "report", "images": [first, second]}]}. First = a frontal view when there is one; second =
    a lateral (else another image, else the first again). Every split study was checked present on 2026-12-08."""
    import pandas as pd
    split = json.loads(Path(split_file).read_text())
    rep = pd.read_csv(root / "indiana_reports.csv").set_index("uid")
    proj = pd.read_csv(root / "indiana_projections.csv")
    files = {p.name: p for p in root.glob("**/*.png")}
    views = {uid: g for uid, g in proj.groupby("uid")}
    out = {}
    for name in ("train", "val", "test"):
        studies = []
        for uid in split[name]:
            g, text = views.get(uid), rep["findings"].get(uid)
            if g is None or not isinstance(text, str) or not text.strip():
                raise ValueError(f"split study {uid} has no projections or no findings")
            pick = lambda kind: [files[f] for f in g[g.projection == kind].filename if f in files]  # noqa: E731
            fr, la, anyv = pick("Frontal"), pick("Lateral"), [files[f] for f in g.filename if f in files]
            if not anyv:
                raise ValueError(f"split study {uid}: no image file found")
            first = (fr or la or anyv)[0]
            second = next((p for p in la + fr + anyv if p != first), first)
            studies.append({"uid": int(uid), "report": " ".join(text.split()), "images": [first, second]})
        out[name] = studies
    return out


def synthetic_splits():
    """SMOKE only: two report types whose image brightness differs, so there is something to learn."""
    from PIL import Image
    reports = ["The heart is normal in size. The lungs are clear.", "There is a small right pleural effusion."]
    mk = lambda i: {"uid": i, "report": reports[i % 2],  # noqa: E731
                    "images": [Image.new("RGB", (518, 518), (40 + 160 * (i % 2),) * 3)] * 2}
    return {"train": [mk(i) for i in range(8)], "val": [mk(i) for i in range(8, 12)],
            "test": [mk(i) for i in range(12, 16)]}


# %% [markdown]
# ## Frozen RAD-DINO features, cached once (12×12 pooled patch grid per view, fp16)

# %%
def feature_file():
    return f"features_raddino_p{POOL}{'_smoke' if SMOKE else ''}.pt"


def find_output(name):
    """A file written by this run or by an earlier Kaggle run attached as input."""
    for root in (OUT_DIR, Path("/kaggle/input")):
        hits = sorted(root.glob(f"**/{name}")) if root.exists() else []
        if hits:
            return hits[0]
    return None


@torch.no_grad()
def encode_studies(studies, bs=32):
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    dtype = torch.float16 if CUDA else torch.float32
    proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
    enc = AutoModel.from_pretrained("microsoft/rad-dino", dtype=dtype).to(DEV).eval()
    imgs = [im for s in studies for im in s["images"]]

    def pixels(p):   # PNG decoding and resizing are the bottleneck on Kaggle's CPUs (3.3 images/s on one thread)
        im = Image.open(p).convert("RGB") if isinstance(p, Path) else p
        return proc(images=im, return_tensors="pt")["pixel_values"][0]

    pooled = []
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        for i in range(0, len(imgs), bs):
            px = torch.stack(list(pool.map(pixels, imgs[i:i + bs])))
            tok = enc(pixel_values=px.to(DEV, dtype)).last_hidden_state
            g = math.isqrt(tok.shape[1] - 1)
            assert g * g == tok.shape[1] - 1, "RAD-DINO patch tokens are not a square grid"
            grid = tok[:, 1:].float().reshape(len(px), g, g, -1).permute(0, 3, 1, 2)
            grid = grid if CUDA else grid.cpu()              # MPS cannot pool 37 -> 12 (non-divisible)
            pooled.append(F.adaptive_avg_pool2d(grid, POOL).flatten(2).transpose(1, 2).half().cpu())
    f = torch.cat(pooled).view(len(studies), 2, POOL * POOL, -1)
    return {s["uid"]: f[i] for i, s in enumerate(studies)}


def get_features(splits):
    path = find_output(feature_file())
    if path:
        return torch.load(path)
    feats = encode_studies([s for v in splits.values() for s in v])
    torch.save(feats, OUT_DIR / feature_file())
    return feats


def stack(feats, studies):
    return torch.stack([feats[s["uid"]] for s in studies]).float().to(DEV)


# %% [markdown]
# ## The writer: visual prefix + small LM with LoRA

# %%
class Writer(nn.Module):
    def __init__(self, lm, d_img=768):
        super().__init__()
        self.lm = lm
        emb = lm.get_input_embeddings().weight
        d = emb.shape[1]
        self.proj = nn.Sequential(nn.Linear(d_img, d), nn.GELU(), nn.Linear(d, d))
        self.view = nn.Embedding(2, d)
        nn.init.zeros_(self.view.weight)   # the N(0,1) default made image tokens 8-33x word-vector size: fp16 inf on T4
        self.register_buffer("e_rms", emb.detach().float().pow(2).mean().sqrt())

    def prefix(self, f, p_ids):
        """f (B, 2, P, 768) -> embeddings of [view-1 tokens, view-2 tokens, prompt]: (B, 2P + Lp, d)."""
        with amp():
            vis = (self.proj(f) + self.view.weight[None, :, None, :]).flatten(1, 2)
        vis = F.rms_norm(vis.float(), (vis.shape[-1],)) * self.e_rms   # image tokens at word-vector scale, always
        e = self.lm.get_input_embeddings()(p_ids.expand(len(f), -1))
        return torch.cat([vis.to(e.dtype), e], 1)


def build_writer(sft_dir=None):
    """Fresh LoRA on the decoder. With `sft_dir`: merge the SFT adapter first and freeze the SFT projector, so the
    adapter-disabled model is exactly the SFT model (the KL reference) and RL trains only the new LoRA."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(DECODER)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "right"
    lm = AutoModelForCausalLM.from_pretrained(
        DECODER, dtype=torch.float16 if CUDA and PRECISION == "fp16" else torch.float32).to(DEV)
    if sft_dir:
        lm = PeftModel.from_pretrained(lm, str(sft_dir)).merge_and_unload()
    # SFT at batch 16 x ~440 tokens needed more than a T4's 14.5 GB; recomputing activations costs ~1/3 more compute
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm = get_peft_model(lm, LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.0, target_modules="all-linear",
                                       task_type="CAUSAL_LM"))
    w = Writer(lm).to(DEV)
    if sft_dir:
        state = torch.load(Path(sft_dir) / "proj.pt")
        w.proj.load_state_dict(state["proj"])
        w.view.load_state_dict(state["view"])
        w.proj.requires_grad_(False)
        w.view.requires_grad_(False)
    assert all(p.dtype == torch.float32 for p in w.parameters() if p.requires_grad), "trainable params must be fp32"
    return w, tok, tok(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids.to(DEV)


def save_writer(w, path):
    path.mkdir(parents=True, exist_ok=True)
    w.lm.save_pretrained(str(path))
    torch.save({"proj": w.proj.state_dict(), "view": w.view.state_dict()}, path / "proj.pt")


def trainable(w):
    return [p for p in w.parameters() if p.requires_grad]


# %% [markdown]
# ## SFT: projector + LoRA, early stopping on validation loss

# %%
def report_nll(w, tok, p_ids, f, reports, per_study=False):
    """Mean token NLL of `reports` given features `f` (teacher forcing)."""
    tgt = tok([r + tok.eos_token for r in reports], add_special_tokens=False, padding=True, truncation=True,
              max_length=MAX_NEW, return_tensors="pt").to(DEV)
    pre = w.prefix(f, p_ids)
    emb = torch.cat([pre, w.lm.get_input_embeddings()(tgt.input_ids)], 1)
    mask = torch.cat([torch.ones(pre.shape[:2], dtype=torch.long, device=DEV), tgt.attention_mask], 1)
    with amp():
        logits = w.lm(inputs_embeds=emb, attention_mask=mask, logits_to_keep=tgt.input_ids.shape[1] + 1).logits
    ids = tgt.input_ids.masked_fill(tgt.attention_mask == 0, -100)   # ignored, not multiplied by 0: NaN-safe
    nll = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), ids, reduction="none", ignore_index=-100)
    m = tgt.attention_mask.float()
    return (nll * m).sum(1) / m.sum(1) if per_study else (nll * m).sum() / m.sum()


def train_sft(w, tok, p_ids, feats, splits, log):
    opt, scaler = torch.optim.AdamW(trainable(w), lr=LR_SFT), torch.amp.GradScaler("cuda", enabled=CUDA)
    train, val = splits["train"], splits["val"]
    best, bad, snapshot = math.inf, 0, None
    for ep in range(SFT_EPOCHS):
        w.train()
        order = random.sample(train, len(train))
        t0, losses = time.time(), []
        for i in range(0, len(order), BATCH_SFT):
            b = order[i:i + BATCH_SFT]
            loss = report_nll(w, tok, p_ids, stack(feats, b), [s["report"] for s in b])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        w.eval()
        with torch.no_grad():
            v = np.mean([report_nll(w, tok, p_ids, stack(feats, val[i:i + EVAL_BATCH]),
                                    [s["report"] for s in val[i:i + EVAL_BATCH]]).item()
                         for i in range(0, len(val), EVAL_BATCH)])
        log.append({"epoch": ep, "train_nll": float(np.mean(losses)), "val_nll": float(v),
                    "s": round(time.time() - t0, 1), "peak_gb": peak_gb()})
        print(log[-1], flush=True)
        if not math.isfinite(v):
            raise FloatingPointError(f"validation NLL is {v} after epoch {ep}: see PRECISION")
        if v < best - 1e-4:
            best, bad = v, 0
            snapshot = {n: p.detach().clone() for n, p in w.named_parameters() if p.requires_grad}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    with torch.no_grad():
        for n, p in w.named_parameters():
            if n in snapshot:
                p.copy_(snapshot[n])
    return best


# %% [markdown]
# ## Generation

# %%
def up_to_first_eos(gen, eos):
    is_eos = (gen == eos).long()
    return ((is_eos.cumsum(1) - is_eos) == 0).float()


@torch.no_grad()
def generate(w, tok, p_ids, f, sample=False, n=1):
    """Greedy (evaluation) or temperature-1 sampling of n reports per study; outputs grouped per study."""
    from transformers import GenerationConfig
    kw = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0) if sample else dict(do_sample=False)
    cfg = GenerationConfig(max_new_tokens=MAX_NEW, num_return_sequences=n, pad_token_id=tok.pad_token_id,
                           eos_token_id=tok.eos_token_id, **kw)
    w.eval()
    pre = w.prefix(f, p_ids)
    with amp():
        gen = w.lm.generate(inputs_embeds=pre, attention_mask=torch.ones(pre.shape[:2], dtype=torch.long, device=DEV),
                            generation_config=cfg)
    return gen, up_to_first_eos(gen, tok.eos_token_id), [t.strip() for t in tok.batch_decode(gen, skip_special_tokens=True)]


def write_reports(w, tok, p_ids, feats, studies):
    return [t for i in range(0, len(studies), EVAL_BATCH)
            for t in generate(w, tok, p_ids, stack(feats, studies[i:i + EVAL_BATCH]))[2]]


# %% [markdown]
# ## Rewards and clinical labels (f1chexbert 0.0.2 and radgraph 0.1.18, read 2026-12-08)

# %%
def unigram_f1(a, b):
    x, y = Counter(a.lower().split()), Counter(b.lower().split())
    common = sum((x & y).values())
    if not common:
        return 0.0
    p, r = common / sum(x.values()), common / sum(y.values())
    return 2 * p * r / (p + r)


def example_f1(h, r):
    """Per-report F1 over the 14 CheXbert labels (No Finding included); both empty counts as agreement."""
    tp, denom = (h & r).sum(1), h.sum(1) + r.sum(1)
    return np.where(denom == 0, 1.0, 2 * tp / np.maximum(denom, 1))


class Scorer:
    """CheXbert labels (batched; same model, tokenizer and 'rrg' mapping as f1chexbert, where uncertain counts as
    positive) and RadGraph-XL partial F1. Reference labels and graphs are cached by study uid."""

    def __init__(self, need):
        self.cx = self.rg = None
        self.ref_labels, self.ref_graphs = {}, {}
        if "chexbert" in need:
            from f1chexbert import F1CheXbert
            from f1chexbert.f1chexbert import CACHE_DIR
            from huggingface_hub import hf_hub_download
            ckpt = Path(CACHE_DIR) / "chexbert.pth"
            if not ckpt.exists():   # f1chexbert 0.0.2 downloads with an argument huggingface_hub no longer has
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                ckpt.symlink_to(hf_hub_download("StanfordAIMI/RRG_scorers", "chexbert.pth"))
            self.cx = F1CheXbert(device=DEV if CUDA else "cpu")
        if "radgraph" in need:
            from radgraph import F1RadGraph
            self.rg = F1RadGraph(reward_level="partial", model_type="radgraph-xl", batch_size=32)

    @torch.no_grad()
    def labels(self, texts, bs=64):
        import pandas as pd
        from f1chexbert.f1chexbert import generate_attention_masks, tokenize
        out = []
        for i in range(0, len(texts), bs):
            ids = tokenize(pd.Series(list(texts[i:i + bs]), dtype=str), self.cx.tokenizer)
            lens = [len(x) for x in ids]
            batch = torch.zeros(len(ids), max(lens), dtype=torch.long)
            for j, x in enumerate(ids):
                batch[j, :len(x)] = torch.tensor(x)
            heads = self.cx.model(batch.to(self.cx.device), generate_attention_masks(batch, lens, self.cx.device))
            cls = torch.stack([h.argmax(1) for h in heads], 1).cpu().numpy()
            out.append(((cls == 1) | (cls == 3)).astype(np.int64))
        return np.concatenate(out) if out else np.zeros((0, 14), np.int64)

    def graphs(self, texts):
        idx = [i for i, t in enumerate(texts) if t.strip()]
        ann = self.rg.radgraph([texts[i] for i in idx]) if idx else {}
        res = [None] * len(texts)
        for k, i in enumerate(idx):
            res[i] = ann[str(k)]
        return res

    def ref(self, studies):
        new = [s for s in studies if s["uid"] not in self.ref_labels]
        if new:
            texts = [s["report"] for s in new]
            labs = self.labels(texts) if self.cx else [None] * len(new)
            grs = self.graphs(texts) if self.rg else [None] * len(new)
            for s, lab, gr in zip(new, labs, grs):
                self.ref_labels[s["uid"]], self.ref_graphs[s["uid"]] = lab, gr
        return [self.ref_labels[s["uid"]] for s in studies], [self.ref_graphs[s["uid"]] for s in studies]

    def chexbert(self, hyps, studies):
        rl = np.stack(self.ref(studies)[0])
        return example_f1(self.labels(hyps), rl)

    def radgraph(self, hyps, studies):
        from radgraph.rewards import compute_reward
        rg = self.ref(studies)[1]
        return np.array([0.0 if h is None or r is None else float(compute_reward(h, r, "partial"))
                         for h, r in zip(self.graphs(hyps), rg)])


def reward_components(scorer, hyps, studies):
    """{component: (N,) array} for every component named in REWARD."""
    out = {}
    for c in REWARD.split("+"):
        if c == "unigram":
            out[c] = np.array([unigram_f1(h, s["report"]) for h, s in zip(hyps, studies)])
        elif c == "chexbert":
            out[c] = scorer.chexbert(hyps, studies)
        elif c == "radgraph":
            out[c] = scorer.radgraph(hyps, studies)
        else:
            raise ValueError(f"unknown reward component {c}")
    return out


def combine_rewards(comps, g, gdpo=True):
    """GDPO-style: normalise each component within its group of g samples, then add. One component, or gdpo=False
    (SCST, whose greedy baseline is a single sample): the plain sum."""
    if len(comps) == 1 or not gdpo:
        return sum(comps.values())
    total = 0.0
    for v in comps.values():
        v = v.reshape(-1, g)
        total = total + (v - v.mean(1, keepdims=True)) / (v.std(1, ddof=1, keepdims=True) + STD_EPS)
    return total.reshape(-1)


# %% [markdown]
# ## RL: sample G reports per study, score, and take MINIBATCHES optimiser steps on them
# Several steps per batch make the later steps off-policy, so the ratio and the clipping of each method matter.

# %%
def rollout_logp(w, p_ids, f_rep, gen, valid, reference=False):
    """(N, T) log-probs of sampled tokens, micro-batched. reference=True: with the RL adapter off (the SFT model)."""
    ctx = w.lm.disable_adapter() if reference else nullcontext()
    out = []
    with ctx:
        for i in range(0, len(gen), MICRO):
            pre = w.prefix(f_rep[i:i + MICRO], p_ids)
            emb = torch.cat([pre, w.lm.get_input_embeddings()(gen[i:i + MICRO])], 1)
            m = torch.cat([torch.ones(pre.shape[:2], dtype=torch.long, device=DEV), valid[i:i + MICRO].long()], 1)
            with amp():
                lg = w.lm(inputs_embeds=emb, attention_mask=m, logits_to_keep=gen.shape[1] + 1).logits
            out.append(-F.cross_entropy(lg[:, :-1].float().transpose(1, 2), gen[i:i + MICRO], reduction="none"))
    return torch.cat(out)


def train_rl(w, tok, p_ids, feats, splits, scorer, log):
    opt, scaler = torch.optim.AdamW(trainable(w), lr=LR_RL), torch.amp.GradScaler("cuda", enabled=CUDA)
    train = splits["train"]
    for step in range(RL_STEPS):
        t0 = time.time()
        studies = random.sample(train, B_STUDIES)
        f = stack(feats, studies)
        gen, valid, texts = generate(w, tok, p_ids, f, sample=True, n=G)
        rep = [s for s in studies for _ in range(G)]
        comps = reward_components(scorer, texts, rep)
        r = torch.tensor(combine_rewards(comps, G, gdpo=ALGO != "scst"), dtype=torch.float32, device=DEV).view(B_STUDIES, G)
        r_greedy = None
        if ALGO == "scst":
            gtexts = generate(w, tok, p_ids, f)[2]
            r_greedy = torch.tensor(combine_rewards(reward_components(scorer, gtexts, studies), 1, gdpo=False),
                                    dtype=torch.float32, device=DEV)
        adv = group_advantages(r, ALGO, r_greedy)
        keep = keep_informative(r) if ALGO == "dapo" else torch.ones(B_STUDIES, dtype=torch.bool, device=DEV)
        rows = keep.repeat_interleave(G).nonzero().flatten()
        rec = {"step": step, "reward": float(r.mean()), "len": float(valid.sum(1).mean()), "kept_groups": int(keep.sum()),
               **{f"r_{k}": float(np.mean(v)) for k, v in comps.items()}}
        if len(rows):
            f_rep = f.repeat_interleave(G, 0)
            gen, valid, f_rep, adv_r = gen[rows], valid[rows], f_rep[rows], adv.reshape(-1)[rows]
            with torch.no_grad():
                old = rollout_logp(w, p_ids, f_rep, gen, valid)
                ref = rollout_logp(w, p_ids, f_rep, gen, valid, reference=True) if ALGOS[ALGO][5] else None
            w.train()
            perm, clipped, total = torch.randperm(len(rows), device=DEV), 0.0, 0.0
            for mb in perm.chunk(MINIBATCHES):
                denom = loss_denominator(ALGO, valid[mb], MAX_NEW)
                for i in range(0, len(mb), MICRO):
                    j = mb[i:i + MICRO]
                    new = rollout_logp(w, p_ids, f_rep[j], gen[j], valid[j])
                    loss = policy_loss(new, old[j], adv_r[j], valid[j], ALGO, denom, None if ref is None else ref[j])
                    scaler.scale(loss).backward()
                    total += loss.item()
                    clip = ALGOS[ALGO][4]
                    if ALGOS[ALGO][3] == "token":
                        ratio = ((new.detach() - old[j]) * valid[j]).exp()
                        clipped += float((((ratio < 1 - clip[0]) | (ratio > 1 + clip[1])).float() * valid[j]).sum())
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            rec.update(loss=total, clip_frac=clipped / float(valid.sum()), entropy_proxy=float(-(old * valid).sum() / valid.sum()))
        rec.update(s=round(time.time() - t0, 1), peak_gb=peak_gb())
        log.append(rec)
        if step % max(RL_STEPS // 20, 1) == 0:
            print(rec, flush=True)


# %% [markdown]
# ## Evaluation: text metrics, clinical metrics, bootstrap intervals, floors, and seeing-vs-wording checks

# %%
def norm_text(t):
    return " ".join(re.sub(r"[^a-z0-9. ]", " ", t.lower()).split())


def nlg_metrics(hyps, refs):
    """pycocoevalcap BLEU-1..4, ROUGE-L, CIDEr (and METEOR when Java works) on lower-cased text; {} if missing."""
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.rouge.rouge import Rouge
    except ImportError:
        return {}
    gts = {i: [norm_text(r) or "empty"] for i, r in enumerate(refs)}
    res = {i: [norm_text(h) or "empty"] for i, h in enumerate(hyps)}
    b = Bleu(4).compute_score(gts, res, verbose=0)[0]
    out = {f"BLEU-{k + 1}": float(b[k]) for k in range(4)}
    out["ROUGE-L"] = float(Rouge().compute_score(gts, res)[0])
    out["CIDEr"] = float(Cider().compute_score(gts, res)[0])
    m = None
    try:
        from pycocoevalcap.meteor.meteor import Meteor
        m = Meteor()
        out["METEOR"] = float(m.compute_score(gts, res)[0])
    except Exception as e:  # METEOR needs Java; record why it is missing
        out["METEOR_error"] = f"{type(e).__name__}: {e}"[:200]
        if m is not None and m.lock.locked():
            m.lock.release()   # pycocoevalcap keeps it after a failure, and Meteor.__del__ then waits forever
    return out


def label_metrics(h, r):
    from sklearn.metrics import f1_score
    return {"CheXbert-F1-micro-14": float(f1_score(r, h, average="micro", zero_division=0)),
            "CheXbert-F1-macro-14": float(f1_score(r, h, average="macro", zero_division=0)),
            "CheXbert-F1-micro-5": float(f1_score(r[:, TOP5], h[:, TOP5], average="micro", zero_division=0)),
            "CheXbert-example-F1": float(example_f1(h, r).mean())}


def evaluate(scorer, hyps, studies, train_reports):
    refs = [s["report"] for s in studies]
    common = Counter(train_reports).most_common(1)[0][0]
    out = {"n": len(hyps), "mean_words": float(np.mean([len(h.split()) for h in hyps])),
           "distinct_reports": len(set(hyps)), "most_common_train_report_rate": float(np.mean([h == common for h in hyps])),
           "copied_train_report_rate": float(np.mean([h in set(train_reports) for h in hyps])),
           "unigram_F1": float(np.mean([unigram_f1(h, r) for h, r in zip(hyps, refs)]))}
    out.update(nlg_metrics(hyps, refs))
    rng, idx = np.random.default_rng(0), np.arange(len(hyps))
    boots = [rng.choice(idx, len(idx)) for _ in range(N_BOOT)]
    ci = lambda fn: [float(np.percentile(v := [fn(b) for b in boots], 2.5)), float(np.percentile(v, 97.5))]  # noqa
    if scorer is not None and scorer.cx is not None:
        h, r = scorer.labels(hyps), np.stack(scorer.ref(studies)[0])
        out.update(label_metrics(h, r))
        out["CI95_CheXbert-F1-micro-14"] = ci(lambda b: label_metrics(h[b], r[b])["CheXbert-F1-micro-14"])
    if scorer is not None and scorer.rg is not None:
        rg = scorer.radgraph(hyps, studies)
        out["RadGraph-F1-partial"], out["CI95_RadGraph-F1-partial"] = float(rg.mean()), ci(lambda b: float(rg[b].mean()))
    if "BLEU-4" in out:
        out["CI95_BLEU-4"] = ci(lambda b: nlg_metrics([hyps[i] for i in b], [refs[i] for i in b])["BLEU-4"])
    return out


def floor_reports(feats, splits):
    """Two floors every table shows: the most common training report, and the training report of the nearest
    neighbour in mean-pooled RAD-DINO feature space (cosine)."""
    train, test = splits["train"], splits["test"]
    common = Counter(s["report"] for s in train).most_common(1)[0][0]
    emb = lambda ss: F.normalize(torch.stack([feats[s["uid"]].float().mean((0, 1)) for s in ss]), dim=-1)  # noqa
    nn_idx = (emb(test) @ emb(train).T).argmax(1).tolist()
    return {"most_common": [common] * len(test), "nearest_neighbour": [train[i]["report"] for i in nn_idx]}


@torch.no_grad()
def seeing_checks(w, tok, p_ids, feats, studies, scorer, hyps):
    """RQ3. visual_benefit: NLL of the true report with another study's image minus with its own (higher = the
    model uses the image). label_flip_rate: share of studies whose generated CheXbert labels change when the image
    is swapped. blank: distinct outputs from all-zero features."""
    f_true = torch.stack([feats[s["uid"]] for s in studies]).float()       # CPU; batches move to the device
    f_swap = f_true.roll(1, 0)
    refs = [s["report"] for s in studies]
    nll = lambda f: torch.cat([report_nll(w, tok, p_ids, f[i:i + EVAL_BATCH].to(DEV), refs[i:i + EVAL_BATCH], True)  # noqa
                               for i in range(0, len(refs), EVAL_BATCH)])
    out = {"visual_benefit_nll": float((nll(f_swap) - nll(f_true)).mean())}
    swapped = [t for i in range(0, len(refs), EVAL_BATCH)
               for t in generate(w, tok, p_ids, f_swap[i:i + EVAL_BATCH].to(DEV))[2]]
    if scorer is not None and scorer.cx is not None:
        out["label_flip_rate"] = float((scorer.labels(swapped) != scorer.labels(hyps)).any(1).mean())
    out["text_change_rate_swapped"] = float(np.mean([a != b for a, b in zip(swapped, hyps)]))
    blank = generate(w, tok, p_ids, torch.zeros_like(f_true[:EVAL_BATCH]).to(DEV))[2]
    out["blank_distinct"] = len(set(blank))
    return out


# %% [markdown]
# ## Run

# %%
def main():
    t_start = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        splits = load_iu(find_iu_xray(), SPLIT_FILE)
    except FileNotFoundError:
        if not SMOKE:
            raise
        splits = synthetic_splits()
    feats = get_features(splits)
    clinical = (set(REWARD.split("+")) | (set() if SMOKE else {"chexbert", "radgraph"})) & {"chexbert", "radgraph"}
    scorer = Scorer(clinical) if clinical else None
    train_reports, short = [s["report"] for s in splits["train"]], DECODER.split("/")[-1]
    res = {"stage": STAGE, "decoder": DECODER, "algo": ALGO, "reward": REWARD, "seed": SEED, "device": DEV,
           "gpu": torch.cuda.get_device_name(0) if CUDA else None,
           "config": {k: globals()[k] for k in ("POOL", "LORA_R", "LR_SFT", "BATCH_SFT", "LR_RL", "B_STUDIES", "G",
                                                "MINIBATCHES", "RL_STEPS", "MAX_NEW")}}
    log = []
    if STAGE == "sft":
        res["floors"] = {k: evaluate(scorer, v, splits["test"], train_reports)
                         for k, v in floor_reports(feats, splits).items()}
        w, tok, p_ids = build_writer()
        res["best_val_nll"] = train_sft(w, tok, p_ids, feats, splits, log)
        name = f"sft_{short}"
    else:
        sft = find_output(f"sft_{short}/proj.pt")
        if sft is None:
            raise FileNotFoundError(f"sft_{short}/proj.pt not found: run STAGE=sft first (on Kaggle attach its output)")
        w, tok, p_ids = build_writer(sft.parent)
        train_rl(w, tok, p_ids, feats, splits, scorer, log)
        name = f"rl_{short}_{ALGO}_{REWARD.replace('+', '-')}_s{SEED}"
    res["log"] = log
    res["params_m"] = {"total": round(sum(p.numel() for p in w.parameters()) / 1e6, 1),
                       "trainable": round(sum(p.numel() for p in trainable(w)) / 1e6, 2)}
    save_writer(w, OUT_DIR / name)
    hyps = write_reports(w, tok, p_ids, feats, splits["test"])
    res["test"] = evaluate(scorer, hyps, splits["test"], train_reports)
    res["seeing"] = seeing_checks(w, tok, p_ids, feats, splits["test"], scorer, hyps)
    res["samples"] = [{"uid": s["uid"], "ref": s["report"], "hyp": h} for s, h in zip(splits["test"][:20], hyps[:20])]
    res["minutes"], res["peak_gb"] = round((time.time() - t_start) / 60, 1), peak_gb()
    (OUT_DIR / f"results_{name}.json").write_text(json.dumps(res, indent=1, default=str))
    (OUT_DIR / f"hyps_{name}.json").write_text(json.dumps(hyps))
    print(json.dumps({k: res[k] for k in ("test", "seeing", "minutes", "params_m")}, indent=1, default=str))


if __name__ == "__main__":
    main()
