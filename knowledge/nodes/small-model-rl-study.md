# The small-model RL study (current paper, chosen 2026-12-08)

**Where it is.** Design: `research/smallrl/DESIGN.md`. Spike spec and code: `research/smallrl/tasks/m0-spike.md`, `research/smallrl/m0_spike.py`. Status and next steps: `PROGRESS.md`.

**Why this thesis (user's choice on 2026-12-08, from three offered).**
- Kaggle-only compute rules out MIMIC ([[compute-and-data-rules]]), and the decision-aware thesis lacked labels on IU-Xray ([[decision-aware-thesis]]).
- Evidence that small + RL competes: CXRMate-RRG24 (0.2B, SCST + RadGraph reward) scores 0.887 on ReXrank, ahead of MAIRA-2 7B (0.694) and MedGemma (0.744). Source: `research/research_notes/RL report generation 2026 methods/K-landmark-small-models.md`; the leaderboard itself was not re-checked.
- The open question: no one has compared the post-2024 RL family (GRPO, Dr. GRPO, DAPO, GSPO, RLOO) at under 1B parameters with controls for "seeing vs wording" (2611.29783, 2609.31450).

**Facts checked on 2026-12-08 that the design rests on.**
- RAD-DINO at its default 518 px gives a 37×37 patch grid. Measured in the local M0 smoke run. A 12×12 pool is 0.21 MB per image in fp16; the full grid is 2.0 MB.
- MPS cannot run `adaptive_avg_pool2d` from 37 to 12 (non-divisible sizes), so pool on CPU or CUDA.
- **Pinned transformers 4.57.6** (with peft 0.18.1 and huggingface_hub<1.0), because the scorers need 4.x (below). 4.57.6 accepts `dtype=`, the name 5.x uses instead of `torch_dtype`. `generate(inputs_embeds=..., num_return_sequences=G)` works with a peft model and returns only the new tokens, grouped per prompt (outputs i·G … i·G+G−1 belong to prompt i). Checked in the local smoke run with transformers 5.27.0 and peft 0.22.0.
- Use `logits_to_keep=T+1` for RL log-probs. Full logits for 128 sequences × ~410 positions × the 151k Qwen vocabulary would be about 16 GB in fp16.
- Peft keeps adapter weights in fp32 on an fp16 base, so `GradScaler` works. The spike asserts this.
- **R2Gen IU-Xray split:** the file is `research/smallrl/data/iu_r2gen_split.json`, taken from a Hugging Face copy (source URL and sha256 inside). It has 2,069 / 296 / 590 studies, and every one is present in Kaggle's raddar CSV. R2Gen's report text equals the **findings** section exactly, for all 2,955 studies.
- **Scorer packages (source read, not run):**
  - f1chexbert 0.0.2's "rrg" mode counts uncertain as positive, labels one report per BERT call, and `forward` returns (5-class accuracy, per-example accuracy, 14-class report dict, 5-class report dict).
  - radgraph 0.1.18 defaults to `batch_size=1`; its `F1RadGraph.forward(refs, hyps)` takes refs first; it also offers `modern-radgraph-xl`.
  - Neither package caps the transformers version.

**Learned from runs on 2026-12-08/09.**
- **METEOR versions differ by about 2×.** NLTK-style exact-match METEOR (α 0.9, β 3, γ 0.5) gave 0.391 where official METEOR 1.5 (pycocoevalcap) gave 0.195 for the same IU-Xray reports. RL-ACRGNet's reported 0.384 matches the NLTK-style one ([REPRODUCED](../../papers/3-rl-acrgnet/REPRODUCED.md)). Report only the official METEOR and say so.
- **SmolLM2-360M with fp16 weights on a T4 produced NaN/inf sampling probabilities** right after a short LoRA SFT (Kaggle M0 v1). The CUDA device-side assert then broke every later part of the same process. So each (decoder, precision) now runs in its own subprocess, and spike v2 compares fp16 weights with fp32 weights + fp16 autocast.
- **Kaggle: push with `--accelerator NvidiaTeslaT4`.** Without it, runs sat QUEUED for 2+ hours (P100 is retired). `kaggle quota` shows the weekly hours.

**fp16 on the T4 (2026-12-09).**
- M0 spike v2 (T4): SmolLM2-360M hit inf at layer 30 on the first SFT step, with fp16 weights and with fp32 weights + autocast. Qwen3 ran out of memory, but only in the spike's own loss, which made full-vocabulary logits for 452 positions; `smallrl.py` uses `logits_to_keep`.
- `research/smallrl/fp16_probe.py` on the Mac:
  - In fp32, no sublayer exceeds fp16's 65,504. Peaks: SmolLM2-360M about 20,000 (residual stream, layers 13–18); Qwen3-0.6B-Base 6,400 with a text prompt and 489 after the visual prefix.
  - True fp16 on Apple's GPU stays finite for text, visual prefix, 40 trailing end-of-text tokens, and padded batches.
  - So the T4 inf is specific to CUDA. The suspect (unconfirmed) is cuBLAS adding partial sums in fp16, which `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction` allows by default.
- The test: kaggle.com/code/sumitjha57/smallrl-probe-t4 runs 3 decoders × {fp16, fp16 without that reduction, fp32w without it, fp32}, then 1 SFT epoch and 2 DAPO steps each.

**Scorers and tools (checked 2026-12-09).**
- f1chexbert 0.0.2 (last release 2023-07) and radgraph 0.1.18 (2025-06) call `encode_plus`, which transformers 5 removed.
- f1chexbert also downloads with `force_filename`, which huggingface_hub dropped, so it can't find `chexbert.pth`. `Scorer` links the file into f1chexbert's cache folder.
- Checked on the Mac CPU with sentences whose findings are known:
  - CheXbert labels are right, and an uncertain "concerning for pneumonia" counts as positive.
  - Example F1 is 1 for a paraphrase with the same findings and 0 for a report with the wrong findings.
  - RadGraph partial F1 is 0.545 for that paraphrase and 1 for an exact copy.
- pycocoevalcap METEOR needs Java (this Mac has none). When it fails, `Meteor` keeps its lock and `__del__` waits forever: a run hung at evaluation. Both scripts now release the lock.
- RAD-DINO has no fast image processor in 4.57.6 (`use_fast=True` gives the same `BitImageProcessor`). Decoding and resizing take about 40 ms per image on the Mac, and the T4 job managed 3.3 images/s on one thread. `encode_studies` now uses all CPUs.

**Unverified (to settle with the T4 probe).**
- T4 speed and memory for SmolLM2-360M, Qwen3-0.6B and Qwen3-1.7B, and the speed of both scorers on a T4. One DAPO step with the real scorers took 704 s on the Mac CPU (SmolLM-135M), which is no guide to the T4.
- Whether RAD-DINO's pretraining images exclude IU-Xray.
