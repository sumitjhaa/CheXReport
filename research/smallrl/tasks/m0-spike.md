# Task: M0 feasibility spike for the small-model RL study (one file: `research/smallrl/m0_spike.py`)

## Goal
Measure, on one Kaggle T4 (16 GB, fp16 only, no bf16), whether a small vision-language report writer can be trained
with SFT and group-relative RL. The script measures; it does not train a real model. Every part is independent: a part
that fails records its error text in the results and the script continues. At the end it writes `results.json` to
`OUT_DIR` and prints it.

## Environment
- Python 3.12+, torch, transformers 5.x (**the dtype argument is `dtype=`, not `torch_dtype=`**), peft 0.22.
- `OUT_DIR` = env `OUT_DIR`, else `/kaggle/working` if it exists, else `./m0_out`.
- `SMOKE=1` env: CPU or MPS, 8 studies, tiny limits (see below), so the whole script runs locally in under 5 minutes.
- Device: `cuda` if available, else `mps` if available, else `cpu`. Use fp16 autocast only on cuda; fp32 elsewhere.

## Data (copy this loader logic; it already works on Kaggle)
```python
def find_iu_xray() -> Path:
    roots = [Path(os.environ["IU_XRAY_DIR"])] if os.environ.get("IU_XRAY_DIR") else [Path("/kaggle/input"), Path.cwd()]
    for root in roots:
        hits = sorted(root.glob("**/indiana_reports.csv")) if root.exists() else []
        if hits:
            return hits[0].parent
    raise FileNotFoundError("IU-Xray not found")
```
Load `indiana_reports.csv` (columns uid, findings, impression) and `indiana_projections.csv` (uid, filename,
projection in {Frontal, Lateral}); images are `**/*.png` under the root, matched by file name. Report text = findings
+ " " + impression (skip NaN), stripped; skip studies with no text or no frontal image. Each study keeps
`images = [frontal, lateral or frontal]`. In SMOKE mode, if IU-Xray is not found, make 8 synthetic studies with random
grey 518x518 PIL images and two alternating short reports.

## Parts (each wrapped in try/except that stores `{"error": repr(e)}` under its key, plus timing)
1. **encoder**: `microsoft/rad-dino` via `AutoModel.from_pretrained(..., dtype=torch.float16 on cuda else float32)`
   and `AutoImageProcessor.from_pretrained("microsoft/rad-dino")`. Encode N_IMG images (cuda 256, SMOKE 8) in batches
   of 32 under `torch.no_grad()`. Patch tokens = `last_hidden_state[:, 1:]`; grid g = int(sqrt(tokens)); assert g*g
   equals the count. Pool with `F.adaptive_avg_pool2d` to POOL x POOL (POOL = 12) -> (B, 144, 768). Record: images/s,
   grid g, peak memory (cuda only, `torch.cuda.max_memory_allocated`), whether all features are finite, feature
   abs-max. Keep the pooled features of the first N_STUDY studies (cuda 64, SMOKE 4), frontal and lateral, for the next
   parts: tensor (S, 2, 144, 768), cast to float32 on CPU.
2. **decoder_sft[name]** for each name in DECODERS (cuda: `HuggingFaceTB/SmolLM2-360M`, `Qwen/Qwen3-0.6B-Base`,
   `Qwen/Qwen3-1.7B-Base`; SMOKE: `HuggingFaceTB/SmolLM-135M` only):
   - Load `AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16 if cuda else torch.float32)` and its tokenizer;
     if `pad_token` is None set it to `eos_token`.
   - Wrap with peft `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")`
     via `get_peft_model`. Adapter weights must be float32 (peft does this by default for fp16 bases; assert it).
   - Projector: `nn.Sequential(nn.Linear(768, d), nn.GELU(), nn.Linear(d, d))` in float32, d = model hidden size, plus a
     learned view embedding `nn.Embedding(2, d)` added to frontal (0) and lateral (1) tokens -> 288 visual tokens.
   - Text prompt after the visual tokens: `"Findings and impression:"`; target = report + eos_token; max 160 tokens.
   - inputs_embeds = cat([visual (B, 288, d), embed(prompt ids), embed(target ids)]); labels = -100 on visual and prompt
     positions and on padding. Call `model(inputs_embeds=..., attention_mask=..., labels=...)`.
   - Train STEPS_SFT steps (cuda 30, SMOKE 3), batch 8, AdamW lr 2e-4 over LoRA + projector params; on cuda use
     `torch.autocast("cuda", dtype=torch.float16)` and `torch.amp.GradScaler("cuda")`.
   - Record: s/step (median, excluding step 1), peak memory, first and last loss, whether every loss was finite, number
     of trainable parameters, total parameters.
3. **decoder_rl[name]** (same model object, right after its SFT part):
   - Generation: take B_PROMPT studies (cuda 16, SMOKE 2), group size G (cuda 8, SMOKE 2). Build inputs_embeds
     [visual, prompt] (all prompts have equal length, so no padding), then
     `model.generate(inputs_embeds=..., attention_mask=..., do_sample=True, temperature=1.0, top_p=1.0,
     max_new_tokens=MAX_NEW (cuda 120, SMOKE 16), num_return_sequences=G, pad_token_id=..., eos_token_id=...)`
     under autocast on cuda. The returned ids are the new tokens only. Record tokens/s (count non-pad generated tokens),
     peak memory, and 2 decoded samples.
   - Reward: a stand-in `r = unigram F1(generated text, reference)` (lower-cased words), shape (B_PROMPT*G,).
   - One GRPO step: advantages A = (r - group mean) / (group std + 1e-4); current log-probs of the generated tokens by
     teacher forcing on [visual, prompt, generated]; old log-probs = the same computed under `torch.no_grad()`;
     ratio = exp(new - old); loss = -mean over valid tokens of min(ratio*A, clip(ratio, 0.8, 1.28)*A). Backward with
     the scaler, step. Record: s for the step, peak memory, loss finite, and max |new - old| log-prob difference on the
     first step (should be ~0; this measures fp16 train/inference mismatch).
   - Free the model (`del`, `gc.collect()`, `torch.cuda.empty_cache()`) before the next decoder; reset peak memory stats.
4. **rewards**: time the clinical scorers on R_N report pairs (cuda 256, SMOKE 8; reuse references as hypotheses with
   their order shuffled). Each scorer in its own try/except:
   - `f1chexbert`: `from f1chexbert import F1CheXbert`; `F1CheXbert(device=...)`; call it as
     `scorer(hyps=hyps, refs=refs)` and record the type and length of what it returns (do not assume its structure).
   - `radgraph`: `from radgraph import F1RadGraph`; `F1RadGraph(reward_level="partial", model_type="radgraph-xl")`;
     call `scorer(hyps=hyps, refs=refs)`; record the type and length of what it returns.
   - Record seconds per 100 pairs for each.
   Before part 4, on cuda only, run `pip install -q f1chexbert radgraph` with `subprocess.run([sys.executable, "-m",
   "pip", ...], check=False)` and record its return code. Skip part 4 in SMOKE mode (record "skipped").
5. **env**: torch / transformers / peft versions, GPU name and count, total runtime.

## Constraints
- One file, top-level code guarded by `if __name__ == "__main__":` calling `main()`. Functions small and named after the
  part. No other new files. No network calls beyond `from_pretrained` downloads and the one pip install.
- Never crash on a failed part; never silently skip one (record why).
- Print one line per part as it finishes: part name, seconds, ok/error.

## Acceptance
- `SMOKE=1 python -I research/smallrl/m0_spike.py` finishes locally, `results.json` has keys encoder,
  decoder_sft, decoder_rl, rewards, env; decoder parts show finite losses for SmolLM-135M.
- On Kaggle the same file runs unchanged with the IU-Xray dataset attached, GPU on, internet on.
