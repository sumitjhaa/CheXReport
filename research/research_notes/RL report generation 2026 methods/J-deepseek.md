# J: DeepSeek 2025–2026 methods and what transfers to CoRe-RGNet

Scope: papers and technical reports written by DeepSeek, January 2025 to 8 December 2026. Each method is judged for a ≤4B report writer trained with LoRA and GRPO-family RL on one 16–24 GB GPU. Round-1 items are cited by ID (C1–C9, D6) and not logged again.

**How I searched (2026-12-08):**
- The 50 newest models in the [deepseek-ai HF org](https://huggingface.co/deepseek-ai) (HF API, back to Dec 2024).
- The 30 newest repos in the [deepseek-ai GitHub org](https://github.com/deepseek-ai) (REST API, back to Feb 2025).
- arXiv API queries: author "DeepSeek-AI", "DeepSeek" in the title for Jul–Dec 2026, and a title search for DSec.
- Two web searches for Oct–Nov 2026 releases. They found nothing new.
- Every kept paper's full text was read from its arXiv HTML page. Numbers below were copied from the section or table named.

---

### J1 Self-verification: DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning
- **Ref:** Shao et al., technical report (arXiv), 2025 · [arXiv:2511.22570](https://arxiv.org/abs/2511.22570) · [code + weights, Apache-2.0](https://github.com/deepseek-ai/DeepSeek-Math-V2) ([HF](https://huggingface.co/deepseek-ai/DeepSeek-Math-V2)). I did not open the repo, so I can't say whether it includes training code.
- **Verified:** arXiv API metadata (v1 27 Nov 2025) and arXiv HTML full text (§2.1–2.3, §3.1, §3.3) read 2026-12-08. Licence taken from the HF tags and the GitHub API the same day.
- **What it does:** A verifier is trained with GRPO to list the issues in a proof and then score it 1, 0.5 or 0 against rubrics, matching expert scores (§2.1.1). A verifier can earn full reward with the right score while inventing issues. So a second model, a meta-verifier (also RL-trained), checks that each named issue exists and justifies the score, and its feedback goes into the verifier's reward (§2.1.2). The generator uses the verifier as its reward model and must add a self-analysis of its own proof. Its reward weights the proof score at α = 0.76 and a self-assessment term R_Z = R_score(s′,s)·R_meta(Z) at β = 0.24, plus a format reward, so "faithful acknowledgment of errors is rewarded over false claims of correctness" (§2.2.2). Verifier and generator are trained in alternating rounds, and extra verification compute labels new hard proofs for the next verifier (abstract, §3.1).
- **Key numbers:** verifier analyses on the validation split → meta-verifier quality score = 0.85 → 0.96, with unchanged score accuracy (§2.1.2) · Putnam 2024 → 118/120 (abstract) · IMO 2025 → P1–P5 solved, 83.3% of points; CMO 2024 → 73.8% (§3.3.3, high-compute search table).
- **Size / cost:** built on DeepSeek-V3.2-Exp-Base (§1). ≈685B weights (HF safetensors count). Training compute is not given in the sections I read. The verifier's cold-start problem set has 17,503 AoPS proof problems (§2.1.1).
- **Use in our paper:** This becomes a second reward next to RadGraph F1.
  - A small verifier (a second LoRA on the 4B, or the 0.8B) labels each stated finding as supported, unsupported or missing.
  - It is trained with GRPO against finding labels taken from the reference report.
  - A rule-based meta-check (does each flagged finding really disagree with the labels?) replaces the meta-verifier.
  - The writer also outputs a short self-check of uncertain findings, rewarded R_score-style. That self-check gives the conformal module a score for each finding.
  - The verifier term is normalised separately under GDPO (C4).
- **Caveats:** Their models are 685B and trained on expert-labelled proofs. Ours would be ≤4B and trained on automatic labels, so the verifier is weaker and easier to game (see J3, R1 Suppl. B.5). In the sections I read, no ablation isolates the meta-verifier's effect on the generator.

### J2 GRPO stabilisers: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models
- **Ref:** DeepSeek-AI, technical report (arXiv), 2025 · [arXiv:2512.02556](https://arxiv.org/abs/2512.02556) · [weights, MIT](https://huggingface.co/deepseek-ai/DeepSeek-V3.2); [inference code, MIT](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp); no RL training code found.
- **Verified:** arXiv API (v1 2 Dec 2025) and HTML full text (§1; §3 Specialist Distillation, Mixed RL Training, §3.1 Scaling GRPO) read 2026-12-08. **This confirms C9's "Keep Routing" item from the primary source (§3.1).**
- **What it does:** It adds four fixes to GRPO:
  1. **Unbiased KL:** the K3 estimator is multiplied by the ratio π_θ/π_old (Eq. 7), because plain K3 gives unbounded weights when π_θ ≪ π_ref. The paper also notes that for maths "a relatively weak KL penalty or even omitting it entirely can yield improved performance".
  2. **Off-policy sequence masking:** a sequence is masked out when its advantage is negative and its mean log(π_old/π_θ) exceeds a threshold δ (Eq. 8). This copes with reusing rollouts across mini-batches and with mismatch between the inference and training frameworks.
  3. **Keep Routing:** the MoE expert routes chosen by the inference engine are replayed in training. The paper calls this "crucial for RL training stability of MoE models"; it has been used since DeepSeek-V3-0324.
  4. **Keep Sampling Mask:** the top-p/top-k truncation mask from sampling is applied to π_θ, so both policies share one action space. With top-p this "effectively preserves language consistency".

  Rewards: reasoning and agent tasks use a rule-based outcome reward, a length penalty and a language-consistency reward. General tasks use "a generative reward model where each prompt has its own rubrics" (§3).
- **Key numbers:** post-training budget → >10% of the pre-training cost (§1) · agentic task synthesis → >1,800 environments, 85,000 prompts (§1) · §3.1 gives no ablation numbers for the four fixes.
- **Size / cost:** ≈685B weights (HF safetensors count). The model cannot be reproduced on our hardware; only the recipe transfers.
- **Use in our paper:** Build three fixes into the DAPO / Dr. GRPO loss (C2, C3) from the start:
  - Keep Sampling Mask whenever rollouts use top-p or top-k.
  - Off-policy sequence masking if rollouts come from vLLM or are reused across mini-batches.
  - The unbiased KL form, but only if a KL term is kept.

  Keep Routing matters only for the MoE ablations (MoE-LoRA router, MoE escalation model, D6): log the router choices during rollout and force them in the update.
- **Caveats:** The evidence is descriptive and comes from a 685B MoE at very long lengths. On a dense 4B with one on-policy update per batch, the masking and Keep Routing may have no effect. I did not check whether TRL, verl or vLLM can return sampling masks and routing indices.

### J3 R1 reward design and distillation: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning
- **Ref:** DeepSeek-AI, Nature 645, 633–638, 2025 (journal reference as listed on arXiv; arXiv v2 of 4 Jan 2026 carries the Nature text and its supplement) · [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) · [weights, MIT](https://huggingface.co/deepseek-ai/DeepSeek-R1), including distilled 1.5B–70B models; no RL training code found.
- **Verified:** arXiv API (journal_ref "Nature volume 645, pages 633-638 (2025)") and v2 HTML full text (§2.1–2.2, §3.1–3.2, Suppl. B.4–B.6, Table 7) read 2026-12-08. I did not open the Nature page or the DOI.
- **What it does:** R1-Zero is trained with GRPO (C1) using only rule-based accuracy and format rewards, with no SFT first (§2.2). R1 adds SFT stages and two RL stages; the second adds model-based helpful and safety rewards (§3). A language-consistency reward counters language mixing (Suppl. B.6). The Nature/v2 version adds hyper-parameters, costs, a reward-hacking case and the language-consistency ablation, and keeps the comparison of distillation with RL.
- **Key numbers:**
  - R1-Zero settings: LR = 3e-6, KL coefficient = 0.001, 16 samples per question, maximum length 32,768 → 65,536 after step 8.2k (§2.1).
  - First RL stage of R1: GRPO clip ratio ε = 10, 32 questions per step (§3.2.1).
  - Cost: 101K (R1-Zero) + 5K (SFT data) + 41K (R1) = 147K H800 GPU-hours; R1-Zero alone = $202K at $2 per GPU-hour (Suppl. Table 7).
  - Reward hacking: with the helpful reward model, reward rises while the CodeForces score falls (Suppl. B.5, Fig. 6).
  - Language-consistency reward: consistency holds, maths is flat, coding drops slightly (Suppl. B.6, on R1-Distill-Qwen-7B).
  - Distillation vs RL: the R1-distilled 32B "performs significantly better than Qwen2.5-32B-Zero across all benchmarks" (Suppl.).
- **Size / cost:** ≈684B weights (HF count). Trained on 64×8 H800 GPUs: R1-Zero about 198 h, R1 about 80 h (Suppl. B.4.4).
- **Use in our paper:** Three design rules follow:
  1. Keep the main reward rule- or label-based. Whenever a learned judge enters the reward (J1, J4, J5), track an independent metric to catch hacking (B.5).
  2. Expect any style or format term, like the language-consistency reward, to cost a little accuracy (B.6).
  3. "Distilling more powerful models into smaller ones yields excellent results, whereas smaller models relying on the large-scale RL ... may not even achieve the performance of distillation." So distil from a teacher before RL for the 4B, and distil rather than RL-train the 0.8B normal-study writer (see also C7).
- **Caveats:** All the evidence is maths and code at the ~670B scale. ε = 10 and 64k lengths are not settings to copy for short LoRA-trained reports. English-only reports may not need a language-consistency reward.

### J4 On-policy distillation and the actor as judge: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence
- **Ref:** DeepSeek-AI, technical report (arXiv), 2026 · [arXiv:2606.19348](https://arxiv.org/abs/2606.19348) · weights [V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) and [V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), MIT; [TileKernels, MIT](https://github.com/deepseek-ai/TileKernels); no training code found.
- **Verified:** arXiv API and HTML full text (abstract; §4 training-instability fixes; §5.1.1–5.1.2) read 2026-12-08. **The report's date is unclear:**
  - The arXiv API gives v1 as 2026-04-26, but the ID prefix 2606 means June.
  - A web-search snippet of the HF Papers page says 19 Jun 2026.
  - The weights went up on HF on 2026-04-22.
- **What it does:** The architecture mixes Compressed Sparse Attention with Heavily Compressed Attention, uses mHC residuals and the Muon optimiser, and supports a 1M-token context (abstract). In post-training:
  - **Specialists:** each domain specialist gets SFT, then GRPO "closely aligned" with earlier hyper-parameters, with a different length penalty for each reasoning-effort mode (§5.1.1).
  - **Rubric judge:** for hard-to-verify tasks they "dispense with ... scalar-based reward models". A generative reward model (GRM) scores rubric-guided RL data, and "the actor network natively functions as the GRM", so judging and generating are trained together (§5.1.1).
  - **Merge:** multi-teacher on-policy distillation (OPD) merges the specialists. It minimises L_OPD = Σ_i w_i·KL(π_θ ‖ π_E_i), a reverse KL on trajectories sampled from the student (§5.1.2, Eq. 29).
- **Key numbers:** V4-Pro → 1.6T total / 49B active; V4-Flash → 284B / 13B; pre-training → >32T tokens; at 1M context, V4-Pro needs 27% of the single-token FLOPs and 10% of the KV cache of V3.2 (abstract). I captured no ablation numbers for OPD or the GRM.
- **Size / cost:** as above; cannot be reproduced on our hardware.
- **Use in our paper:**
  - **0.8B writer:** OPD is the cheapest way to build the 0.8B normal-study writer. Sample reports from the 0.8B and minimise reverse KL to the RL-trained 4B, token by token (both are Qwen3.5; check that the vocabularies match).
  - **Merging:** OPD can also merge LoRA specialists that were RL-trained separately.
  - **Verifier:** the actor-as-GRM idea lets the J1 verifier be the writer itself (a judge prompt plus its own LoRA), which saves memory.
  - **Does not transfer:** Anticipatory Routing (routes computed with older weights θ_{t−Δt}, §4) is a pre-training fix.
- **Caveats:** OPD is close to an SFT/distillation objective, which other researchers cover; it is listed here only as DeepSeek's merge step. A model that judges its own output can collude with itself, so keep a frozen judge or a rule-based metric for monitoring.

### J5 Generative reward model: Inference-Time Scaling for Generalist Reward Modeling (DeepSeek-GRM / SPCT)
- **Ref:** Liu et al., preprint ("under review", arXiv comment), 2025 · [arXiv:2504.02495](https://arxiv.org/abs/2504.02495) (v3, 25 Sep 2025) · the arXiv comment links weights in an [HF collection](https://huggingface.co/collections/BBQGOD/deepseek-grm-68b4681169dbb97fd30614b5) and on ModelScope (not opened; licence unknown); no deepseek-ai repo.
- **Verified:** arXiv API (including the comment) and HTML full text (abstract, §1, Tables 1–2) read 2026-12-08.
- **What it does:** A pointwise generative reward model that writes principles suited to the query, then critiques the responses and outputs scores, so it can rate one or many responses (abstract, Table 1). Self-Principled Critique Tuning (SPCT) trains these behaviours with a fine-tuning stage (the "-RFT" model in Table 2) followed by online RL (abstract). At inference it samples k times and votes; with a meta RM, the k_meta = k/2 samples the meta RM rates best are kept before voting (Table 2 caption).
- **Key numbers:** RM benchmarks, Overall = mean of Reward Bench, PPE-Preference, PPE-Correctness and RMB (Table 2):
  - DeepSeek-GRM-27B → 69.9
  - + Voting@32 → 71.0
  - + MetaRM-guided Voting@32 → 72.8 (Reward Bench 86.0 → 90.4)
  - Same-size DeepSeek-PairRM-27B baseline → 69.0
- **Size / cost:** 27B, post-trained from Gemma-2-27B (§1). Training compute is not given in the sections I read.
- **Use in our paper:** Use it as a template, not a component. A ≤4B judge trained SPCT-style, with fixed radiology principles instead of self-written ones (laterality, severity, comparison with priors, no unsupported findings), could score what RadGraph F1 misses. Use k = 1 inside RL and save voting for evaluation. The 27B model does not fit next to the policy on 16–24 GB.
- **Caveats:** Without voting, the gain over a same-size pairwise RM is small (69.9 vs 69.0), and voting multiplies judge cost by k. I took the column order from the paper's list of benchmarks; it is consistent with Overall being their mean.

### J6 Visual-token compression: DeepSeek-OCR: Contexts Optical Compression
- **Ref:** Wei et al., technical report (arXiv), 2025 · [arXiv:2510.18234](https://arxiv.org/abs/2510.18234) · [code + weights, MIT](https://github.com/deepseek-ai/DeepSeek-OCR) ([HF](https://huggingface.co/deepseek-ai/DeepSeek-OCR)).
- **Verified:** arXiv API and HTML full text (abstract, DeepEncoder section, OmniDocBench table) read 2026-12-08.
- **What it does:** It measures how many text tokens can be decoded from a given number of vision tokens. The encoder, DeepEncoder (≈380M), chains SAM-base (80M, window attention) → a 16× convolutional compressor → CLIP-large (300M, global attention), so a high-resolution page yields few tokens. The decoder is DeepSeek3B-MoE-A570M. Modes go as low as 64 (Tiny) and 100 (Small) tokens per page (OmniDocBench table).
- **Key numbers:**
  - Text-to-vision compression <10× → OCR precision = 97%; 20× → about 60% (abstract).
  - OmniDocBench: with 100 tokens it beats GOT-OCR2.0 (256 tokens/page); with <800 tokens it beats MinerU2.0 (6,000+ tokens/page) (abstract).
  - Throughput: 200k+ pages per day on one A100-40G (abstract).
- **Size / cost:** ≈3.34B weights (HF), 570M active in the decoder. Inference fits on 16 GB (about 7 GB in bf16, my estimate).
- **Use in our paper:** This transfers in part:
  - A learnable conv compressor, or J7's pixel-unshuffle, between the frozen RAD-DINO encoder and the writer cuts visual tokens per image. That shortens rollouts and frees context for prior studies.
  - The 97% / 60% curve suggests staying at ≤10× and testing token count against RadGraph F1 and per-finding recall.
  - Rendering text as images (the paper's long-context "optical compression") does not transfer, because prior reports are short text.
- **Caveats:** Reading printed text is not the same as spotting subtle findings; small nodules, lines and tubes may be lost under heavy compression. With RAD-DINO frozen, only the compressor and projector train, so the SFT stage has to be rerun.

### J7 Async-RL fixes and pixel-unshuffle: DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression
- **Ref:** DeepSeek-AI, technical report (arXiv), 2026 · [arXiv:2609.19969](https://arxiv.org/abs/2609.19969) · [weights + report PDF, MIT](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash); no training code found.
- **Verified:** arXiv API (v1 17 Sep 2026) and HTML full text (abstract, §2.1.1, §2.4.2, §5.2.2) read 2026-12-08.
- **What it does:** A multimodal MoE with a 552B backbone. A Causal Encoder-Decoder design activates 16B parameters per token in decoding and 8B in prefill. Cross-layer KV reuse (CSA2) and an FP4 KV cache shrink the cache (abstract). Images pass through DeepSeek-ViT (2D-RoPE), then a 3×3 pixel-unshuffle that folds each 3×3 neighbourhood into channels, then an MLP projector (§2.1.1). Asynchronous RL showed two problems (§5.2.2):
  - **Length bias:** short rollouts finish first and dominate early batches. Fix: limit concurrency per dataset and discard short samples that return early.
  - **Stale tokens:** fix by bounding the off-policy ratio and masking the loss of tokens that are too stale.

  The model also includes Engram (196B parameters in two modules), single-pass mHC and DSpark (§2.4).
- **Key numbers:** global KV cache → 890 bytes/token, about 1/4 of V4-Flash · persistent KV cache → about 1/8 of V4-Flash · pre-training → 45T multimodal tokens (abstract).
- **Size / cost:** 552B backbone, 16B / 8B active (abstract). The HF count is ≈763B weights; the report I read does not break this down.
- **Use in our paper:**
  - A 3×3 pixel-unshuffle cuts RAD-DINO tokens 9× (3×3, my arithmetic). It adds no parameters beyond the projector we already have and is simpler than J6's compressor, so try it first.
  - The length-bias finding matters only if rollouts run asynchronously. Our short "normal" reports would finish first and crowd early batches and the length guard, so keep rollouts synchronous or drop early short returns.
- **Caveats:** These are descriptions of infrastructure; I captured no ablations. A 9× token cut on chest X-rays is untested.

---

## Method table

| Method (entry) | What transfers to CoRe-RGNet | Effort to implement | Fits 16–24 GB? |
|---|---|---|---|
| Verifier + meta-check + self-verification reward (J1) | Per-finding verifier reward; self-check score for the conformal module | Medium–high (train the verifier LoRA, wire up the reward) | Yes, if the verifier is a LoRA on the 4B or the 0.8B |
| Keep Sampling Mask (J2) | Same top-p/top-k action space in rollout and update | Low, if the sampler can return its mask (not checked) | Yes |
| Off-policy sequence masking (J2) | Drop stale negative sequences when rollouts are reused or come from vLLM | Low | Yes |
| Unbiased KL estimate (J2) | Correct KL term, if a KL term is kept | Low (one line) | Yes |
| Keep Routing (J2) | MoE-LoRA / MoE escalation ablations only | Medium (rollout engine must return routes) | Yes for a small MoE; n/a for dense |
| Rubric generative reward (J2, J4) | Rubric judge per study for hard-to-verify qualities | Medium | Only with a ≤4B judge |
| Rule rewards, hacking monitor, consistency-style auxiliary reward (J3) | Reward-design discipline | Low | Yes |
| Distil before RL (J3) | Teacher-distilled SFT for the 4B; distil the 0.8B | Low–medium (needs teacher reports) | Yes |
| Multi-teacher on-policy distillation (J4) | 4B → 0.8B writer; merge LoRA specialists | Medium | Yes (4B teacher ≈8 GB bf16 + 0.8B student; estimate) |
| Actor as judge (J4) | Writer doubles as verifier through a second adapter | Medium | Yes |
| SPCT GRM + meta-RM voting (J5) | Judge-training recipe; voting at evaluation only | High | No at 27B; yes at ≤4B |
| 16× conv compressor (J6) | Fewer visual tokens per image, room for priors | Low–medium (projector change + SFT rerun) | Yes |
| 3×3 pixel-unshuffle (J7) | 9× fewer visual tokens, no new parameters | Low | Yes |
| Async length-bias and staleness fixes (J7) | Only if rollouts are asynchronous | Low | Yes |
| NSA / DSA / CSA+HCA / CSA2 | Does not transfer: our contexts are only a few thousand tokens | High (pre-training) | n/a |
| mHC, Engram, Anticipatory Routing | Does not transfer: changes made at pre-training time | Very high | No |
| DSpark speculative decoding | Serving speed only; little gain on short RL rollouts | High | Drafter fits (≈1.4B weights) |

**Reproducibility:**
- No DeepSeek LLM in this list (284B–1.6T) can run on 16–24 GB; only the methods transfer.
- These can run on that hardware: DeepSeek-OCR (≈3.3B) and OCR 2 (≈3.4B), the DSpark Qwen3 drafters, and the older R1-Distill 1.5B/7B and Prover-V2-7B. This is my estimate from HF weight counts; I ran nothing.

## Checked, not kept
- **DeepSeek-OCR 2** ([arXiv:2601.20552](https://arxiv.org/abs/2601.20552), 28 Jan 2026; [code, Apache-2.0](https://github.com/deepseek-ai/DeepSeek-OCR-2)). The new encoder swaps CLIP for Qwen2-0.5B with causal queries that reorder visual tokens. OmniDocBench v1.5 = 91.09% with 256–1,120 visual tokens, a 3.73% gain over OCR-1 (§1, Table 1). Not kept: document reading order has no clear analogue in a chest X-ray, and J6/J7 already cover token reduction.
- **mHC** ([arXiv:2512.24880](https://arxiv.org/abs/2512.24880), 31 Dec 2025). Sinkhorn-Knopp projects the residual mixing matrices onto doubly stochastic matrices; 6.7% extra time at n = 4; ahead of the baseline on most of 8 benchmarks at 27B (Table 4 caption); used in V4/V4.1. Not kept: it changes the residual stream, so it needs pre-training and cannot be added to Qwen3.5 through LoRA. No code repo appears in the org listing.
- **Engram** ([arXiv:2601.07372](https://arxiv.org/abs/2601.07372), v2 12 Jul 2026; [code, Apache-2.0](https://github.com/deepseek-ai/Engram)). A hashed N-gram lookup memory with context-aware gating. Against an MoE with equal parameters and FLOPs: MMLU +3.4, BBH +5.0, Multi-Query NIAH 84.2 → 97.0 (abstract). Built into V4.1-Flash with 196B Engram parameters. Not kept: it is a pre-training module, and the text has no fine-tuning or post-training result (searches for "fine-tun" and "post-train" found nothing). Retaining medical knowledge this way would need continued pre-training of the memory tables.
- **Sparse and compressed attention:** NSA ([arXiv:2502.11089](https://arxiv.org/abs/2502.11089), Feb 2025), DSA (V3.2), CSA+HCA (V4) and CSA2 (V4.1), built for 64k–1M-token contexts. Not kept: one study plus 1–3 priors is a few thousand tokens, and all of them need (continued) pre-training. The [DeepSelect](https://github.com/deepseek-ai/DeepSelect) kernels repo (Sep 2026) serves DSA only.
- **DeepSeek-Prover-V2** ([arXiv:2504.21801](https://arxiv.org/abs/2504.21801)). Subgoal-decomposition cold start plus RL for Lean 4; MiniF2F-test 88.9%, PutnamBench 49/658 (abstract). Not kept: specific to formal proofs.
- **DSpark** ([arXiv:2607.05147](https://arxiv.org/abs/2607.05147), 6 Jul 2026; [DeepSpec, MIT](https://github.com/deepseek-ai/DeepSpec); [Qwen3-4B drafter](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7)). Semi-autoregressive speculative drafting with confidence-scheduled verification; per-user generation 60–85% faster than MTP-1 at matched throughput in V4 serving (abstract). Not kept: it speeds up serving only, the drafters target Qwen3 rather than Qwen3.5, and acceptance would fall as RL moves the policy.
- **DSec** ([arXiv:2609.22978](https://arxiv.org/abs/2609.22978), 19 Sep 2026). Sandbox infrastructure for agentic RL; I read the metadata only. Not kept: it is agent-training infrastructure, and the next-step agent is outside this scope. The same applies to V3.2's agentic task synthesis.
- **DeepSeek-V3.1 / V3.1-Terminus / V3-0324 / R1-0528** (HF, 2025). Model releases with no new report; V3.1's HF tag points to the V3 report, arXiv:2412.19437.
- **DeepSeek-V4-Flash-Vision-Exp** ([HF](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp), 31 Aug 2026, MIT). The first multimodal V4 model; it has a model card but no report, so there are no method details.
- **DeepSeek-R2.** No model, repo or arXiv paper found in the HF org, the GitHub org or the arXiv author search (2026-12-08).
- **Janus-Pro** (HF, Jan 2025). A unified image understanding and generation model; paper not opened; not relevant to RL report generation.
- **Third-party Jul–Dec 2026 arXiv papers with "DeepSeek" in the title**, e.g. a multi-layer indexer for DSA, KV-cache reuse across V4-Flash updates, and V4 post-training on Ascend. Per the listing they are not DeepSeek-AI reports; I did not check affiliations.

## Takeaways for the design
- **Main idea to borrow: a generator–verifier–meta-check loop (J1).** A small verifier names each unsupported or missing finding and is checked against label truth. The writer is rewarded both for the report and for an honest self-check. This gives a precision reward that penalises hallucinated findings, plus a score per finding for the conformal module.
- **Adopt V3.2's cheap GRPO fixes by default (J2):**
  - Keep Sampling Mask with top-p.
  - Off-policy sequence masking when rollouts are reused or come from vLLM.
  - The unbiased KL form only if KL is kept.

  They change the loss only and cost no memory. Keep Routing is needed only for the MoE ablations. C9's "Keep Routing" is now verified (§3.1).
- **DeepSeek's own evidence argues for distilling before RL (J3, J4).** Small models gain more from distillation than from RL, and their neural reward model was gamed. So distil first (teacher SFT for the 4B; on-policy distillation from the 4B into the 0.8B writer). Keep the main reward rule- or label-based, and treat any LLM judge as a small term that is monitored.
- **DeepSeek has moved from scalar reward models to rubric-guided generative judges (V3.2, V4), including the actor judging itself.** A rubric per study, built from the reference report's labels, fits report quality well. Implement it as a second LoRA on the writer, because a 27B GRM (J5) does not fit.
- **Cut visual tokens with 3×3 pixel-unshuffle (J7) or a learnable conv compressor (J6), staying ≤10× (J6's 97% vs 60% fidelity curve).** Test against RadGraph F1 and per-finding recall, and use the freed context for prior studies.
- **DSA/CSA/HCA, mHC, Engram, Anticipatory Routing and DSpark do not transfer.** They are pre-training or serving changes; cite them as related work only.

## Gaps
- §3.1 of V3.2 reports no ablation numbers for the four GRPO fixes. Their effect on a dense 4B with LoRA is untested.
- I read only the method paragraphs for V4/V4.1 on-policy distillation and the actor-as-judge GRM, so I have no quantitative ablations for them.
- I did not check whether TRL, verl or vLLM can return top-p/top-k sampling masks or MoE routing indices, which Keep Sampling Mask and Keep Routing need.
- DeepSeek-GRM weights sit in a personal HF collection (BBQGOD) and on ModelScope. I did not open them, so licence and availability are unknown.
- R1: the Nature page and DOI were not opened; the journal reference comes from arXiv metadata only. I also did not check whether the R1 GitHub repo holds training code.
- The V4 report date is unclear: arXiv API v1 says 2026-04-26, while the 2606 ID prefix and an HF Papers search snippet say June 2026.
- mHC's 27B row in Table 4 was not captured; only the caption's claim is used.
- DSec: I read the metadata only, not the abstract or the paper.
- No DeepSeek paper covers medical imaging or report generation. Every transfer judgement here is my own inference, not DeepSeek's evidence.
- Search coverage limits:
  - The HF listing covers 50 models and the GitHub listing 30 repos.
  - The arXiv queries were author "DeepSeek-AI" and "DeepSeek" in the title.
  - A Jul–Dec 2026 DeepSeek paper with neither, and no deepseek-ai link, could be missed. A query for abstracts with github.com/deepseek-ai links returned nothing, possibly a query-syntax issue.
