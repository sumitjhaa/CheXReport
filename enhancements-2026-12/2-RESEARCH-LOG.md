# Research log: 48 papers, December 2026 round

**How this was checked.** Each entry was found on the web on **2026-12-09** and its arXiv abstract page or
HTML version was read. The ID links to the page. A number in the *Reported* column is the paper's own
claim, **not** a reproduction. Where an entry has no ID, the venue link is given instead.

**Notation.** `Use` says what the paper does for the third paper: **decides** (changes a choice),
**supports** (a citation for something we already do), **threatens** (a claim we must weaken or answer),
or **background**.

---

## 1. RL for chest X-ray report generation (17)

| Paper | Method, one line | Reported | Use |
|---|---|---|---|
| [OraPO](https://arxiv.org/abs/2509.18600) 2509.18600, CVPR 2026 | Single-stage RL-only training of a 3B VLM with a sentence-level fact-entailment reward, plus DPO steps that recycle zero-reward rollouts. | With **1K training samples**: MIMIC-CXR F1 0.357 / recall 0.891; CheXpert Plus F1 0.341 vs SFT 0.106; beats a model trained on 1.27M samples. | **decides** — the strongest existence proof that RL, not data or size, carries the gain. Also shows RL-only can work, against EditGRPO's collapse. |
| [SDR](https://arxiv.org/abs/2606.00440) 2606.00440 | GRPO with permutation-invariant **set-distance** rewards (Chamfer/Hausdorff/OT between frozen sentence-embedding sets) instead of exact-match or step rewards. | +6.80 BERTScore, +7.82 RadGraph, +4.45 CheXbert relative over SFT and exact-match GRPO, at 2B and 4B. Exact-match GRPO scored **below SFT** at 2B. | **decides** — replace the token/entity reward with a set-distance term. The cheapest single quality win in this log. |
| [HERO](https://arxiv.org/abs/2601.03321) 2601.03321 | Factorised GRPO that routes supervision to segment-, token- and completion-level factors; heterogeneous reward. | MIMIC-CXR RadGraph-F1 0.354, RaTEScore 0.649, micro-F1(14) 0.574; beats DPO and EditGRPO. | **supports** — vanilla GRPO's uniform credit is a known defect; cite when justifying a segmented reward. |
| [MRG-R1](https://arxiv.org/abs/2512.16145) 2512.16145 | GRPO with a margin-based CheXbert cosine reward and a format reward, from HuatuoGPT-Vision-7B. | MIMIC F1 19.45 → 40.39; **SFT alone dropped it to 14.64**; IU-Xray 6.52 → 51.88. | **supports** — rare direct evidence that clinical RL beats SFT at 7B. If the same order holds at <1B, the thesis is proven. |
| [RadHiera](https://arxiv.org/abs/2511.10065) 2511.10065, MICCAI 2026 | SFT then GRPO on Qwen2.5-VL-3B with hierarchical rewards: quality/factuality, impression severity, findings–impression consistency. | CheXbert-F1 0.332 (SFT) → 0.368 (GRPO) → 0.394 (full reward); released 3B weights. | **supports** — the cleanest reward-ablation template at 3B. Copy its ablation order. |
| [EditGRPO](https://arxiv.org/abs/2509.22812) 2509.22812, AACL 2025 | GRPO groups that mix own rollouts with sentence-edited copies toward the reference; composite RadGraph + CheXbert + RaTE reward. | CheXbert micro-14 0.5144 → 0.5594; **GRPO without SFT collapses to 0.1735**; beats MAIRA-2 7B on most clinical metrics. | **decides** — the small model needs a warm start. Confirms our SFT→RL order and warns against RL-from-base. |
| [DiTPO / DEER](https://arxiv.org/abs/2603.04022) 2603.04022 | Token-weighted GRPO with a diagnostic-diversity sampler. | 3B: SFT F1 0.385 → 0.516; DEER reaches it on **20% of RL samples**; CheXpert Plus 0.355. | **decides** — sample studies by label coverage, not uniformly. Directly reusable in `kaggle_job.py` data order. |
| [ESC-RL](https://arxiv.org/abs/2604.13598) 2604.13598, ACL 2026 | GEAR reward: separate terms for grounded true positives, recovered misses and suppressed false alarms, plus learned preference data. | MIMIC CE P/R/F1 0.632/0.625/0.608; +1.4 GREEN from GEAR in ablation. | **adapt** — replace our single asymmetric term with three. Reject the self-generated preference part (hacking vector). |
| [MARL-Rad](https://arxiv.org/abs/2603.16876) 2603.16876 | Three region agents plus a global integrator, trained on-policy with clinical rewards. | MIMIC B-4 0.142, CheXbert 0.556, GREEN 0.398; better laterality consistency. | **background** — gives us a laterality metric (a left/right swap no current metric catches). |
| [ConRad](https://arxiv.org/abs/2603.29492) 2603.29492, MICCAI 2026 | GRPO with a log-scoring-rule reward to emit calibrated report- and sentence-level verbalised confidence, with the loss masked to confidence tokens. | Report ECE 0.537 → 0.099, AUROC 0.519 → 0.644, quality held constant. | **adapt** — a cheap second RL stage that adds a usable output without moving quality. |
| [UR²-MLLM](https://arxiv.org/abs/2608.22217) 2608.22217, EMNLP-F 2026 | Three stages on Qwen2.5-VL-3B: uncertainty-aware perception, grounded reasoning, then GRPO. | SOTA on MIMIC/IU-Xray vs MAIRA-2 7B and HuatuoGPT-Vision-7B. | **supports** — 3B with modern training beats 7B SFT. Also a caution: it needed two SFT stages, so the claim is "modern training", not "RL alone". |
| [PR-controllable RRG](https://arxiv.org/abs/2606.21447) 2606.21447 | Group-relative optimisation over a hybrid clinical + NLG reward, with an inference-time λ for precision/recall. | Clinical F1: baseline 0.342 → clinical reward 0.423 → group-relative 0.459 → both 0.571. | **decides** — the decomposition proves *both* parts are needed. Add the λ knob: it is free and it is a nice result. |
| [REVA-PO](https://arxiv.org/abs/2607.10147) 2607.10147, ECCV 2026 | Response-weighted regularisation plus validation-anchored policy resets instead of a static KL reference. | 1st on 5/6 NLG metrics on IU-Xray, 4/6 on MIMIC; RadGraph-F1 +12.8% over prior leaders. | **adapt** — reset to the best validation checkpoint rather than trusting an EMA reference. |
| [UniRG-CXR](https://arxiv.org/abs/2601.17151) 2601.17151 | SFT → KL-regularised RL on a composite rule + model + LLM reward, Qwen3-VL-8B. | ReXrank SOTA; SFT→RL RadGraph 0.236 → 0.267, 1/RadCliQ 0.962 → 1.110; RL-only and no-KL variants drop 4.9–11.4%. | **decides** — copy the ablation shape (reward set, steps, KL) and the three-way reward; cite as the 8B anchor. |
| [DobicVLM](https://arxiv.org/abs/2607.18988) 2607.18988 | MedGemma-4B SFT + GRPO with rule-based rewards (structure, anatomy checklist, semantic similarity, length). | Blinded 69-case review: impression accuracy 27.2% vs Gemini 2.5 Flash 10.7%; **referral/appropriateness did not improve**. | **threatens** — the closest thing to a decision-aware reward, and the decision metric got worse. Our paper must measure "appropriate next step" explicitly or a reviewer cites this. |
| [BoxMed-RL](https://arxiv.org/abs/2504.18453) 2504.18453, MedIA 2026 | Two-phase: CoT concept learning, then spatially verifiable RL with a box/IoU reward, on Qwen2-VL-**2B**. | ~+5% on LLM-based metrics and +7% METEOR/ROUGE-L over SOTA; B-4 0.178, METEOR 0.220, ROUGE-L 0.404. | **supports** — the smallest verified RL-for-RRG model at 2B, and a grounding reward precedent. |
| [RadVLM-GRPO](https://proceedings.mlr.press/v315/gundersen26a.html) PMLR 315, MIDL 2026 | Matched SFT vs SFT+GRPO runs at 8B with clinically grounded rewards; thinking vs non-thinking. | ROUGE-L 26.0 → 29.9, CheXbert micro 49.0 → 57.0, RadCliQ 1.14 → 0.86; **explicit thinking adds nothing**; a RadGraph-only reward collapses CheXbert to 34.1. | **decides** — copy the matched-ablation protocol, and keep our small model in direct-answer mode. |

Also seen, not loggable in full (no arXiv ID found, or venue only): **CURV** (NeurIPS 2025, 3B + GRPO +
coherence reward), **FiR-Rad** (segment-level GRPO, IEEE TMI 2026, PMID 41701595), **CLARIFID** (PPO on
impression CheXbert-F1, *Expert Systems with Applications* 2026), **VALOR** (2512.16201, GRPO on
LLaVA-Med, IU-Xray B-4 1.67 → 5.70), **CXRMate-2** (2604.18967, RAD-DINO + Q-Adapter + LLaMA-3.2-3B +
GRPO, +11.2 GREEN over MedGemma 1.5 4B).

---

## 2. RL training algorithms after GRPO (16)

Most of these come from maths and code. The transfer to a report reward is a hypothesis, and every one of
them is a cheap ablation at 360M–1.7B.

| Paper | Method, one line | Reported | Use |
|---|---|---|---|
| [Shrinkage baselines](https://arxiv.org/abs/2511.03710) 2511.03710 | Stein-type shrinkage estimator mixes the per-prompt mean with the cross-prompt mean as the RLVR baseline. | Provably lower-variance gradient; drop-in, no new hyperparameters. | **decides** — at 360M–1.7B, variance is the whole problem. ~15 lines in `group_advantages`. |
| [Variance-aware baselines](https://arxiv.org/abs/2511.23310) 2511.23310 | Theory of baseline choice under a KL term, plus an SNR-driven adaptive learning rate. | Identifies when the prompt-mean baseline and a fixed LR are suboptimal. | **supports** — the citation for treating the baseline as a design choice, not a constant. |
| [VCPO](https://arxiv.org/abs/2602.17616) 2602.17616 | Variance-controlled policy optimisation: LR scales with effective sample size, plus a closed-form minimum-variance baseline for off-policy data. | Stable at 128 off-policy steps; matches synchronous accuracy 2.5× faster. | **adapt** — only if rollouts get reused (a replay buffer). |
| [Replay study](https://arxiv.org/abs/2604.08706) 2604.08706 | Systematic study of replay buffers: staleness–variance vs diversity vs generation cost. | A good buffer saves **up to 40% of the compute** to a given accuracy. | **decides** — 30 GPU-hours a week makes a 40% compute saving the difference between 7 methods and 12. |
| [L2RR](https://arxiv.org/html/2611.00586) 2611.00586 | Learns the prompt-sampling distribution from limited feedback to cut rollout cost. | Qwen2.5-Math-1.5B: 47.7 → 50.3 with rollouts cut 7.6M → 3.0M. | **adapt** — the natural sampling for us is by CheXbert label coverage (same idea as DiTPO). |
| [AERO](https://arxiv.org/html/2602.14338) 2602.14338 | Adaptive rollout reallocation with Bayesian estimation to avoid group-gradient dead zones. | ~2× fewer FLOPs, ~1.9× faster, better Pass@8. | **adapt** — the cheapest fix for our all-equal-reward groups, next to DAPO's dynamic sampling. |
| [DARA](https://arxiv.org/html/2610.00574) 2610.00574 | Density-aware aggregation: inverse-sqrt correction for how often each objective is active, after per-reward normalisation. | Up to 26% fewer steps for format compliance, 65% fewer for length, vs GDPO. | **decides** — GDPO is in our code; DARA is the 2026 repair. ~30 lines in `combine_rewards`. |
| [SA-MRPO](https://arxiv.org/html/2608.16072) 2608.16072 | Standardise each reward, then discount saturated objectives by batch-level headroom. | Beats GDPO on the harder objective in 12/15 comparisons, up to +5 AIME24. | **adapt** — alternative to DARA; test one, cite both. |
| [CorrGRPO](https://arxiv.org/html/2609.36820) 2609.36820 | Decorrelates per-reward advantages before aggregation. | 63.38 → 67.61 all-exact on RLLA-4K; +2.7 avg points. | **background** — our rewards are correlated by construction (CheXbert and RadGraph agree often). Worth one sentence. |
| [RDPO](https://arxiv.org/html/2605.13641) 2605.13641 | Magnitude-aware quantile normalisation plus Mahalanobis whitening per reward subspace, for binary/fractional/continuous rewards. | Best IFEval/SOP-Maze among compared models. | **background** — the fully general version of DARA. |
| [QGLAS](https://arxiv.org/html/2609.34718) 2609.34718 | Length control that isolates the length signal, restricts where it acts, and scales it to local quality. | Better quality–length trade-off across models and reward sources. | **decides** — replace the fixed length penalty with this. Length alone predicts hallucination risk, so this is also a safety term. |
| [LACONIC](https://arxiv.org/abs/2602.14468) 2602.14468 | Length-aware constrained RL: a length cost whose scale is a dual variable adapted online, with a guarantee. | 50.28 vs 51.06 pass@1 at **−52% length**; −71% on another model. | **adapt** — the version with a bound, if a reviewer asks what the length cap guarantees. |
| [GR³](https://arxiv.org/html/2603.10535) 2603.10535 | Multiplicative group-relative reward rescaling with advantage-aware calibration against length inflation. | 7B: 39.4 → 46.9 while tokens fall 14,032 → 8,582. | **supports** — length inflation is real and fixable without an accuracy trade. |
| [TinyLoRA](https://arxiv.org/html/2602.04118) 2602.04118 | LoRA below rank 1, down to a single trained parameter, for GRPO. | Qwen2.5-7B GSM8K 76 → 95 training 10k params. | **decides** — we already sweep rank 1; cite this as the extreme. |
| [PEFT-RLVR evaluation](https://arxiv.org/abs/2512.23165) 2512.23165 | 12+ PEFT methods head-to-head under RLVR. | **DoRA and AdaLoRA beat standard LoRA; DoRA can beat full fine-tuning; SVD-initialised LoRA (PiSSA/MiLoRA) collapses.** | **decides** — one config flag, and it removes a reviewer objection about the adapter choice. |
| [Plasticity vs Rigidity](https://arxiv.org/html/2601.06677) 2601.06677, EACL-SRW 2026 | Micro-budget (24 h, one A40) study of adapter rank vs base-model specialisation. | High rank (r=256) makes generalists improve; **specialised Qwen3-0.6B collapses**. | **threatens** — a 0.6B specialist may not be able to learn from RL. Test rank before blaming the algorithm. |
| [S-GRPO / T-SPMO](https://arxiv.org/abs/2504.20834) 2504.20834 | Critic-free RL on a small, informative subset of output tokens, for LoRA-only memory budgets. | Qwen2-1.5B SVAMP 46 → >70; **full-token GRPO under LoRA failed to beat base**. | **decides** — a direct warning for our LoRA-only setup, and the fix if RL does nothing. |
| [CuMa](https://arxiv.org/abs/2511.04902) 2511.04902 | Label-free RL for weak small models: difficulty-binned curriculum + majority-vote masking. | Qwen2.5-**0.5B** Math500 23.4 → 32.8; TTRL collapses to 0.0 at 0.5B. | **background** — the <1B RL literature is thin and mostly negative. Useful for the introduction. |

Not logged in full, but relevant as length or credit-assignment controls: `Leash` (2512.21540), `ALP`
(2506.05256), `CEEH` (2602.22642), `SPO` (2505.23564), `TEMPO` (2509.18314), `OPRL` (2509.19199), `FSPO`
(2509.09177), `VPR` (2605.10325), `SC-GRPO` (2606.18810), `SMOPD` (2608.03092), `Self-Credit` (2610.28388),
`ProCredit` (2609.27532), `GACA` (2609.12424), `MRTPO` (2610.21439), `SHARPO` (2610.00838).

---

## 3. Small models, MoE, efficiency and retention (10)

| Paper | Method, one line | Reported | Use |
|---|---|---|---|
| [MedQwen / Sparse Spectral LoRA](https://arxiv.org/abs/2604.01310) 2604.01310 | Routed LoRA MoE (2-of-8 experts) initialised from SVD segments of the pretrained weights, with residual compensation. | 95.3% of a full-rank MoE with **339× fewer trainable parameters**; sequential forgetting **~5%** vs 20–50%. | **decides** — if we do the MoE arm, this is the construction that has retention evidence. |
| [EMGKT](https://arxiv.org/html/2610.11303) 2610.11303 | Multi-granularity knowledge encoder + fine-grained distillation + a mixture-of-disease-expert head, as an add-on to existing RRG models. | IU-Xray B-4 0.101 → 0.113, ROUGE-L 0.310 → 0.321; MIMIC F1 0.476 → 0.488. | **supports** — the only 2026 MoE paper *on report generation*, and its gain is small. Confirms MoE is an ablation. |
| [CADRE](https://arxiv.org/abs/2606.23487) 2606.23487 | Frozen BiomedCLIP + LoRA with self-scaling Fisher consolidation and an anchor drift penalty. | Forgetting 0.075 → 0.011 at **0.23% trainable params**; only method with positive backward transfer. | **adapt** — if the retention audit fails, this is the cheapest structural fix after adapter scaling. |
| [Continual-learning audit of medical VLMs](https://arxiv.org/html/2607.12048) 2607.12048 | Measures forgetting across classification/detection/counting/**report generation**, with LoRA drift. | SeqFT report-gen forgetting ratio up to **1.00** (total loss) versus 0.00 for replay or SPG on some orders. | **decides** — retention must be measured per task on report generation itself, not assumed from classification results. |
| [μ²Tokenizer](https://arxiv.org/abs/2507.00316) 2507.00316 | Differentiable multi-scale tokenizer compressing 16,384 CT tokens to 256 for a **Llama-3.2-1B** decoder, then DPO on GREEN. | CT-Rate GREEN 0.429 at 1B vs 0.113 for an 8B baseline. | **supports** — a 1B decoder with aggressive visual compression is enough. Direct precedent for 360M–1B. |
| [CXRG-SVLM](https://www.nature.com/articles/s41598-026-77203-3) Sci. Rep. 2026, no arXiv | Frozen RAD-DINO + 4-bit Qwen2.5-3B with QLoRA. | 1.99B loaded / 38.1M trainable (1.91%); IU-Xray ROUGE-L 0.3527, METEOR 0.2744, 5.27 s/report on one GPU. | **supports** — our exact encoder + a small decoder already works, and gives the cost per report to beat. |
| [LePaX](https://arxiv.org/abs/2607.06909) 2607.06909 | Lesion-aware patch discovery keeps a fixed 128 visual tokens at up to 1920×1920. | B-4 0.253 / ROUGE 0.380 at 1920² vs 0.237 / 0.350 at 384², with >10× fewer tokens. | **adapt** — our 12×12 pool is a crude version. If resolution matters, this is the modern pooling. |
| [Resolution meets reduction](https://arxiv.org/html/2608.08713) 2608.08713 | Encoder resolution × token-compressing projector, with 1–4B decoders. | CT-RATE macro-F1 49.5 with a 32× token-reducing projector. | **background** — supports "compress the visual tokens, do not shrink the resolution". |
| [MedGemma 1.5](https://arxiv.org/html/2604.05081) 2604.05081 | 4B medical VLM with an explicit small-model comparison column. | MIMIC-CXR RadGraph-F1 27.2 (vs 21.9 for the 1.0 4B). | **supports** — a clean 4B anchor number, from a model anyone can download. |
| [MedSTP](https://arxiv.org/abs/2610.22751) 2610.22751 | Training-free pre-decoding visual-token pruning for medical VLMs. | Competitive with SparseVLM/VisPruner on RadImageNet-VQA. | **background** — only if the T4 memory budget binds. |

---

## 4. Conformal prediction and risk control (7)

| Paper | Method, one line | Reported | Use |
|---|---|---|---|
| [Per-organ bound-aware RCPS/CRC](https://arxiv.org/abs/2608.18193) 2608.18193 | Per-organ recall thresholds with betting bounds, then an audit of transfer to another site. | In-distribution control holds (mean FNR 0.028, ≤α in ≥95% of 20 splits); **after transfer, 7 of 12 organs exceed α=0.10** while the global risk still looks fine. | **threatens** — the direct evidence that per-class control breaks under site shift. Our §6 must include a per-site audit, or a reviewer supplies this citation. |
| [Site-conditional federated CRC](https://arxiv.org/abs/2606.20115) 2606.20115 | Shows pooled CRC protects the average site, then shrinks per-site risk curves. | Pooled CRC violates coverage at **40% of institutions**, worst by 7.8 points; shrinkage gives 2/20 violations. | **threatens + adapt** — the fix is per-site shrinkage. Reusable for the study's external test. |
| [Calibrated triage for medical VLMs](https://arxiv.org/abs/2606.15910) 2606.15910 | Split-conformal / Learn-then-Test certification of accepted-answer error for 5 medical VLMs, 9 confidence estimators. | At a 20% error tolerance the best estimator "defers about a quarter of radiology cases under a distribution-free guarantee". | **supports** — the selective-prediction protocol and the "exchangeable unit" question, which our router needs too. |
| [ConfGuide](https://arxiv.org/abs/2604.14980) 2604.14980 | CRC with an FNR loss builds a multi-label CXR prediction set, then a VLM argues for and against each remaining pathology. | At α=0.45, empirical FNR 0.434; micro-F1 50.76 vs 36.05 for CRC alone. | **supports** — the closest existing bridge from a conformal set to advice, and the number to beat. |
| [SCoRE](https://arxiv.org/abs/2603.24704) 2603.24704 | Selective conformal risk control with e-values for any bounded continuous risk; applied to LLM abstention on MIMIC-CXR report generation. | Realised risk tracks target with only **100 calibration reports**. | **decides** — replace a boolean "aligned" label with a graded risk, and use e-values when calibrating on few positives. |
| [FDR-controlled medical extraction](https://arxiv.org/abs/2603.00924) 2603.00924 | Risk-controlling prediction sets calibrate per-category acceptance thresholds so FDR among accepted outputs is bounded. | At α=0.10 on RadGraph/MIMIC-CXR: Llama-4-Maverick rejects 19.6%, GPT-4.1 rejects 59.3%; at α=0.05 both reject 100%. | **threatens** — a useful warning that at strict α the gate can reject everything. Report the rejected share, not just validity. |
| [CONRep](https://arxiv.org/abs/2602.03910) 2602.03910 | Label- and sentence-level conformal calibration of CXR reports into certain / uncertain / highly-uncertain strata. | Certain strata have significantly higher per-finding AUROC and agreement (P<0.001). | **supports** — the stratification idea fits our three-way bands. |
| [Risk-sensitive CP for catheters](https://arxiv.org/abs/2505.22496) 2505.22496 | Multi-task CXR model with split CP and a stricter α for critical device findings. | 90.68% overall coverage, **99.29% for critical conditions**, zero high-risk mispredictions; 9.24% empty (abstain) sets. | **supports** — a clinical precedent for a stricter α on the critical class. |

---

## The five to read first

1. **SDR** (2606.00440) — changes our reward, the cheapest quality win.
2. **OraPO** (2509.18600) — the strongest "RL beats size and data" evidence.
3. **OraPO's opposite, DobicVLM** (2607.18988) — a decision-aware reward that made the decision metric worse.
4. **Per-organ RCPS** (2608.18193) — the paper that breaks naive per-class guarantees under shift.
5. **Plasticity vs Rigidity** (2601.06677) — the evidence that a 0.6B specialist may not learn from RL at all.

## What this log does not contain

- No number was reproduced. All are the papers' own claims.
- No full-text table was transcribed except where the entry says "ablation".
- Three items have no arXiv ID (CURV, RadVLM-GRPO, CXRG-SVLM) and one is a leaderboard entry only
  (MoERad). They are named, not cited as if they were arXiv papers.
