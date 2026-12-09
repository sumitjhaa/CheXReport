# Round 7: the second sweep, and the gaps it found

Follow-up to `2-RESEARCH-LOG.md`. Five targeted searches on the axes the first log missed:
cheap RL hardware, preference methods, test-time selection, data and priors, and evaluation validity.
**47 more items** were found; the 30 that matter are below.

**How this was checked.** Web, 2026-12-09, each item with its link. Numbers are the papers' own claims.

---

## 1. The T4 problem has a 2026 answer, and we missed it

This is the most useful finding of the round. Six methods make RL fit a small GPU, and only one of them
(`S-GRPO`) is in our log.

| Method | ID | What it does | Memory or time number | Fit for a T4 |
|---|---|---|---|---|
| **QeRL** | [2510.11696](https://arxiv.org/abs/2510.11696) | NVFP4 weights + LoRA for RL; quantisation noise also raises exploration | 7B: 15.2 → **5.9 GB**; first 32B GRPO on one H100; 1.2–2.0× faster. **QLoRA-NF4 was slower** (×0.7–0.8) | **test** — the only one with a real memory table |
| **Sparse-RL** | [2601.10079](https://arxiv.org/abs/2601.10079) | Compressed KV cache during rollout, plus a correction for the rollout/train mismatch | KV memory −35.1% (1B) to −53.3% (1.5B); 512-token budget ≈ full KV | **adopt if OOM** — and it explains why naive sparse GRPO collapses |
| **QuRL** | [2602.13953](https://arxiv.org/abs/2602.13953) | Quantised actor for rollout, full-precision update, with clipping fixed for the drift | **20–80% faster rollout**; rollout is up to 70% of RL time | **test** |
| **Liger GRPO** | [HF blog](https://huggingface.co/blog/liger-grpo) | Fused, chunked kernels replace materialised logits | **−40% peak memory**, no quality drop; composes with PEFT | **adopt** — it is a flag, not a method |
| **Unsloth standby** | [docs](https://docs.unsloth.ai/get-started/reinforcement-learning-rl-guide/memory-efficient-rl) | vLLM rollout engine in standby so trainer and rollout share one GPU | **T4, Qwen3-4B GRPO: 15.1 → 13 GiB**, and no OOM at 0.95 utilisation | **adopt** — the closest evidence to our exact hardware |
| **LoGRA** | [2610.06647](https://arxiv.org/abs/2610.06647) | Learning signal kept in low-rank gradient sketches | −45.7% training memory | background |
| **PocketRL** | [2611.37942](https://arxiv.org/abs/2611.37942) | Gradient projection + 16-bit weights | 7B RLVR on one 32 GB card for **$4.71** | background — but its accuracy claim is contested |
| **MARLaaS / SkyRL** | [2605.08527](https://arxiv.org/html/2605.08527) | Multi-LoRA batching during rollout | 5× throughput | background |

**Gap:** our `5-PLAN.md` step 2 treats "fp16 `inf`" as the only memory question. It is not. The plan should
test QeRL-style NF4 weights and Liger/Unsloth memory flags **in the same probe run**, because they change
which decoder fits at all. If 1.7B fits in NF4, the size curve gets a fourth point.

**No paper does RL report generation on a free-tier GPU.** The closest is Unsloth's own T4 notebook. That
is a small but real novelty in the cost section: "we report the first free-hardware training recipe for
this task" is defensible if the numbers are logged.

---

## 2. The reward we recommended is hackable, and this is now measured

Round 6 recommended RadGraph + CheXbert + set distance. Three independent 2026 papers report those exact
terms failing under RL.

| Paper | What it reports | Consequence for us |
|---|---|---|
| [REVA-PO](https://arxiv.org/abs/2607.10147) | CheXpert-F1 as a reward → **policy collapse early in training**; RadGraph-F1 is hacked by **entity stuffing**; the authors fall back to BLEU-4 | RadGraph cannot be the dominant term, and an entity-count guard is needed |
| [RadVLM-GRPO](https://arxiv.org/abs/2512.10691) | RadGraph-F1-only reward: report length **207 → 93 tokens**, CheXbert micro **49.0 → 34.1**; explicit "strong signs of reward hacking" | A single clinical reward term collapses the report. This is the strongest warning in the whole log. |
| [Rubric-based RL](https://arxiv.org/html/2605.12474v1) | With a weak verifier, reward keeps rising while true quality plateaus; exploitation rate P(incorrect \| newly credited) rises **39% → 65%** | Monitor a held-out judge, not just the reward |
| [Rubric Dropout](https://arxiv.org/html/2608.11669) | Training judge up, **gold judge down 3 pts (HealthBench-Hard) and 22 pts (ResearchQA)** | Keep an independent monitor and report both curves |
| [CXR-RL verification](https://arxiv.org/abs/2609.31911) | Joint answer + reasoning verification: RadGraph-F1 **27.9** vs 21.0 answer-only, 23.2 reasoning-only | Verifying more than the answer buys ~+7 points |
| [Medical checker trainability](https://arxiv.org/html/2605.25988) | An LLM log-prob checker labelled **>97% of claims "neutral"** → zero gradient | A checker that is always right is a checker that never teaches |

**Gap, and the fix:**
1. Add an **entity-stuffing guard**: penalty when the entity count exceeds the reference by more than a
   set fraction, independent of F1. This is a unit test, not a run.
2. Log **three curves every run**: training reward, held-out judge, mean length. A reward up with the
   judge flat is the hacking signature.
3. Report the **length trajectory**, not just the final length.

---

## 3. Preference optimisation is a missing baseline family

Our table compares seven RL objectives and no preference method. Four 2026 papers compare them, and the
answer is not one-sided.

| Paper | Comparison | Result |
|---|---|---|
| [CheXalign](https://arxiv.org/abs/2410.07025) | DPO, LC-DPO, IPO, KTO, ORPO under AI-feedback judges | **KTO 0.341 vs DPO 0.285** CheXbert micro; also documents length exploitation in pairs |
| [HERO](https://arxiv.org/abs/2601.03321) | DPO vs its own factorised GRPO, same rewards | **DPO 0.390 vs 0.607** — DPO collapses |
| [MedQPA-Gen](https://aclanthology.org/2026.findings-emnlp.688.pdf) (ACL-F 2026, no arXiv) | iterative DPO vs GRPO, same judge | GRPO **0.7385** vs DPO **0.7354** — a tie, DPO framed as steadier |
| [OraPO](https://arxiv.org/abs/2509.18600) | hybrid: failed GRPO rollouts recycled as DPO negatives | best of all three, with 1K samples |
| [PU-DPO](https://arxiv.org/abs/2608.05341) | omitted findings treated as *unlabeled*, not negative | consistent detection gains; omission rates measured at **11.3% (effusion) to 43.8% (cardiomegaly)** |
| [RDPO](https://arxiv.org/abs/2509.21351) | random contrastive pairs, no reward model | up to **+5%** on clinical metrics, SOTA on MAIRA-2 |

**Gap:** add **two rows** to the main table: `DPO` and `KTO`, trained on AI-feedback pairs from the SFT
policy. Cost: about one run each. Value: it turns "RL is better" into "group RL beats preference
optimisation at this scale", which is a stronger claim and a reviewer question already asked.

**Also:** PU-DPO's omission rates are an argument that CheXbert labels on IU-Xray are noisy in a specific,
measurable way: an unreported finding is not a negative finding. Our label-noise screen (W6 in the matrix)
should use this idea explicitly.

---

## 4. Best-of-N selection is a free gain, and the selector is the whole story

Round 6 listed "decision best-of-N" as one ablation line. The 2026 evidence says the selector matters more
than N.

| Selector | ID | Gain over plain sampling |
|---|---|---|
| **Clinical consensus selection (CCS)** | [2605.30131](https://arxiv.org/abs/2605.30131) | upper-quartile relative clinical gain **δ ≥ +4.17%**; perplexity-based and clustering-based BoN were **below** sampling |
| **Set-distance selection (SDR)** | [2606.00440](https://arxiv.org/abs/2606.00440) | **+16.4% relative** BERTScore; mid-generation pruning cuts tokens >50% at full-BoN quality |
| **Sentence-level process reward model** | [2510.23217](https://arxiv.org/abs/2510.23217) | weighted BoN **+7.4% relative** CheXbert-F1 |
| **Med-PRM / MAPLE** | [2506.11474](https://arxiv.org/abs/2506.11474), [2603.08987](https://arxiv.org/html/2603.08987) | +13.5% on medical QA; gains **saturate at 16–32 rollouts** |
| Transition-vector selection (priors) | [2606.28393](https://arxiv.org/abs/2606.28393) | beats random on all 3 generators; largest gains on the impression |

**Gap:** a BoN row at N=4, 8, 16 with two selectors (perplexity and set distance) is roughly 30 lines of
evaluation code and no training. It also answers "is RL better than just sampling more?" — a question a
reviewer will ask, because perplexity-based BoN *underperforms* plain sampling here.

---

## 5. Metric validity: our headline metric choice is now wrong

The round-6 matrix says headline metrics are GREEN, RaTEScore, CRIMSON. Four 2026 audits sharpen this and
one contradicts it.

| Paper | Finding |
|---|---|
| [RadEval](https://arxiv.org/abs/2509.18030) | GREEN tracks total clinically significant errors best; **CheXbert is misaligned** — its score can rise with more errors; RadCliQ/ROUGE/BLEU/RadGraph not significant when pooled |
| [VERT](https://arxiv.org/abs/2604.03376) | GREEN is the most robust existing metric; newer CXR-specific metrics do not beat it; all judges miscount omissions; VERT +26% Kendall τ over GREEN |
| [QAScore](https://arxiv.org/pdf/2606.15037) | QA-based scoring correlates with radiologist error counts far better: Pearson **0.387** vs RadGraph-F1 0.174, RadCliQ 0.202, BLEU-4 0.119 |
| [ReRef](https://arxiv.org/abs/2609.19093) | Rewriting references along a reporting-style taxonomy **flips model rankings** (Libra 1st → 2nd, CheXOne 3rd → 1st on RadCliQ) |
| [CTest-Metric](https://arxiv.org/html/2601.11488) | Lexical metrics swing up to 49% under rephrasing; GREEN best expert alignment (ρ 0.70) |

**Gap and fix:**
- Drop CheXbert as a headline metric. Keep it as a *reward* term and a secondary row, and say why.
- Add one QA-style metric (QAScore or a local QA judge) as the primary clinical number.
- Report the **style-standardised** result if feasible, or at minimum say that rankings are style-sensitive.
- Report each metric beside the length, as already planned.

This is a change to `3-TECHNIQUE-MATRIX.md` §5, not a new experiment.

---

## 6. Data: three measured traps

| Trap | Paper | Number |
|---|---|---|
| LLM-"cleaned" reports destroy content | [Slop Paradox](https://arxiv.org/html/2606.17791v1) | rewriting removes **51.4% of entities** but only 2.5% of image–text alignment; standardisation costs 14.9–16.5% alignment |
| Omitted findings become false negatives | [PU-DPO](https://arxiv.org/abs/2608.05341) | omission 11.3% (effusion) to 43.8% (cardiomegaly) |
| Wrong view labels and noisy history | [SURE-Med](https://arxiv.org/html/2508.01693v1) | view-label repair + history filtering gives SOTA on both MIMIC and IU-Xray |

Plus a curriculum that works: [CURE](https://arxiv.org/abs/2601.15408) (CVPR 2026) resamples by measured
per-category error and cuts hallucination **18.6%** with no new data.

**Gap:** we planned a "label-noise screen" but no explicit rule. Fix: for every study, compare the report's
negation structure with the CheXbert label vector; if a critical finding is negative on the image side but
omitted in the text, keep it and mark the label **unlabelled**, not 0. This is PU-DPO's idea and it is a
five-line change to the label loader.

---

## 7. Priors are a setting difference, not a missing feature

Round 6 said the smallest RL models are 2B and 3B. That is true *for RL*. It is not true for report
generation with prior studies:

| System | ID | Size | Result |
|---|---|---|---|
| **CPVB-RG** | [2610.28289](https://arxiv.org/abs/2610.28289) | **82M decoder** | F1RadGraph **0.2847**, VLScore 0.6692 on MIMIC-CXR — against 0.2647 for MAIRA-2 7B |
| TALON | [2609.20826](https://arxiv.org/abs/2609.20826) | — | CE-F1 0.525 vs PriorRG 0.511; gains grow with history length |
| TRACE | [2602.02963](https://arxiv.org/abs/2602.02963) | — | ordinal change (worse/stable/better) + grounding; change detection only emerges when both are trained together |
| Longitudinal eval standard | [2601.16753](https://arxiv.org/abs/2601.16753) | — | progression labels for 95,169 MIMIC reports |

**Gap:** the IU-Xray R2Gen split has **no priors**. So:
- our "smaller is better" claim must say **single-study setting**, or a reviewer puts CPVB-RG (82M) next to
  our 600M and asks why we are bigger;
- the introduction should quote CPVB-RG as the strongest small-model result **and** name the difference
  (priors) in the same sentence. That is honest and it strengthens the RL claim: the prior branch is what
  we do not have, the reward is what we do.

---

## 8. Fairness and erasure are unmeasured in our plan

| Paper | Finding |
|---|---|
| [DUCX](https://arxiv.org/html/2603.00777v1) | Equalised-odds gap up to **20.79%** in tool-using CXR agents; subgroup utility gap up to 50% |
| [CAD/WAE](https://arxiv.org/abs/2603.01625) | BERTScore F1 0.78 hides **32–35 erased sex-associated terms**; deterministic decoding gives only 0.3–0.5% unique reports |
| [FRAME](https://arxiv.org/html/2608.25981v2) | Much apparent race/age disparity is sampling noise: median reference explains 41% of the race effect |

**Gap:** one table row and one paragraph. Per-subgroup CheXbert and length by recorded sex and age band,
plus a unique-report share. Cheap, and without it the "safety" framing is one-sided.

---

## 9. The six cheap experiments this round adds

Ordered by value per GPU-hour. The first three need no training.

| # | Experiment | Code | Why |
|---|---|---|---|
| 1 | **Reward-hacking monitor**: training reward, held-out judge, length, entity count, per step | `train_rl` logging | Three papers show a clinical reward silently failing. This is the paper's credibility. |
| 2 | **BoN with two selectors**, N=4/8/16, no training | evaluation only | Answers "is RL better than sampling more?"; perplexity BoN is *worse* than sampling |
| 3 | **Metric swap**: CheXbert out of the headline, QA-style metric in | evaluation only | CheXbert is misaligned with error counts |
| 4 | **Memory probe**: NF4 weights + Liger/Unsloth flags in the same T4 run | `fp16_probe.py` | It decides which decoders fit at all |
| 5 | **DPO and KTO rows** on AI-feedback pairs | reuse `Writer` + pairs from the SFT policy | Turns "RL is better" into "group RL beats preference optimisation" |
| 6 | **Omission-aware labels** | label loader | 11–44% of findings are omitted in text, not negative on the image |

---

## 10. What did not change

The thesis, the seven-objective comparison, the cost curve, the seeing-vs-wording controls, the retention
audit and the firewall. This round changes **how the reward is guarded**, **which metric is the headline**,
**which baselines are missing**, and **what the T4 can actually run**. It does not add a new claim.

## Sources not in the log format

Benchmarks and venue-only items named above without an arXiv ID: MedQPA-Gen (ACL Findings 2026),
RadVLM-GRPO (PMLR 315), CURV (NeurIPS 2025), MoERad (ReXrank), RRG-DPO (MICCAI 2025), APO (CVPR 2026).
One audit worth citing: substituting LLM judges for experts flipped **57.2%** of pointwise categories and
missed 10.2% of clinical errors ([npj Digit Med](https://www.nature.com/articles/s41746-026-03443-2)).
