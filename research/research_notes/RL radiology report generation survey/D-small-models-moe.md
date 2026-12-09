# D. Small LMs/VLMs, mixture-of-experts designs, and routing easy cases to small models (2024–2026)

Scope: picking the decoder/VLM, the MoE design, and the evidence for "small model for routine cases, large model only for hard ones". Searched on 2026-12-07. Every item was opened through at least one of these: arXiv API (abstract and metadata), arXiv HTML (tables), the Hugging Face model API and model cards, Google's official model-card page, the OpenReview API, ACL Anthology, or NeurIPS proceedings. Each entry says which. Numbers are copied from the named table or section. Vendor benchmark numbers are self-reported.

## Entries

### D1 Qwen3.5-small: Qwen3.5: Towards Native Multimodal Agents (model release; 0.8B / 2B / 4B / 9B dense, 35B-A3B MoE)
- **Ref:** Qwen Team, model release (no arXiv technical report found; the card's citation title is used above), 2026 · https://huggingface.co/Qwen/Qwen3.5-4B · no training code (weights Apache-2.0)
- **Verified:** read HF model API metadata for Qwen3.5-0.8B/2B/4B/9B/35B-A3B and Qwen3.6-35B-A3B, plus the full Qwen3.5-4B and Qwen3.6-35B-A3B model cards, on 2026-12-07. An arXiv title search found no Qwen3.5 report.
- **What it does:** A unified vision-language model ("Causal Language Model with Vision Encoder", trained by early fusion on multimodal tokens). The card claims it beats Qwen3-VL. The 4B uses a hybrid layout of 32 layers: 8 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN)). Native context is 262,144 tokens, extensible to about 1.01M. Thinking mode is on by default. Qwen3.6-35B-A3B (HF repo 2026-04-15) keeps the hybrid with MoE: 35B total and 3B active, 256 experts, 8 routed + 1 shared.
- **Key numbers:** From the Qwen3.5-4B card's vision table (self-reported), as Qwen3.5-4B / Qwen3.5-9B / Qwen3-VL-30B-A3B:
  - MMMU 77.6 / 78.4 / 76.0
  - MMMU-Pro 66.3 / 70.1 / 63.0
  - SLAKE 76.1 / 79.0 / 68.8
  - PMC-VQA 55.5 / 57.9 / 51.5
  - MedXpertQA-MM 42.9 / 49.9 / 35.5
  - OCRBench 85.0 / 89.2 / 83.9

  From the card's language table: MMLU-Pro 79.1 (4B) and 82.5 (9B).
- **Size / cost:** HF safetensors totals are 0.87B, 2.27B, 4.66B and 9.65B (dense), and 35.95B for 35B-A3B (3B active per its name; the 3B active figure is confirmed on the Qwen3.6 card). The card sections I read give no training compute.
- **Use in our paper:** Default decoder family. Qwen3.5-0.8B/2B would write routine (normal) reports, 4B would be the main model, and 35B-A3B (or Qwen3.6-35B-A3B) would take escalated cases. This serves the goals of smaller models, the latest architecture (Gated DeltaNet + gated attention) and MoE. NVIDIA has published Qwen3.5-0.8B/4B draft checkpoints for Qwen3.8-27B (HF listing, 2026-11-11), so small family members can also act as drafters for speculative decoding.
- **Caveats:** All numbers are Qwen self-reports and probably in the default thinking mode (not stated per table). Without a technical report, architecture details come only from the card. LoRA/RL tooling support for Gated DeltaNet layers was not checked.

### D2 MedGemma-2: MedGemma 2 (4B "E4B" dense and 26B A4B MoE), successor to the MedGemma Technical Report
- **Ref:** Google Health AI (HAI-DEF), model card (no paper yet), 2026 · card: https://developers.google.com/health-ai-developer-foundations/medgemma/model-card; predecessor paper: Sellergren et al., Nature Medicine 32:3695–3704 (2026), https://arxiv.org/abs/2507.05201 · no code (gated weights: https://huggingface.co/google/medgemma-2-E4B-it, https://huggingface.co/google/medgemma-2-26B-A4B-it)
- **Verified:** On 2026-12-07 I opened Google's official model-card page and read the HF API metadata (licence "health-ai-developer-foundations", gated). I also read the MedGemma TR tables in the arXiv HTML (v4; journal ref from the arXiv record) and the MedGemma 1.5 TR abstract (arXiv:2604.05081) via the arXiv API.
- **What it does:** A medical adaptation of Gemma 4 "with no base architecture modifications". The 4B follows Gemma 4 E4B (text, image and audio input; 128K context). The 26B follows Gemma 4 26B A4B (text and image; 256K context, validated at 128K). The release notes say "Dec 3, 2026: Initial release". Unlike MedGemma 1.5, it does not use a MedSigLIP-derived encoder, and it supports native tool calling. The card reports no CXR report-generation metric.
- **Key numbers:** From the card's "Imaging evaluations" table, as MedGemma 2 4B / MedGemma 1.5 4B / Gemma 4 E4B / MedGemma 2 26B MoE / Gemma 4 26B:
  - MIMIC-CXR macro F1 (top 5): 86.3 / 89.5 / 74.2 / 89.8 / 84.9
  - CheXpert macro F1: 48.8 / 48.2 / 34.9 / 51.2 / 49.3
  - Chest ImaGenome box IoU: 53.7 / 38.0 / 21.5 / 54.2 / 34.1

  From the predecessor TR, on MIMIC-CXR report generation:
  - RadGraph F1 29.5 for MedGemma 4B PT (Table 10; MedVersa 30.0, MAIRA-2 34.6 for findings only), and 30.3 after fine-tuning (Table 13).
  - In a single radiologist's review, 81% of reports led to the same or a better clinical decision (Fig. 4).
  - Reports were judged equal or superior to the original in 68% of normal studies and 49% of abnormal studies (text).
- **Size / cost:** The 4B has about 4.5B effective and about 8B total parameters including per-layer embeddings (HF: 7.996B). The 26B MoE has 25.2B total and 3.8B active. The card gives no training compute.
- **Use in our paper:** The medical-domain counterpart of D1, with a built-in small/large pair: E4B for routine normal studies, 26B-A4B MoE for escalated ones. It is also the strongest published small-model CXR baseline. The predecessor's 68% (normal) vs 49% (abnormal) split is direct evidence that normal CXRs are the "easy" stratum.
- **Caveats:** Licensed under the HAI-DEF Terms of Use (gated), not Apache-2.0. I did not read the terms, so check them before publishing fine-tuned weights. The release is 4 days old and self-reported, and MedGemma 1.5 4B still beats it on MIMIC-CXR classification (89.5 vs 86.3).

### D3 Gemma-4: Gemma 4 Technical Report
- **Ref:** Gemma Team (Google DeepMind), preprint, 2026 · https://arxiv.org/abs/2607.02770 · no training code (weights Apache-2.0, e.g. https://huggingface.co/google/gemma-4-E4B-it)
- **Verified:** read the arXiv API abstract (submitted 2026-07-02, v2) and the HF model card for google/gemma-4-E4B-it on 2026-12-07. I read only the abstract, not the report body.
- **What it does:** An open-weight, natively multimodal family with dense and MoE models from 2.3B to 31B: E2B, E4B, 12B, 26B A4B and 31B. The small "E" models use Per-Layer Embeddings, so their effective parameter count is far below their total. The 12B is encoder-free ("unified"): raw image patches and audio go straight into the decoder through linear layers. Attention interleaves local sliding-window and global layers, the last layer always global, and a thinking mode is included.
- **Key numbers:** From the model-card benchmark table, MMMU Pro:
  - E2B 44.2%, E4B 52.6%, 12B 69.1%, 26B A4B 73.8%, 31B 76.9% (Gemma 3 27B: 49.7%)
  - MMLU Pro: 60.0 / 69.4 / 77.2 / 82.6 / 85.2% in the same order.
- **Size / cost:** From the card:
  - E2B: 2.3B effective (5.1B with embeddings); E4B: 4.5B effective (8B).
  - 12B: 11.95B; 26B A4B: 25.2B total / 3.8B active; 31B: 30.7B.
  - Vision encoder about 150M (E2B/E4B) or about 550M (26B/31B).
  - Context 128K (small models) or 256K (medium). I did not read training compute.
- **Use in our paper:** An Apache-2.0 route to the same architecture as MedGemma 2: if the HAI-DEF terms are a problem, LoRA-tune Gemma 4 E2B/E4B on our CXR data. The encoder-free 12B is an interesting ablation, since the whole model tunes in one pass.
- **Caveats:** Benchmarks are self-reported. The E-models' 8B total includes large embedding tables, so memory behaves like an 8B model unless those tables are offloaded (offloading not checked).

### D4 FrugalGPT: FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance
- **Ref:** Chen et al., TMLR (OpenReview record "Accepted by TMLR"; year not confirmed), arXiv 2023 · https://arxiv.org/abs/2305.05176 (OpenReview: https://openreview.net/forum?id=cSimKw5p6R) · code not checked
- **Verified:** read the arXiv API abstract and the OpenReview API record on 2026-12-07.
- **What it does:** Shows that LLM API fees differ by two orders of magnitude. It outlines three ways to cut cost: prompt adaptation, LLM approximation and LLM cascades. FrugalGPT is a cascade that learns which combination of LLMs to use for each query, so cheap models answer what they can. It is the direct origin of the "try small first, escalate if unsure" pattern.
- **Key numbers:** Abstract: it matches the best single LLM (GPT-4) at up to 98% lower cost, or beats GPT-4's accuracy by 4% at the same cost.
- **Size / cost:** n/a (commercial API models).
- **Use in our paper:** The template for our pipeline. The small CXR reporter goes first; its report is accepted if the decision module (conformal, covered by another researcher) is confident; otherwise the case goes to the large model. Report cost against clinical quality as a curve.
- **Caveats:** Evaluated on 2023 text tasks through commercial APIs, not long-form image-grounded reports. The 98% figure is a best case.

### D5 RouteLLM: RouteLLM: Learning to Route LLMs with Preference Data
- **Ref:** Ong et al., ICLR 2025 (poster; OpenReview title "…from Preference Data"), 2025 · https://arxiv.org/abs/2406.18665 (OpenReview: https://openreview.net/forum?id=8sSqNntaMr) · https://github.com/lm-sys/RouteLLM (Apache-2.0)
- **Verified:** read the arXiv API abstract, the OpenReview API record ("ICLR 2025 Poster") and the GitHub README on 2026-12-07.
- **What it does:** Trains routers that pick a strong or a weak LLM before generation, using human preference data plus augmentation. The repo ships matrix factorization (recommended), similarity-weighted Elo ranking, BERT-classifier, causal-LLM-classifier and random routers. Per the abstract, routers keep working when the strong/weak pair is swapped at test time.
- **Key numbers:**
  - Abstract: cost cut "by over 2 times in certain cases" without loss of quality.
  - README: "reduce costs by up to 85%" while keeping 95% of GPT-4's performance on MT Bench.
  - README: ">40% cheaper" than commercial routing offerings at the same performance.
- **Size / cost:** n/a (router sizes not checked).
- **Use in our paper:** A pre-generation alternative to D4: a cheap router on image features decides small vs large before any text is generated, which saves the small-model pass on obviously abnormal studies. Compare cascade (D4), router (D5) and combined cascade routing (Dekoninck et al., below).
- **Caveats:** Evaluated on general chat/QA benchmarks. CXR preference labels don't exist, so we would have to build them from metric or radiologist comparisons.

### D6 DeepSeekMoE: DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models
- **Ref:** Dai et al., ACL 2024 (long), 2024 · https://arxiv.org/abs/2401.06066 (ACL Anthology: https://aclanthology.org/2024.acl-long.70/) · code not checked
- **Verified:** read the arXiv API abstract and confirmed the ACL Anthology page title on 2026-12-07. The companion paper, Wang et al., "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts" (preprint 2024, https://arxiv.org/abs/2408.15664), was checked through its arXiv API abstract.
- **What it does:** Changes top-K MoE in two ways. Fine-grained segmentation splits N experts into mN smaller ones and activates mK. Shared-expert isolation keeps K_s experts always on to hold common knowledge, which cuts redundancy in the routed experts. The companion "Loss-Free Balancing" adds a per-expert bias to the routing scores, updated from each expert's recent load. This balances load without the interference gradients of an auxiliary loss, and was validated at up to 3B parameters and 200B tokens. The brief attributes this to DeepSeek-V3 (arXiv:2412.19437); I confirmed the V3 report exists but did not read it.
- **Key numbers:** Abstract:
  - DeepSeekMoE 2B ≈ GShard 2.9B, which has 1.5× the expert parameters and compute.
  - 16B ≈ LLaMA2 7B at about 40% of the computation.
  - 145B ≈ DeepSeek 67B at 28.5% (maybe 18.2%) of the computation.
- **Size / cost:** 2B, 16B and 145B total (abstract).
- **Use in our paper:** We inherit this design rather than build it. The escalation models already use fine-grained routed experts plus a shared expert (Qwen3.6/Qwen4 cards: 256 experts, 8 routed + 1 shared). If we add MoE to the small decoder for retention, use a shared expert for common normal-report language and routed experts for findings, with loss-free balancing.
- **Caveats:** Evidence comes from text-LM pretraining; benefits at our fine-tuning scale are untested. Many small experts also complicate LoRA placement.

### D7 Med-MoE: Med-MoE: Mixture of Domain-Specific Experts for Lightweight Medical Vision-Language Models
- **Ref:** Jiang et al., EMNLP 2024 (repo tag "[EMNLP'24]"; main vs Findings not confirmed), 2024 · https://arxiv.org/abs/2404.10237 · https://github.com/jiangsongtao/Med-MoE (Apache-2.0)
- **Verified:** read the arXiv API abstract, the arXiv HTML v3 tables and the GitHub README on 2026-12-07. I did not find an ACL Anthology entry because the Semantic Scholar API was rate-limited.
- **What it does:** Trains in three stages: multimodal medical alignment, instruction tuning with a trainable router over input modalities, then domain-specific MoE tuning. Each of its 16 MoE layers has 4 domain experts with top-2 routing (Table 13), plus an always-on "meta expert" for global information (Sec. 2.3). Tasks are Med-VQA and image classification.
- **Key numbers:** Table 1 (open / closed accuracy), Med-MoE (Phi2, 3.6B active) vs LLaVA-Med (Vicuna-7B):
  - VQA-RAD 58.55 / 82.72 vs 64.39 / 81.98
  - SLAKE 85.06 / 85.58 vs 84.71 / 83.17
  - PathVQA 34.74 / 91.98 vs 38.87 / 91.65
  - The StableLM variant (2.0B active) scores 83.16 / 83.41 on SLAKE.
- **Size / cost:**
  - StableLM-4×1.6B: 2.9B total / 2.0B active. Phi2-4×2.7B: 5.3B total / 3.6B active (Table 13).
  - Trained on 8× RTX 3090 24 GB in bf16 with DeepSpeed ZeRO-2 (Table 11).
  - Training memory: 23 GB (Phi2) or 12.5 GB (StableLM) (Table 8).
- **Use in our paper:** Shows that a medical MoE VLM with 2–4B active parameters trains on 24 GB-class GPUs, and that an always-on expert (the shared-expert idea from D6) helps. It is a template if we upcycle a small dense decoder into a few domain experts, e.g. normal vs abnormal findings.
- **Caveats:** It does VQA and classification only, with no report generation. It trails the 7B LLaVA-Med on open-ended VQA-RAD and uses old bases (Phi-2, StableLM 1.6B).

### D8 Gated-Attention: Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free
- **Ref:** Qiu et al., NeurIPS 2025 (Main Conference), 2025 · https://arxiv.org/abs/2505.06708 (proceedings: https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html) · https://github.com/qiuzh20/gated_attention
- **Verified:** read the arXiv API abstract and the arXiv HTML tables, and confirmed the NeurIPS 2025 proceedings page title, on 2026-12-07. The Best Paper award claim comes only from the authors' repo and secondary write-ups; I did not check it on neurips.cc.
- **What it does:** Compares 30 gating variants on 15B MoE and 1.7B dense models trained on up to 3.5T tokens. A head-specific sigmoid gate after scaled dot-product attention consistently helps, makes training more stable and tolerates larger learning rates. The authors attribute this to extra non-linearity and query-dependent sparse gating, which also removes the "attention sink". This is the full-attention layer of the Qwen3.5/3.6 hybrid (D1), alongside Gated DeltaNet (Yang et al., ICLR 2025, https://arxiv.org/abs/2412.06464; ICLR camera-ready per its arXiv comment).
- **Key numbers:**
  - Table 1 (15A2B MoE, 400B tokens), baseline → elementwise gate (+201M params): PPL 6.026 → 5.761, MMLU 58.79 → 60.82, GSM8k 52.92 → 55.27. The headwise gate (+1.6M params) reaches PPL 5.792 and MMLU 60.05.
  - Table 4: attention on the first token 0.467 → 0.048; massive activations 1053 → 94.
  - Table 5 (RULER with YaRN): 64k 37.51 → 66.60; 128k 31.65 → 58.82.
- **Size / cost:** Ablations used 1.7B dense and 15B-total (2B-active) MoE models, trained on up to 3.5T tokens.
- **Use in our paper:** The architectural rationale for picking a hybrid Gated DeltaNet + gated-attention decoder (D1) as the "latest architecture". A constant-size DeltaNet state plus a few gated full-attention layers suits long prompts such as prior studies and multiple views. The stability gain may help RL fine-tuning (my inference).
- **Caveats:** The evidence is from text pretraining; nothing here covers medical VLM fine-tuning or RL.

### D9 SLM-agents: Small Language Models are the Future of Agentic AI
- **Ref:** Belcak et al. (NVIDIA Research), preprint (position paper), 2025 · https://arxiv.org/abs/2506.02153 · no code (correspondence page: https://research.nvidia.com/labs/lpr/slm-agents)
- **Verified:** read the arXiv API abstract and the arXiv HTML v3 (Sec. 2.1, 3.1, 3.2 and App. B) on 2026-12-07.
- **What it does:** Argues that small LMs are capable enough, better suited and cheaper for the narrow, repetitive calls that make up agentic systems. It recommends mixed systems (small model by default, large model when open conversation is needed) and gives an algorithm for converting LLM agents to small models. It defines an SLM by function (fits a consumer device, low latency) and counts "most models below 10bn parameters" as SLMs (Sec. 2.1).
- **Key numbers:**
  - Sec. 3.2: serving a 7B SLM is "10–30× cheaper (in latency, energy consumption, and FLOPs) than a 70–175bn LLM".
  - App. B: the estimated share of LLM queries that specialized SLMs could handle is about 60% for MetaGPT, 40% for Open Operator and 70% for Cradle.
- **Size / cost:** n/a.
- **Use in our paper:** Framing and citation for giving formulaic sub-tasks to small models. Examples: the normal-report template, view and device statements, and wording the next-step advice.
- **Caveats:** It is a position paper. The replaceable-query shares are the authors' estimates, not measured outcomes, and the cost ratio is a general claim.

## Candidate decoders

| Candidate (HF repo date) | Total / active params | Vision | Licence | Fits 24 GB for LoRA training? (est.) |
|---|---|---|---|---|
| **Qwen3.5-0.8B / 2B / 4B** (Feb 2026) | 0.87 / 2.27 / 4.66B dense | Yes (early fusion) | Apache-2.0 | Yes, bf16 LoRA |
| Qwen3.5-9B (Feb 2026) | 9.65B dense | Yes | Apache-2.0 | QLoRA only (bf16 weights ≈19 GB) |
| Qwen3.5-35B-A3B / Qwen3.6-35B-A3B (Feb / Apr 2026) | 35.95B / 3B | Yes | Apache-2.0 | No in bf16 (≈72 GB); 4-bit ≈20 GB, so QLoRA borderline; 4-bit inference OK |
| Qwen4-35B-A3B (3 Dec 2026) | 35B / 3B, plus 20B n-gram embeddings and 2B MTP (56.8B stored) | Yes | Apache-2.0 | No |
| Qwen3-VL-2B / 4B / 8B (Oct 2025) | 2.13 / 4.44 / 8.77B | Yes | Apache-2.0 | Yes (8B tight in bf16) |
| Qwen3-VL-30B-A3B (Sep 2025) | 31.07B / A3B† | Yes | Apache-2.0 | QLoRA borderline |
| **MedGemma 2 4B (E4B)** / 26B A4B (3 Dec 2026) | 8.0B (4.5B eff.) / 25.2B, 3.8B active | Yes | HAI-DEF Terms (gated) | 4B yes; 26B QLoRA borderline |
| MedGemma 1.5 4B (Jan 2026) | 4.3B | Yes | HAI-DEF Terms (gated) | Yes |
| Gemma 4 E2B / E4B (Mar 2026) | 5.1B (2.3B eff.) / 8.0B (4.5B eff.) | Yes (+audio) | Apache-2.0 | Yes |
| Gemma 4 26B A4B (2026) | 25.2B / 3.8B | Yes | Apache-2.0 | QLoRA borderline |
| Gemma 3n E4B (Jun 2025) | 7.85B | Yes | Gemma terms (gated) | Yes |
| InternVL3.5-4B / 8B (Aug 2025) | 4.73 / 8.53B | Yes | Apache-2.0 | Yes |
| InternVL3.5-30B-A3B (Aug 2025) | 30.85B / A3B† | Yes | Apache-2.0 | QLoRA borderline |
| Kimi-VL-A3B (Apr 2025; Thinking-2506) | 16.41B / 2.8B | Yes | MIT | QLoRA yes (4-bit ≈9 GB); bf16 no |
| DeepSeek-VL2-Tiny / Small (Dec 2024) | 3.37B / 1.0B; 16.15B / 2.8B | Yes | DeepSeek licence | Tiny yes; Small QLoRA |
| SmolVLM2-2.2B (Feb 2025) | 2.25B | Yes | Apache-2.0 | Yes |
| Phi-4-multimodal (Feb 2025) | 5.57B | Yes (+speech) | MIT | Yes |
| LFM2-VL-1.6B / LFM2.5-VL-3B / LFM3-VL-2B (Aug 2025 / Aug 2026 / Oct 2026) | 1.59 / 3.12 / 1.92B | Yes | LFM Open License v1.0 | Yes |
| MiniCPM-V-4.7-1B / 35B-A3B (Oct 2026) | 1.55B; 35.21B / A3B† | Yes | Apache-2.0 (HF tag) | 1B yes; 35B QLoRA borderline |
| Molmo3-4B / 8B (Nov–Dec 2026) | 4.88 / 8.70B (Qwen3-4B / Qwen3-8B bases) | Yes | Apache-2.0 | Yes |
| Granite-Vision-5.0-4B (Oct 2026) | 4.00B | Yes | Apache-2.0 | Yes |

How to read the table:
- **Params** are HF safetensors totals from the HF API on 2026-12-07. Active counts come from the cards or abstracts. † means the active count is taken from the model name only.
- **Licences** are the HF card `license` field; Gemma 4's Apache-2.0 is also confirmed in its card text.
- **"Fits"** is my weights-only estimate, not a measurement:
  - bf16 ≈ 2 bytes per parameter; 4-bit ≈ 0.5–0.6 bytes per parameter.
  - LoRA states are small, but image tokens and sequence length add activation memory.
  - "Borderline" means the 4-bit weights alone are about 14 GB or more.
- **Scaling:** the 25–36B MoE escalation models need about 2×48 GB (QLoRA) or more than 80 GB (bf16 LoRA) to fine-tune. On 24 GB, run them frozen in 4-bit.
- **Not checked:** benchmarks for the July–December 2026 rows (MiniCPM-V-4.7, Molmo3, Granite-Vision-5.0, LFM3-VL, LFM2.5-VL). Only their metadata was verified.

## Checked, not kept
- Qwen3-VL Technical Report (Bai et al., preprint 2025, https://arxiv.org/abs/2511.21631): superseded. The Qwen3.5-4B card reports higher MMMU than Qwen3-VL-30B-A3B (77.6 vs 76.0). Keep it as a fallback with mature tooling.
- Qwen4-35B-A3B (HF card, 2026-12-03, https://huggingface.co/Qwen/Qwen4-35B-A3B): the newest Qwen. It uses a Gated DeltaNet + Qwen Sparse Attention hybrid with 256 experts (8 routed + 1 shared) and native 1,048,576-token context. It stores 56.8B parameters including 20B of n-gram embeddings, has no small dense sizes yet, and is 4 days old.
- On the Design of Qwen3.8-Next Architecture (Qiu et al., preprint 2026, https://arxiv.org/abs/2608.30320): a design study for a 125B MoE with 6B active parameters plus 51B of off-accelerator n-gram tables, at about 1/9 the training FLOPs of the 397B-A17B predecessor (abstract). The scale is far above ours, so cite it only as architecture lineage.
- Gemma 3 TR (https://arxiv.org/abs/2503.19786) and Gemma 3n: superseded by Gemma 4 (Apache-2.0), and Gemma 3n uses the Gemma terms (gated).
- MedGemma 1.5 TR (preprint 2026, https://arxiv.org/abs/2604.05081): +35% IoU for CXR anatomical localization vs MedGemma 1 (abstract). Superseded by MedGemma 2 for generation, but still best on MIMIC-CXR classification (89.5).
- OLMoE (Muennighoff et al., https://arxiv.org/abs/2409.02060; venue not confirmed): a fully open 7B MoE with 1B active, but text-only.
- MoE-LLaVA (Lin et al., https://arxiv.org/abs/2401.15947; venue not confirmed): MoE-tuning for vision-language models. Med-MoE (D7) is its medical counterpart, and native MoE VLMs (Qwen3.5-35B-A3B, Gemma 4 26B A4B) make upcycling unnecessary.
- DeepSeek-VL2 (https://arxiv.org/abs/2412.10302), Kimi-VL (https://arxiv.org/abs/2504.07491) and InternVL3.5 (https://arxiv.org/abs/2508.18265): earlier MoE or small VLMs, kept in the table only. DeepSeek-VL2 has 1.0/2.8/4.5B active. Kimi-VL activates 2.8B in its decoder. InternVL3.5 reports +16.0% reasoning and a 4.05× speed-up over InternVL3.
- SmolVLM (Marafioti et al., https://arxiv.org/abs/2504.05299): its 256M model uses under 1 GB of GPU memory at inference (abstract). A possible ultra-light ablation; table only.
- Phi-4-Mini / Phi-4-multimodal (https://arxiv.org/abs/2503.01743): 5.6B, MIT licence. Its Mixture-of-LoRAs belongs to the PEFT researcher's scope.
- LFM2 TR (https://arxiv.org/abs/2511.23404), LFM2.5-VL and LFM3-VL: on-device models under a custom LFM licence; table only.
- Nemotron 3.5 Super and Lightning (NVIDIA, preprint 2026, https://arxiv.org/abs/2610.38095), Nemotron-H (https://arxiv.org/abs/2504.03624), Nemotron Nano 2 (https://arxiv.org/abs/2508.14444) and Kimi Linear (https://arxiv.org/abs/2510.26692): hybrid Mamba or linear-attention models. They are either text-only (Lightning: 30B, 3B active) or too large (Super: 120B, 12B active).
- Hybrid LLM (Ding et al., ICLR 2024, https://arxiv.org/abs/2404.14618): an earlier small/large router with quality tunable at test time. For our use, RouteLLM supersedes it.
- A Unified Approach to Routing and Cascading for LLMs (Dekoninck et al., https://arxiv.org/abs/2410.10347; venue not confirmed): "cascade routing consistently outperforms the individual approaches by a large margin" (abstract). This is the method for combining D4 and D5, not a separate entry.
- Smart Model Routing for Order-of-Magnitude LLM Cost Reduction (Elbakoury et al., preprint 2026, https://arxiv.org/abs/2611.15911): derives a threshold policy and a cascade break-even condition. Its order-of-magnitude saving comes from a worked example under assumed prices; it puts published systems at about 2× savings up to frontier accuracy at 1/5 the cost.
- Scout Before You Route (Milios et al., preprint 2026, https://arxiv.org/abs/2611.09028): a small frozen LLM's prefill predicts success and output length, saving 9–33% at matched accuracy, with savings plateauing at about a 2B scout. Text tasks only.
- Three Types of Cost-Aware LLM Routing (Lai et al., preprint 2026, https://arxiv.org/abs/2612.07500): splits routing into marginal-, individual- and aggregate-cost types. Useful for choosing which cost objective we report.
- Compositional Conformal Risk Control for Multi-Stage LLM Cascades (preprint 2026, https://arxiv.org/abs/2611.11114): a conformal-prediction cascade, which is out of scope. Passed to the conformal researcher.
- Speculative decoding is lossless, so it is complementary to routing rather than a substitute, and none of these became entries:
  - Leviathan et al. (ICML 2023 Oral, https://arxiv.org/abs/2211.17192): 2–3× on T5-XXL with identical outputs.
  - EAGLE-3 (https://arxiv.org/abs/2503.01840; venue not confirmed): up to 6.5×.
  - MMFlash (preprint 2026, https://arxiv.org/abs/2611.18482): up to 3.58× lossless on VLMs; draft acceptance falls from 46% to 22% for the most visually dependent tokens.
  - LinearSpec (preprint 2026, https://arxiv.org/abs/2612.02985): on Qwen3.5-4B with 128K-token page-image documents, 17% faster than DFlash and 9% faster than DSpark (which it describes as "DFlash's backbone with a sequential head").
- CoPre-MoE (preprint 2026, https://arxiv.org/abs/2611.18417): shared-and-private experts for multimodal continual instruction tuning (retention). It belongs to the adapter/PEFT scope.
- HarMoE (preprint 2026, https://arxiv.org/abs/2608.02252): MoE for multi-source CXR pretraining, which is vision-encoder scope.

## Takeaways for the design
- **Decoder pick:** Use the Qwen3.5 family (Apache-2.0, Gated DeltaNet + gated-attention hybrid). Take 0.8B/2B for routine studies, 4B as the main model, and 35B-A3B or Qwen3.6-35B-A3B for escalation. On its own card, Qwen3.5-4B beats Qwen3-VL-30B-A3B on SLAKE (76.1 vs 68.8) and MedXpertQA-MM (42.9 vs 35.5) (D1). Run MedGemma 2 (E4B + 26B-A4B MoE) as the medical-domain comparison; it has the same small/large pattern but a gated HAI-DEF licence (D2, D3).
- **Single 24 GB GPU:** bf16 LoRA works for dense models up to about 8B (Qwen3.5-4B, Gemma 4 E4B, MedGemma 2 4B), and QLoRA for 9B. The 25–36B MoE escalation models are 4-bit inference on 24 GB; fine-tuning them needs 2×48 GB or more. Qwen4-35B-A3B (56.8B stored) does not fit. These are estimates, not measurements.
- **The "normal is easy" premise has direct evidence:** MedGemma's generated reports were equal or better than the original in 68% of normal vs 49% of abnormal studies (D2). Text-domain routing results are large but best-case:
  - FrugalGPT: up to 98% lower cost at GPT-4 parity (D4).
  - RouteLLM: up to 85% lower cost at 95% of GPT-4 quality on MT Bench (D5).
  - A 2026 synthesis places published systems at about 2× to 5× savings (2611.15911).

  Savings scale with the share of normal studies times the small-to-large cost ratio. Quality risk concentrates in abnormal studies wrongly accepted as normal, so the decision module must control that error.
- **MoE:** Inherit DeepSeekMoE-style fine-grained routed experts plus a shared expert through the escalation model (Qwen3.6: 256 experts, 8 routed + 1 shared; Gemma 4 26B A4B: 3.8B active) rather than training MoE from scratch. Add MoE to the small model only if retention requires it: follow Med-MoE (4 experts, top-2, always-on meta expert, trained on 3090 24 GB GPUs) with loss-free balancing (D6, D7).
- **Speculative decoding** is a free, lossless 2–3.6× speed-up for escalated cases, with the small family model as drafter. Hybrid-VLM-specific drafters already exist for Qwen3.5 (LinearSpec, DSpark), but VLM acceptance drops on visually dependent tokens (MMFlash). It reduces latency, not the risk of a wrong report.

## Gaps
- MedGemma 2 has no technical report, its card gives no CXR report-generation metric, and I did not read the HAI-DEF terms. Qwen3.5 has no arXiv report, so its architecture and benchmarks come from cards only.
- I found no routing or cascade study on medical image report generation; all cost and quality evidence above is from text QA or chat, plus MedGemma's normal/abnormal split. I also found no independent head-to-head of the July–December 2026 small VLMs, so cross-vendor numbers (e.g., Qwen3.5-4B MMMU-Pro 66.3 vs Gemma 4 E4B 52.6%) use different harnesses and are indicative only.
- Venues not confirmed: Med-MoE (main vs Findings), OLMoE, MoE-LLaVA, EAGLE-3, Dekoninck et al., and the year of FrugalGPT's TMLR acceptance. Semantic Scholar was rate-limited and DBLP returned no data.
