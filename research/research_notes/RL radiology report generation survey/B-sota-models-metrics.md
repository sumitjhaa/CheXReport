# B: Current best chest X-ray report generators, small medical VLMs, leaderboards and clinical metrics (2024–2026)

All pages listed below were opened on 2026-12-07. Numbers are copied from the source named next to them. **Comparisons across papers are rarely like-for-like:** test-set size, report section (findings, or findings + impression = F+I), image inputs and metric implementation all differ. ReXrank's "BLEU" column is **BLEU-2**, not BLEU-4.

---

## Paper log

### B1 ReXrank: ReXrank: A Public Leaderboard for AI-Powered Radiology Report Generation
- **Ref:** Zhang (Xiaoman) et al., preprint, 2024 (v2 revised 12 Aug 2026) · https://arxiv.org/abs/2411.15122 · leaderboard https://rexrank.ai/ (no code link seen)
- **Verified:** Opened the arXiv abstract, the arXiv HTML (v2) and the live leaderboard page (4 fetches), 2026-12-07.
- **What it does:** A public leaderboard for chest X-ray report generation, and since V2.0 for VQA as well. It scores models on a private 10,000-study ReXGradient test set and on MIMIC-CXR, IU-Xray and CheXpert Plus, separately for findings-only and F+I output. Tables are ranked by 1/RadCliQ-v1 ([paper HTML](https://arxiv.org/html/2411.15122)).
- **Key numbers:** Test sets ([paper HTML](https://arxiv.org/html/2411.15122)): ReXGradient 10,000 studies, 7,004 patients, 67 sites; MIMIC-CXR official test split, 2,347 studies; IU-Xray R2Gen split, 590 studies; CheXpert Plus validation set, 200 studies. Best on MIMIC-CXR findings, from the live site ([rexrank.ai](https://rexrank.ai/)): 1/RadCliQ-v1 = 1.394, RadGraph = 0.316 and RaTEScore = 0.619, all Deepwise-RG; GREEN = 0.388 (CARE-X); CRIMSON = 0.299 (XONE). Best on ReXGradient 1/RadCliQ-v1 = 2.021 (Deepwise-RG); best on IU-Xray 1/RadCliQ-v1 = 3.907 (UniRG-CXR).
- **Size / cost:** n/a (benchmark).
- **Use in our paper:** Adopt its four test sets, both section settings and its metric columns as the main protocol, and submit the model to get a score on the private ReXGradient test. This makes our numbers comparable with every 2024–2026 leader. Serves evaluation for all goals.
- **Caveats:** The site's "Rank" column is an entry index, not a score order, and the page text does not say which block is findings and which is F+I. I infer that the first block is findings because MAIRA-2, a findings-only model, appears only there. Leaderboard runs can use different inputs from the original papers (MAIRA-2 scores far lower here than in its own paper, see B7).

### B2 UniRG-CXR: Scaling medical imaging report generation with multimodal reinforcement learning
- **Ref:** Liu (Qianchu) et al., preprint, 2026 (v1 23 Jan, v2 29 Jul 2026) · https://arxiv.org/abs/2601.17151 · weights https://huggingface.co/microsoft/UniRG-CXR (Apache-2.0; no training code stated)
- **Verified:** Opened the arXiv abstract, the arXiv HTML and the HF model card; read its rows on rexrank.ai; 2026-12-07.
- **What it does:** SFT, then RL on Qwen3-VL-8B-Instruct, optimising report metrics directly. RL step 1 uses a RadCliQ-style composite reward: BERTScore 0.370 + SembScore 0.253 + RadGraph-F1 0.377. Step 2 adds a CheXprompt error reward, 1/(errors + 1), with weight 0.5 and a KL penalty of 0.03. Trained on MIMIC-CXR, CheXpert Plus, ReXGradient-160K and IU X-ray ([arXiv HTML](https://arxiv.org/html/2601.17151)).
- **Key numbers:** ReXrank, MIMIC-CXR official test (2,347 studies), findings block ([rexrank.ai](https://rexrank.ai/)): 1/RadCliQ-v1 = 1.18, BLEU-2 = 0.259, BERTScore = 0.47, SembScore = 0.495, RadGraph = 0.268, RaTEScore = 0.602, GREEN = 0.36, CRIMSON = 0.181. IU-Xray (R2Gen split, 590 studies): 1/RadCliQ-v1 = 3.907, BLEU-2 = 0.368, RadGraph = 0.396. ReXGradient: 1/RadCliQ-v1 = 1.509. The paper itself says it beats the previous best by more than 50% on 1/RadCliQ-v1 on the ReXGradient and IU test sets; it gives these results only as bar charts (Figs 1–2).
- **Size / cost:** 9B, BF16 (model card), base Qwen3-VL-8B-Instruct. SFT: learning rate 5e-5, batch 256, 3 epochs. RL: learning rate 5e-6, batch 256, 16 rollouts per query. GPU hours not reported.
- **Use in our paper:** The strongest open-weight baseline near the 8B ceiling. It is also direct evidence that a cheap composite of encoder metrics (the RadCliQ-v1 parts) works as an RL reward. Serves reward design and the "beat the leader" comparison.
- **Caveats:** It trains on IU X-ray, so its IU-Xray score is in-domain. Its CheXprompt reward needs a large LLM judge: GPT-4 was used for evaluation, and the training-time judge is not named.

### B3 CARE-X: CARE-X: Towards Clinically Useful Radiology VLMs with Auxiliary Supervision, Reward-Aligned Learning, and Tool-Augmented Measurement
- **Ref:** Porya et al., ML4H 2026 (PMLR 340:1537–1580), 2026 · https://proceedings.mlr.press/v340/porya26a.html · no code or weights stated
- **Verified:** Opened the PMLR page and the [Microsoft Research blog](https://www.microsoft.com/en-us/research/blog/introducing-care-x-towards-clinically-useful-radiology-vlms-with-auxiliary-supervision-reward-aligned-learning-and-tool-augmented-measurement/) (11 Aug 2026); read its rows on rexrank.ai; 2026-12-07.
- **What it does:** A chest X-ray VLM whose language model is co-trained with auxiliary heads: a focal-loss classification head and a composite-loss grounding head. RL then uses DAPO with task-specific rewards for reports, VQA and grounding ([PMLR](https://proceedings.mlr.press/v340/porya26a.html)). The blog says CRIMSON was a held-out metric, never used as a training signal.
- **Key numbers:** ReXrank, MIMIC-CXR findings block ([rexrank.ai](https://rexrank.ai/)): CRIMSON = 0.225, 1/RadCliQ-v1 = 1.213, BLEU-2 = 0.267, RadGraph = 0.283, RaTEScore = 0.607, GREEN = 0.388 (the best GREEN on MIMIC findings). ReXGradient: 1/RadCliQ-v1 = 1.635, CRIMSON = 0.438. IU-Xray: 1/RadCliQ-v1 = 1.976. ReXVQA accuracy: 94.0% per the PMLR abstract, but 0.9083 in the ReXrank site table.
- **Size / cost:** SigLIP2-so400M + Phi-4-mini-instruct (3.8B) + adapter (blog). About 4.2B in total by my sum; the source gives no total. Compute not stated.
- **Use in our paper:** The best evidence that a model of about 4B with auxiliary classifier heads plus RL can beat 7–9B models. Its per-finding heads with tunable thresholds are the natural input for our conformal decision module and the "small models for sub-tasks" goal.
- **Caveats:** No weights or code, and the report rewards are not named publicly. The blog claims the highest CRIMSON on every dataset, but the December 2026 site shows XONE (0.299) and Deepwise-RG (0.260) above CARE-X (0.225) on MIMIC findings; those entries were probably added later.

### B4 CheXOne: A Reasoning-Enabled Vision-Language Foundation Model for Chest X-ray Interpretation
- **Ref:** first author UNVERIFIED (the arXiv page was not opened), preprint, 2026 · arXiv 2604.00493 (https://arxiv.org/abs/2604.00493) · code https://github.com/YBZh/CheXOne-R1 · weights https://huggingface.co/StanfordAIMI/CheXOne (link from the README; not opened)
- **Verified:** Opened the official GitHub README. The ReXrank entry "CheXOne-R1 (Stanford)" links to that repo. 2026-12-07.
- **What it does:** Qwen2.5-VL-3B-Instruct trained first with instruction tuning (CheXinstruct-v2, CheXReason), then with GRPO, after filtering out low-variance samples using 8 stochastic runs per candidate. It covers VQA, report generation and grounding, with a reasoning mode and an instruct mode ([README](https://github.com/YBZh/CheXOne-R1)).
- **Key numbers:** ReXrank, MIMIC-CXR findings block ([rexrank.ai](https://rexrank.ai/)): 1/RadCliQ-v1 = 1.023, BLEU-2 = 0.215, RadGraph = 0.234, RaTEScore = 0.519, GREEN = 0.314, CRIMSON = 0.080. IU-Xray: 1/RadCliQ-v1 = 1.515. ReXGradient: 1.056. ReXVQA overall accuracy = 0.8803.
- **Size / cost:** About 3B (Qwen2.5-VL-3B base; the README gives no count). Compute not stated. Apache-2.0 for the framework; the weights follow the licences of their sources.
- **Use in our paper:** The best open model at 3B or below. It is a candidate starting checkpoint or baseline that fits LoRA-GRPO on one 24 GB GPU. Serves the smaller-model and PEFT-RL goals.
- **Caveats:** The README does not state the reward. Its low CRIMSON score (0.080) despite a good 1/RadCliQ-v1 suggests the gains are partly specific to that metric. That the "CheXOne-R1" leaderboard entry is CheXOne in reasoning mode is my inference.

### B5 CXRMate-RRG24: e-Health CSIRO at RRG24: Entropy-Augmented Self-Critical Sequence Training for Radiology Report Generation
- **Ref:** first author UNVERIFIED (the paper is named on the card but was not opened), BioNLP @ ACL 2024 shared task, 2024 · paper: arXiv 2408.03500 (title matched via the arXiv API on 2026-12-08) · model card https://huggingface.co/aehrc/cxrmate-rrg24 · related paper linked from the card: arXiv 2406.13181 ("The Impact of Auxiliary Patient Data on Automated Chest X-Ray Report Generation and How to Incorporate It", CXRMate-ED; not opened)
- **Verified:** Opened the HF model card and read its rows on rexrank.ai, 2026-12-07.
- **What it does:** A 0.2B vision encoder–decoder trained with Entropy-Augmented Self-Critical Sequence Training (EAST): SCST plus an entropy regulariser, with RadGraph as the reward. It writes findings and impression, with special tokens for missing sections ([card](https://huggingface.co/aehrc/cxrmate-rrg24)).
- **Key numbers:** ReXrank, MIMIC-CXR findings block ([rexrank.ai](https://rexrank.ai/)): 1/RadCliQ-v1 = 0.887, BLEU-2 = 0.198, BERTScore = 0.38, SembScore = 0.424, RadGraph = 0.22, RaTEScore = 0.521, GREEN = 0.338, CRIMSON = 0.153. Its sibling CXRMate-ED: 0.887 / 0.209 / 0.394 / 0.396 / 0.223 / 0.531 / 0.327 / 0.102 in the same column order.
- **Size / cost:** 0.2B (F32; card). Apache-2.0.
- **Use in our paper:** The like-for-like small-model target. It belongs to the same family as RL-ACRGNet (a small encoder–decoder with self-critical RL) but uses a clinical reward, and it beats MAIRA-2 (0.694) and MedGemma (0.744) on ReXrank MIMIC findings by 1/RadCliQ-v1. Serves the smaller-model and RL-reward goals.
- **Caveats:** Only the leaderboard numbers were seen; I did not open the BioNLP paper or its RRG24 results. The card lists the RRG24 test sets under "datasets used to train", which is probably a tagging error (my inference).

### B6 MedGemma: MedGemma Technical Report (plus MedGemma 1.5 4B)
- **Ref:** Yang (Lin), Sellergren, Kazemzadeh (co-first) et al., preprint, 2025 (v4 6 Apr 2026) · https://arxiv.org/abs/2507.05201 · weights https://huggingface.co/google/medgemma-1.5-4b-it (gated; Health AI Developer Foundations terms)
- **Verified:** Opened the arXiv HTML (first 100k characters) and the MedGemma 1.5 4B model card; read the MedGemma rows on rexrank.ai and in Lingshu Table III; 2026-12-07.
- **What it does:** Gemma-3-based medical models. The multimodal 4B model uses the MedSigLIP encoder (400M parameters; 896×896 input inside MedGemma 4B). MedGemma 1.5 4B (released 13 Jan 2026) adds longitudinal and anatomy-localisation skills ([card](https://huggingface.co/google/medgemma-1.5-4b-it)).
- **Key numbers:**
  - RadGraph F1 on a 912-image MIMIC-CXR subset, scored on F+I ([HTML Tables 10, 13](https://arxiv.org/html/2507.05201)): MedGemma 4B pretrained 29.5, fine-tuned 30.3. The same table lists MAIRA-2 at 34.6 (findings only).
  - Radiologist review, one unblinded reader, 306 cases: 81% of reports led to the same or a better clinical decision.
  - MedGemma 1.5 4B card, MIMIC-CXR RadGraph F1: 27.2, against 30.3 for MedGemma 1 4B (CXR-tuned) and 27.0 for MedGemma 1 27B.
  - ReXrank, MIMIC findings ([rexrank.ai](https://rexrank.ai/)): MedGemma (variant not stated) 1/RadCliQ-v1 = 0.744, RadGraph = 0.159, RaTEScore = 0.549, GREEN = 0.293. MedGemma 1.5 4B: 0.653 / 0.152 / 0.565 / 0.284.
  - [Lingshu Table III](https://arxiv.org/html/2506.07044), MIMIC official test: MedGemma-4B-IT ROUGE-L = 25.6, RaTE = 52.4, RadCliQ⁻¹ = 62.9.
- **Size / cost:** 4B parameters. Compute not recorded here.
- **Use in our paper:** The default small open backbone. It is also the base of the CRIMSON judge (B8), and its classification heads could serve a sub-task. Serves the smaller-model goal and the metric pipeline.
- **Caveats:** Its RadGraph results are on a 912-image subset, not the full official test. Version 1.5 is weaker than version 1 at report generation. The HAI-DEF terms are not an OSI licence, and access is gated.

### B7 MAIRA-2: MAIRA-2: Grounded Radiology Report Generation
- **Ref:** Bannur, Bouzid (joint first) et al., preprint, 2024 · https://arxiv.org/abs/2406.04449 · weights https://huggingface.co/microsoft/maira-2 (MSRLA licence, research use only)
- **Verified:** Opened arXiv HTML v1 (Table 5) and v2, and the HF card, 2026-12-07. The v2 HTML and the PDF did not expose the tables.
- **What it does:** A 7B LLaVA-style model: frozen Rad-DINO-MAIRA-2 encoder (87M ViT-B), an MLP adapter and Vicuna-7B-v1.5. It writes findings, optionally with grounding boxes, from the frontal and lateral images, the prior frontal image and prior report, and the indication, technique and comparison sections. The paper introduces RadFact, an LLM entailment metric giving precision and recall ([HTML v1](https://arxiv.org/html/2406.04449v1)).
- **Key numbers:** MIMIC-CXR official test, findings, n = 2,461 from 285 patients (Tables 1 and 5): ROUGE-L 38.4, BLEU-4 23.4, METEOR 41.9, RadGraph-F1 34.6, CheXbert vector similarity 50.6, Macro-F1-14 42.7, Micro-F1-14 58.5, Macro-F1-5 51.5, Micro-F1-5 58.9, RadFact logical precision 52.5 and recall 48.6. The 13B variant: ROUGE-L 39.1, BLEU-4 24.3, RadGraph-F1 35.9, Micro-F1-14 59.0. On ReXrank MIMIC findings ([rexrank.ai](https://rexrank.ai/)): 1/RadCliQ-v1 0.694, BLEU-2 0.088, RadGraph 0.131, GREEN 0.224.
- **Size / cost:** 7B (card); a 13B variant exists. Compute not recorded.
- **Use in our paper:** The upper reference for official-test numbers reported by a paper at 7B. It shows that prior studies, the lateral view and the indication carry large gains, which serves the "better retention" goal. RadFact plus PadChest-GR give a grounded evaluation.
- **Caveats:** Research-only licence. The baselines in Table 5 are copied from earlier work on slightly different test sets (its † footnote). The large gap between its paper numbers and its ReXrank numbers suggests different inputs; neither source states the cause.

### B8 CRIMSON: CRIMSON: A Clinically-Grounded LLM-Based Metric for Generative Radiology Report Evaluation
- **Ref:** Baharoon et al., preprint, 2026 (v1 6 Mar, v2 16 Mar 2026) · https://arxiv.org/abs/2603.06183 · https://github.com/rajpurkarlab/CRIMSON (MIT; `pip install crimson-score`)
- **Verified:** Opened the arXiv abstract, the arXiv HTML and the GitHub README, 2026-12-07.
- **What it does:** A finding-level LLM judge that uses the patient's age, the indication and guideline-based decision rules. Its error taxonomy has false findings, missing findings and 8 attribute errors, and each finding is weighted by clinical significance (urgent, actionable non-urgent, non-actionable, expected/benign). The score lies in (−1, 1]; 0 means no better than a normal template. The default judge is a LoRA fine-tune of MedGemma ("medgemma-4b-it-crimson") run locally, with an optional OpenAI backend ([README](https://github.com/rajpurkarlab/CRIMSON)). CRIMSON is now a ReXrank column.
- **Key numbers:** Kendall τ against radiologist counts of clinically significant errors on ReXVal, n = 50 ([HTML Table 1](https://arxiv.org/html/2603.06183)): CRIMSON 0.68 (mean of 5 runs), CRIMSON Weighted EE 0.78, GREEN 0.62, ROUGE-L 0.58, BERTScore 0.52, BLEU 0.49, CheXbert 0.46, RadGraph 0.41, RaTEScore 0.39, RadCliQ-v1 0.34. RadJudge: CRIMSON passes 30/30 cases, prior metrics fewer than 35%. Severity agreement with 3 radiologists: the MedGemma judge 73.5–80.3%, GPT-5.2 75.4–81.6% (Fig. 4).
- **Size / cost:** Judge of about 4B (from the model name), trained with LoRA for 10 epochs on about 140k report pairs. Latency not reported.
- **Use in our paper:** The main held-out clinical metric. Because it runs locally at about 4B, it is also a candidate sparse RL reward or a target to distil a reward model from. Its significance tiers map onto the "next-step advice" goal.
- **Caveats:** A preprint from the ReXrank group, validated on only 50 ReXVal studies. Each call generates text autoregressively, so it likely costs seconds per report (not measured).

### B9 RadEval: RadEval: A framework for radiology text evaluation
- **Ref:** Xu (Justin) et al., EMNLP 2025 System Demonstrations (per the ACL Anthology listing in search results, DOI 10.18653/v1/2025.emnlp-demos.40; that page was not opened), 2025 · https://arxiv.org/abs/2509.18030 · https://github.com/jbdel/RadEval (`pip install RadEval`)
- **Verified:** Opened the arXiv HTML v1, 2026-12-07. Also opened that day: the GREEN abstract (https://arxiv.org/abs/2405.03595, Findings of EMNLP 2024) and repo (https://github.com/Stanford-AIMI/GREEN), and the RaTEScore abstract (https://arxiv.org/abs/2406.16845, EMNLP 2024) and repo (https://github.com/MAGIC-AI4Med/RaTEScore).
- **What it does:** One package for BLEU, ROUGE, BERTScore, F1CheXbert, F1RadGraph, RaTEScore, SRR-BERT, TemporalEntityF1, GREEN, RadCliQ and RadEvalBERTScore. RadEvalBERTScore uses a ModernBERT-base encoder trained with SimCSE on MIMIC-CXR, CheXpert and ReXGradient. The package ships a lightweight GREEN (fine-tuned Gemma-2B) and an expert dataset with more than 450 significant-error labels ([HTML](https://arxiv.org/html/2509.18030v1)).
- **Key numbers:** Kendall τb against radiologist significant-error counts, pooled over 208 studies × 3 candidates; more negative is better (Table 2): GREEN −0.183, SRR-BERT −0.133, RadCliQ −0.107, RadEvalBERTScore −0.076. ROUGE, BERTScore, F1RadGraph and BLEU are not significant; F1CheXbert is +0.074 (misaligned). Lightweight GREEN takes 2–3 s per report (App. B). The GREEN repo lists 7 judges from 2B to 7B, at 1.78 s (Phi-2) to 3.57 s (Mistral-7B) per sample ([README](https://github.com/Stanford-AIMI/GREEN)). RaTEScore uses a DeBERTa NER model and BioLORD-2023-C embeddings, MIT licence ([README](https://github.com/MAGIC-AI4Med/RaTEScore)).
- **Size / cost:** GREEN 7B (original) or Gemma-2B (light). The other metrics run on encoder-size models; exact parameter counts are not stated in the sources I opened.
- **Use in our paper:** One versioned implementation for every metric, which avoids the implementation drift that makes numbers from different papers incomparable. Choose the RL reward from its encoder metrics. Serves evaluation and reward design.
- **Caveats:** Which encoder metrics agree with radiologists changes from one benchmark to the next (compare B8 Table 1), so none is safe as the only reward.

---

## Comparison table (MIMIC-CXR)

Rows above the divider come from each paper's own protocol and are **not comparable with each other**. Rows below it share one protocol: ReXrank, official test, 2,347 studies, findings block. In those rows, numbers in brackets in the BLEU column are BLEU-2, and the CheXbert column shows SembScore (CheXbert vector similarity), not F1.

| Model | Size | MIMIC-CXR test set / protocol | BLEU-4 | ROUGE-L | CheXbert F1 | RadGraph F1 | GREEN / RaTEScore | 1/RadCliQ-v1 |
|---|---|---|---|---|---|---|---|---|
| RL-ACRGNet (target) | not stated | Nguyen et al. 2021 split; n and section not stated ([Table I](https://arxiv.org/html/2606.02035)) | 0.124 | 0.274 | n/r | n/r | n/r | n/r |
| MAIRA-2 | 7B | official test, findings, n = 2,461, frontal + lateral + prior + indication ([T5](https://arxiv.org/html/2406.04449v1)) | 0.234 | 0.384 | micro-14 0.585 · macro-14 0.427 · micro-5 0.589 | 0.346 | n/r (RadFact P 0.525 / R 0.486) | n/r |
| LLaVA-Rad | 7B | official test, findings, 2,461 reports ([Supp. T1](https://arxiv.org/html/2403.08002)) | 0.154 | 0.306 | micro-14 0.573 · micro-5 0.602 | 0.294 | n/r | n/r |
| MedGemma 4B, pretrained / fine-tuned | 4B | 912-image subset, F+I ([T10, T13](https://arxiv.org/html/2507.05201)) | n/r | n/r | n/r | 0.295 / 0.303 | n/r | n/r |
| Lingshu-7B | 7B | official test; n and section not given ([T III](https://arxiv.org/html/2506.07044)) | n/r | 0.308 | n/r | n/r | RaTE 0.521 | 0.692 (RadCliQ⁻¹ ×0.01) |
| MedGemma-4B-IT (in Lingshu's run) | 4B | same as Lingshu-7B | n/r | 0.256 | n/r | n/r | RaTE 0.524 | 0.629 |
| *ReXrank rows* | | | | | | | | |
| Deepwise-RG | not stated | ReXrank ([site](https://rexrank.ai/)) | (0.264) | n/r | (Semb 0.524) | 0.316 | 0.386 / 0.619 | 1.394 |
| CARE-X | ≈4.2B | ReXrank | (0.267) | n/r | (0.469) | 0.283 | 0.388 / 0.607 | 1.213 |
| UniRG-CXR | 9B | ReXrank | (0.259) | n/r | (0.495) | 0.268 | 0.36 / 0.602 | 1.18 |
| MedVersa | not stated | ReXrank | (0.271) | n/r | (0.465) | 0.269 | 0.374 / 0.55 | 1.086 |
| CheXOne-R1 | ≈3B | ReXrank | (0.215) | n/r | (0.456) | 0.234 | 0.314 / 0.519 | 1.023 |
| Libra | not stated | ReXrank | (0.232) | n/r | (0.403) | 0.218 | 0.356 / 0.523 | 0.897 |
| CXRMate-RRG24 | 0.2B | ReXrank | (0.198) | n/r | (0.424) | 0.22 | 0.338 / 0.521 | 0.887 |
| MedGemma (variant not stated) | not stated | ReXrank | (0.165) | n/r | (0.339) | 0.159 | 0.293 / 0.549 | 0.744 |
| MAIRA-2 | 7B | ReXrank | (0.088) | n/r | (0.339) | 0.131 | 0.224 / 0.517 | 0.694 |

n/r = not reported. Source conflict: MAIRA-2's Table 5 quotes LLaVA-Rad's micro-F1-5 as 57.4, but LLaVA-Rad's own Supp. Table 1 gives 60.2.

---

## Checked, not kept
- **LLaVA-Rad** (Zambrano Chaves et al., arXiv [2403.08002](https://arxiv.org/abs/2403.08002); Nature Communications 16:3108, 2025 per search listings; the publisher page redirected to a login and was not opened). MAIRA-2 beats it on the same official test; its numbers stay in the table. Worth noting for its cheap recipe: one day on 8×A100, 7B, and the CheXprompt metric.
- **Lingshu-7B** (Xu et al., arXiv [2506.07044](https://arxiv.org/abs/2506.07044), preprint). A generalist medical model that reports only ROUGE-L, CIDEr, RaTE, Semb and RadCliQ⁻¹; useful as one protocol run across ≤8B general VLMs (Qwen2.5-VL-7B, InternVL3-8B, MedGemma-4B-IT).
- **Libra** (Zhang et al., arXiv [2411.19378](https://arxiv.org/abs/2411.19378), ACL 2025). Needs a prior image; ReXrank MIMIC findings 1/RadCliQ-v1 0.897; 3–4B models now beat it.
- **Deepwise-RG and XONE** (company entries on ReXrank, 2026). Top MIMIC 1/RadCliQ-v1 (1.394) and CRIMSON (0.299), but no paper, size or weights.
- **MedVersa** (ReXrank numbers only; paper not opened). MIMIC findings 1/RadCliQ-v1 1.086.
- **MoERad** (IIT Madras; DOI 10.1007/978-3-032-09569-5_35 per search; repo github.com/gssriram/MoERad not opened). The only MoE entry on ReXrank, and weak on MIMIC: 1/RadCliQ-v1 0.726 (MIMIC-trained), 0.643 (IU-trained).
- **CX-Mind** (SJTU, arXiv 2508.03733, not opened; ReXrank MIMIC 0.793) and **DD-LLaVA-X** (SNUH, not opened; 0.801). Below the kept models.
- **MAIRA-X** (Sharma et al., arXiv [2511.21735](https://arxiv.org/abs/2511.21735), preprint). Trained on 2.43M private Mayo studies and not released. In a 600-study reader study, critical errors were 4.6% against 3.0% for the original reports.
- **CCS** (Zhang et al., arXiv [2605.30131](https://arxiv.org/abs/2605.30131), preprint). Inference-time consensus selection over a LLaVA-1.5-7B; MIMIC BLEU-4 0.0548, RadGraph 0.2134. Small gains.
- **EMGKT** (Zhong et al., arXiv [2610.11303](https://arxiv.org/abs/2610.11303), Oct 2026). A "compact" distillation method; the abstract gives no numbers or sizes.
- **RadCarve** (Yang et al., arXiv [2610.29165](https://arxiv.org/abs/2610.29165), Oct 2026). Generation units built from anatomical region sets, with fewer than 1/6 of the large baselines' parameters; claims the lead on Chest ImaGenome and PadChest-GR, but the abstract gives no report numbers.
- **RadMatch** (Corbière et al., arXiv [2609.01470](https://arxiv.org/abs/2609.01470), Sep 2026). The best radiologist agreement found (see Q3), but its judge is 31B: evaluation only.
- **RadRef** (Schwartz et al., arXiv [2611.13168](https://arxiv.org/abs/2611.13168), Nov 2026). Reference-free; agreement on a par with GREEN; model not stated.
- **FineRadScore** (Huang et al., arXiv [2405.20613](https://arxiv.org/abs/2405.20613), preprint). Line-by-line corrections with severity ratings, judged by GPT-4o (per the ReXrank paper). Needs an API, and it is no longer among the live ReXrank columns.
- **GREEN** (Ostmeier et al., Findings of EMNLP 2024) and **RaTEScore** (Zhao et al., EMNLP 2024). Covered inside B9.
- **CheXagent, PromptMRG.** Not opened: CheXagent numbers were seen only on ReXrank and in LLaVA-Rad's table; PromptMRG was not checked (time). **Jev judge** (arXiv 2609.27607) and **ReEvalMed** (arXiv 2510.00280): seen only in search snippets, UNVERIFIED.

---

## Takeaways for the design
- **Protocol.** Report on the ReXrank splits (MIMIC official test of 2,347 studies, IU R2Gen split of 590, CheXpert Plus validation of 200, plus a submission for the private ReXGradient test), in both findings and F+I. Report all 8 live columns, plus BLEU-4, METEOR and ROUGE-L for continuity with RL-ACRGNet, plus CheXbert micro and macro F1 on 14 and 5 labels for continuity with MAIRA-2 and LLaVA-Rad. Re-run RL-ACRGNet under this protocol. Its MIMIC BLEU-2 (0.258) already equals the ReXrank leaders (0.259–0.271), so only clinical metrics can show progress. Its IU-Xray numbers come from a different split and cannot be compared.
- **Rewards.** Use encoder metrics inside the RL loop: RadGraph-F1 (proven at 0.2B by CXRMate-RRG24) or the RadCliQ-v1 mix of BERTScore, SembScore and RadGraph (proven at 9B by UniRG-CXR). Keep the LLM judges (CRIMSON, GREEN) held out, as CARE-X did. The judges agree better with radiologists (Kendall τ on ReXVal: CRIMSON 0.68, GREEN 0.62, against RadGraph 0.41 and RadCliQ-v1 0.34), but they cost 2–7 s per report.
- **Size.** Small RL-trained models now win under the leaderboard protocol. CARE-X (≈4.2B) scores 1.213 on 1/RadCliQ-v1 against 1.18 for UniRG-CXR (9B), and CXRMate-RRG24 (0.2B) scores 0.887, beating MAIRA-2 (0.694) and MedGemma (0.744). Realistic targets: about 0.89 for a model under 1B, and more than 1.02 (CheXOne) for a 3–4B model.
- **Inputs and retention.** Prior studies, the lateral view and the indication matter: MAIRA-2 reaches RadGraph 34.6 with them in its paper but scores 0.131 on ReXrank. List the inputs used next to every result.
- **Heads, not MoE.** CARE-X's per-finding heads with tunable thresholds feed a conformal module directly. The only MoE entry (MoERad, 0.726) shows no benefit on the leaderboard.
- **Data and compliance.** The MIMIC-CXR agreement forbids sharing the data, so prefer local judges (GREEN, CRIMSON-MedGemma) over API judges (CheXprompt, FineRadScore). Use ReXGradient-160K (140k training studies) for extra training data and PadChest-GR (sentence-level boxes) for grounding.

---

## Q1. Which report generators beat RL-ACRGNet on MIMIC-CXR and IU-Xray, and by how much?

### Takeaway
On MIMIC-CXR, every 2024–2026 CXR-specialised model of 7B or less with paper-reported official-test numbers beats RL-ACRGNet on BLEU-4 and ROUGE-L, by about +0.03 (LLaVA-Rad) up to +0.11 (MAIRA-2). No clinical comparison is possible because RL-ACRGNet reports no clinical metric. On IU-Xray, RL-ACRGNet's numbers are higher than any number reported under the standard split, which points to a different split rather than a better model.

### Cited Findings
- RL-ACRGNet follows the splitting and preprocessing of Nguyen et al. (2021). It gives no test counts, does not say whether it uses findings or impression, reports no CheXbert or RadGraph, and lists CIDEr as a metric without reporting it. On MIMIC it trails METransformer on ROUGE-L (0.274 vs 0.291) — [arXiv HTML Table I](https://arxiv.org/html/2606.02035)
- RL-ACRGNet BLEU-2: MIMIC 0.258, IU-Xray 0.447 — [Table I](https://arxiv.org/html/2606.02035)
- MAIRA-2 7B on the official test (findings, n = 2,461): BLEU-4 23.4, ROUGE-L 38.4, METEOR 41.9, so +0.110 BLEU-4 and +0.110 ROUGE-L over RL-ACRGNet — [MAIRA-2 Table 5](https://arxiv.org/html/2406.04449v1)
- LLaVA-Rad 7B on the official test (findings, 2,461 reports): BLEU-4 15.4 (+0.030), ROUGE-L 30.6 (+0.032) — [LLaVA-Rad Supp. Table 1](https://arxiv.org/html/2403.08002)
- Lingshu-7B on the MIMIC official test: ROUGE-L 30.8 (+0.034). MedGemma-4B-IT in the same run: ROUGE-L 25.6 (−0.018, below RL-ACRGNet) — [Lingshu Table III](https://arxiv.org/html/2506.07044)
- ReXrank uses BLEU-2. MIMIC findings BLEU-2: CARE-X 0.267, UniRG-CXR 0.259, MedVersa 0.271, CheXOne-R1 0.215, CXRMate-RRG24 0.198 — [rexrank.ai](https://rexrank.ai/); BLEU-2 confirmed in the [ReXrank paper](https://arxiv.org/html/2411.15122)
- On IU-Xray under the R2Gen split (590 test studies), the best BLEU-2 is UniRG-CXR's 0.368, which is below RL-ACRGNet's 0.447. Lingshu-7B's IU-Xray ROUGE-L is 41.2, below RL-ACRGNet's 0.518 — [rexrank.ai](https://rexrank.ai/); [Lingshu Table III](https://arxiv.org/html/2506.07044)

### Inferences
- Measured by BLEU-2, RL-ACRGNet is level with the 2026 leaders on MIMIC, so lexical metrics cannot separate an LSTM model from a 9B VLM. The differences show up in clinical metrics: RadGraph ranges from 0.131 to 0.316 across ReXrank entries.
- The METEOR gap (MAIRA-2 41.9 against RL-ACRGNet 16.4) is too large to be like-for-like. The METEOR implementations probably differ; neither paper states which one it used.
- The IU-Xray numbers can only be compared after re-running RL-ACRGNet on the R2Gen split.

### Gaps
- The split of Nguyen et al. (2021) was not opened, so its test size and its overlap with the R2Gen split are unknown.
- The source does not say whether ReXrank's BLEU-2 is corpus-level or averaged per report, so the 0.258 vs 0.259–0.271 comparison is indicative only.

## Q2. What do public leaderboards show as of December 2026?

### Takeaway
ReXrank is the reference leaderboard. On MIMIC-CXR findings it is led by closed company systems (Deepwise-RG on 1/RadCliQ-v1, RadGraph and RaTEScore; XONE on CRIMSON), then CARE-X (≈4.2B, best GREEN), then UniRG-CXR (9B, the best open weights). The evaluation protocol is documented, but each model's inputs are not.

### Cited Findings
- Test sets: ReXGradient private, 10,000 studies (7,004 patients, 67 sites); MIMIC-CXR official test, 2,347 studies; IU-Xray R2Gen split, 590; CheXpert Plus validation, 200. Findings and F+I are scored separately and ranked by 1/RadCliQ-v1 — [ReXrank paper HTML](https://arxiv.org/html/2411.15122)
- The paper's 8 metrics are BLEU-2, BERTScore, SembScore, RadGraph-F1, 1/RadCliQ-v1, RaTEScore, GREEN and FineRadScore (GPT-4o) — [paper HTML](https://arxiv.org/html/2411.15122). The live site now shows CRIMSON instead of FineRadScore — [rexrank.ai](https://rexrank.ai/)
- The site lists about 30 report-generation entries, including 2026 entries CARE-X, MedGemma 1.5 4B, Deepwise-RG, XONE and CXR-Agent (the last only in the F+I block). It shows no last-updated date — [rexrank.ai](https://rexrank.ai/)
- MIMIC findings, 1/RadCliQ-v1: Deepwise-RG 1.394, CARE-X 1.213, UniRG-CXR 1.18, MedVersa 1.086, CheXOne-R1 1.023, XONE 0.988, Libra 0.897, CXRMate-RRG24 and CXRMate-ED 0.887, MedGemma 0.744, MAIRA-2 0.694, MedGemma 1.5 4B 0.653 — [rexrank.ai](https://rexrank.ai/)
- ReXGradient, 1/RadCliQ-v1: Deepwise-RG 2.021, CARE-X 1.635, UniRG-CXR 1.509. IU-Xray: UniRG-CXR 3.907, Deepwise-RG 2.198, CARE-X 1.976, MoERad-IU 1.960 — [rexrank.ai](https://rexrank.ai/)
- ReXVQA leaderboard: CARE-X 0.9083, CheXOne-R1 0.8803, MedGemma-4B-it 0.8344 — [rexrank.ai](https://rexrank.ai/). The CARE-X paper reports 94.0% — [PMLR](https://proceedings.mlr.press/v340/porya26a.html)

### Inferences
- Models trained on the IU training split (UniRG-CXR, MoERad-IU) dominate the IU-Xray table, so IU scores partly measure in-domain training.
- The leaderboard order changes with the metric: CheXOne-R1 is 5th on 1/RadCliQ-v1 but near the bottom on CRIMSON (0.080). Report several metrics, never one.

### Gaps
- The submission guideline page (rexrank.ai/explore/submission_guideline.html) was not opened, so the required input format (single image or priors) is unconfirmed.
- I found no other active public leaderboard for chest X-ray report generation in 2026. The RRG24 (BioNLP 2024) leaderboard was not checked.

## Q3. Which clinical metrics are standard now, which agree best with radiologists, and which are cheap enough for RL?

### Takeaway
The standard set is BLEU, ROUGE-L, BERTScore, CheXbert F1 (micro and macro over 14 and 5 labels) or SembScore, RadGraph-F1, 1/RadCliQ-v1, RaTEScore, GREEN, and since 2026 CRIMSON. LLM judges agree best with radiologists: RadMatch is highest, then CRIMSON and GREEN. Only the encoder metrics (RadGraph, CheXbert/SembScore, BERTScore, RaTEScore, RadCliQ-v1 built from them) are cheap enough to score every RL rollout.

### Cited Findings
- **Standard in papers:** MAIRA-2 reports ROUGE-L, BLEU-1/4, METEOR, RadGraph-F1, CheXbert vector similarity, Macro- and Micro-F1 on 14 and 5 labels, and RadFact — [MAIRA-2 Table 5](https://arxiv.org/html/2406.04449v1). LLaVA-Rad reports CheXbert micro F1-14 and F1-5 ("uncertain as negative"), RadGraph, BLEU and ROUGE-L — [LLaVA-Rad](https://arxiv.org/html/2403.08002)
- **ReXVal, n = 50, Kendall τ against significant-error counts:** CRIMSON 0.68, GREEN 0.62, ROUGE-L 0.58, BERTScore 0.52, BLEU 0.49, CheXbert 0.46, RadGraph 0.41, RaTEScore 0.39, RadCliQ-v1 0.34 — [CRIMSON Table 1](https://arxiv.org/html/2603.06183)
- **RadEval expert set, 208 studies × 3 candidates, pooled τb:** GREEN −0.183 (best), SRR-BERT −0.133, RadCliQ −0.107; RadGraph, BLEU, BERTScore and ROUGE not significant; F1CheXbert misaligned (+0.074) — [RadEval Table 2](https://arxiv.org/html/2509.18030v1)
- **RadMatch:** with the Gemma 4 31B judge, τb is 0.79 on ReXVal and 0.52 on RadEvalExpert, against 0.63 for GREEN and 0.65 for CRIMSON (as RadMatch reports them). Running on 2×RTX 5090 it takes 7.2 s per pair with one worker, or about 0.58 s per pair with 32 workers — [RadMatch v2 HTML](https://arxiv.org/html/2609.01470v2). The abstract describes "an open 31B model that runs on consumer GPUs" — [abstract](https://arxiv.org/abs/2609.01470)
- **RadRef** (reference-free): 73.1% agreement on non-tied ReXVal pairs, against 73.9% for GREEN and 72.6% for RadFact — [abstract](https://arxiv.org/abs/2611.13168)
- **Cost:** GREEN judges range from 2B to 7B and take 1.78–3.57 s per sample — [GREEN README](https://github.com/Stanford-AIMI/GREEN). Lightweight GREEN (Gemma-2B) takes 2–3 s per report — [RadEval](https://arxiv.org/html/2509.18030v1). The CRIMSON judge is a MedGemma-4B LoRA model, latency not reported — [CRIMSON README](https://github.com/rajpurkarlab/CRIMSON). RaTEScore uses a DeBERTa NER model plus BioLORD embeddings — [RaTEScore README](https://github.com/MAGIC-AI4Med/RaTEScore)
- **Already used as RL rewards:** UniRG-CXR uses a RadCliQ-v1 composite (BERTScore 0.370, SembScore 0.253, RadGraph 0.377) plus a CheXprompt reward — [UniRG-CXR HTML](https://arxiv.org/html/2601.17151). CXRMate-RRG24 uses a RadGraph reward with EAST (SCST plus entropy) — [card](https://huggingface.co/aehrc/cxrmate-rrg24)
- **FineRadScore:** an LLM gives line-by-line corrections with severity ratings (GPT-4o in ReXrank, severity 1–4); its abstract gives no agreement statistic — [abstract](https://arxiv.org/abs/2405.20613); [ReXrank HTML](https://arxiv.org/html/2411.15122)

### Inferences
- How well encoder metrics agree with radiologists changes from one benchmark to another: RadGraph has τ 0.41 on ReXVal but is not significant on the RadEval set. An RL reward built only from them risks reward hacking, so evaluate on held-out LLM judges.
- Encoder metrics need one forward pass of a base-size encoder per report, while LLM judges generate text autoregressively. That likely means milliseconds against seconds per report. I found no measured latency for the encoder metrics.
- With GRPO at 8–16 rollouts per image, scoring every rollout with GREEN or CRIMSON would dominate training time on one 24 GB GPU. Use them on a subsample, or distil them into a small reward model.

### Gaps
- I found no source that gives parameter counts or latency for the CheXbert and RadGraph models; any number would come from memory, so none is given.
- I did not open the ReXVal dataset paper or the RadCliQ origin paper (Yu et al.).

## Q4. Which newer datasets matter, and under what access terms?

### Takeaway
MIMIC-CXR (official split) and IU-Xray (R2Gen split) remain the core test sets. ReXGradient-160K adds 140k training studies and the ReXrank private test, CheXpert Plus is used as a small external test, and PadChest-GR adds sentence-level grounding boxes. MIMIC-CXR is credentialed and restricts sharing, and CheXpert Plus's terms were not stated on the page I opened.

### Cited Findings
- MIMIC-CXR-JPG v2.1.0 has 377,110 JPGs from 227,827 reports. Access is limited to credentialed users with CITI "Data or Specimens Only Research" training who sign the PhysioNet Credentialed Health Data Use Agreement 1.5.0. The official split file is `mimic-cxr-2.0.0-split.csv.gz`, and the agreement says "the user will not share the data" — [PhysioNet](https://physionet.org/content/mimic-cxr-jpg/2.1.0/)
- Test sets that are all called "official test" differ in size: 2,461 (MAIRA-2, LLaVA-Rad, findings), 2,347 (ReXrank), and a 912-image subset (MedGemma) — [MAIRA-2](https://arxiv.org/html/2406.04449v1); [ReXrank](https://arxiv.org/html/2411.15122); [MedGemma](https://arxiv.org/html/2507.05201)
- ReXGradient-160K has 160,000 studies from 109,487 patients across 3 US health systems and 79 sites. The split is 140k train, 10k validation, 10k public test and 10k private test (ReXrank). It is hosted on Hugging Face (rajpurkarlab/ReXGradient-160K); the abstract page states no dataset licence — [arXiv 2505.00228](https://arxiv.org/abs/2505.00228)
- CheXpert Plus has 36M text tokens (13M of them impression), with DICOM images, hosted by Stanford AIMI; the arXiv page states no dataset licence — [arXiv 2405.19538](https://arxiv.org/abs/2405.19538). ReXrank uses its 200-study validation set as a test — [ReXrank](https://arxiv.org/html/2411.15122)
- PadChest-GR has 4,555 studies (3,099 abnormal, 1,456 normal) with 7,037 positive and 3,422 negative finding sentences, and up to two box sets per positive sentence, in English and Spanish. It is distributed by BIMCV "under request", and the page lists DOI 10.1056/AIdbp2401120 — [arXiv 2411.05085](https://arxiv.org/abs/2411.05085). MAIRA-2 reports grounded results on it: logical precision 56%, recall 51% — [MAIRA-2 v2 HTML](https://arxiv.org/html/2406.04449)

### Inferences
- The MIMIC-CXR agreement's no-sharing clause makes API-based judges (CheXprompt with GPT-4, FineRadScore with GPT-4o) a compliance risk on MIMIC text. Local judges avoid it. I did not open PhysioNet's specific guidance on LLM use.
- The DOI prefix 10.1056 suggests PadChest-GR was published in NEJM AI; the page I opened does not say so.

### Gaps
- Licences of ReXGradient-160K, CheXpert Plus and PadChest-GR: I did not open the dataset pages themselves.
- Per-split counts for MIMIC-CXR are not on the PhysioNet page.
