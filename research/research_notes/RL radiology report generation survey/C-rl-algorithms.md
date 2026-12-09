# C. RL algorithms and training practice for post-training LLMs and VLMs (2024–2026)

**Scope.** These notes choose the RL algorithm and training framework for a small chest X-ray report generator, and compare them with RL-ACRGNet's off-policy actor–critic.

**Method.** Searched on 2026-12-07, including arXiv's newest-first listings for July–December 2026. Every paper was checked by downloading its arXiv abstract page (curl, 2026-12-07). Numbers were copied from the arXiv HTML full text by exact text search, and each names its table or section. Frameworks were checked in their official READMEs, docs or source on the same day. "n/c" means not checked.

**Baseline.** RL-ACRGNet (Meena et al., preprint submitted to IEEE, [arXiv:2606.02035](https://arxiv.org/abs/2606.02035)) pairs a pre-trained DenseNet encoder with a multilevel LSTM decoder. It trains them with "off-policy reinforcement learning", "a dual-network approach" and a "metric-based reward" on IU-Xray (abstract). Its RL design follows Ren et al. ([arXiv:1704.03899](https://arxiv.org/abs/1704.03899)): a policy network plus a value network that gives "lookahead guidance", both trained by actor–critic with a visual-semantic embedding reward (abstract).

### C1 GRPO: DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
- **Ref:** Shao et al., preprint, 2024 · [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) · official code n/c. GRPO is built into [TRL](https://huggingface.co/docs/trl/main/en/grpo_trainer), [verl](https://github.com/volcengine/verl) and [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF).
- **Verified:** arXiv abstract page and HTML full text (Sec. 1 contributions, Sec. 4.1–4.2) fetched 2026-12-07.
- **What it does:** Introduces Group Relative Policy Optimization, a PPO variant that "foregoes the critic model, instead estimating the baseline from group scores". It samples a group of outputs per prompt and uses the group's reward statistics as the baseline. The motivation is memory: "the value function employed in PPO is typically another model of comparable size as the policy model, it brings a substantial memory and computational burden" (Sec. 4.1). It keeps PPO's clipped objective "together with a directly imposed KL penalty term" ([DAPO Sec. 2.2](https://arxiv.org/abs/2503.14476)).
- **Key numbers:** DeepSeekMath-Instruct 7B before → after GRPO: GSM8K 82.9% → 88.2%, MATH 46.8% → 51.7%, using only a subset of the instruction-tuning data (Sec. 1, contributions). Settings: policy LR 1e-6, KL coefficient 0.04, max length 1024, batch size 1024, one policy update per exploration stage (Sec. 4.2).
- **Size / cost:** 7B dense; RL compute not given in the sections read.
- **Use in our paper:** This is the core swap: replace RL-ACRGNet's learned value network V(s) with a group baseline. For each image, sample G reports and set each report's advantage to its reward minus the group mean. That removes a second network from GPU memory and the critic-fitting loop. Serves the "smaller models" and "parameter-efficient RL" goals.
- **Caveats:** The 2024 loss has length and difficulty biases (C3), and its KL term needs a frozen reference copy. Use the corrected 2025 forms (C2, C3), not the original.

### C2 DAPO: DAPO: An Open-Source LLM Reinforcement Learning System at Scale
- **Ref:** Yu et al., NeurIPS 2025 · [arXiv:2503.14476](https://arxiv.org/abs/2503.14476) · [github.com/BytedTsinghua-SIA/DAPO](https://github.com/BytedTsinghua-SIA/DAPO) (built on verl)
- **Verified:** arXiv abstract page and HTML (Sec. 2.3, Sec. 3, Table 1) fetched 2026-12-07. The NeurIPS 2025 main-track entry ([proceedings](https://papers.nips.cc/paper_files/paper/2025/hash/a4277440d50f1f15d2cb4c14f7e0c0d2-Abstract-Conference.html), [poster 120129](https://neurips.cc/virtual/2025/poster/120129)) was seen in search results, not opened.
- **What it does:** Four fixes turn naive GRPO into a stable recipe for long outputs:
  - **Clip-Higher:** an asymmetric clip range (ε_low = 0.2, ε_high = 0.28) against entropy collapse.
  - **Dynamic Sampling:** drops "groups without signal" ([C9](https://arxiv.org/abs/2610.28027) Table 1).
  - **Token-level loss:** the policy-gradient loss is averaged over tokens, not per sequence.
  - **Overlong reward shaping:** truncated outputs are filtered or softly penalised.

  It also removes the KL term, because the model is expected to drift far from its start, "thus this restriction is not necessary" (Sec. 2.3).
- **Key numbers:** AIME 2024 avg@32, Qwen2.5-32B base (Table 1): naive GRPO 30 → +overlong filtering 36 → +clip-higher 38 → +soft overlong punishment 41 → +token-level loss 42 → +dynamic sampling (DAPO) 50. The reference, DeepSeek-R1-Zero-Qwen-32B, scores 47; DAPO passes it with 50% of the training steps (Sec. 1, Fig. 1).
- **Size / cost:** 32B dense; compute n/c.
- **Use in our paper:** Default loss family. TRL's default `loss_type="dapo"` is this token-level loss; add `epsilon_high=0.28`, `beta=0.0` and overlong shaping to control report length. Serves stability, and saves memory because no reference model is needed once KL is off.
- **Caveats:** Shown on math with a binary reward at 32B. With a continuous report reward, groups rarely tie exactly, so dynamic sampling matters less. With no KL, a hackable n-gram reward may degrade fluency (our inference; not tested in the paper).

### C3 Dr. GRPO: Understanding R1-Zero-Like Training: A Critical Perspective
- **Ref:** Liu et al., COLM 2025 · [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) · [github.com/sail-sg/understand-r1-zero](https://github.com/sail-sg/understand-r1-zero)
- **Verified:** arXiv abstract page and HTML (Sec. 3.1, App. G) fetched 2026-12-07; COLM 2025 from the BibTeX in the official repo README.
- **What it does:** Shows that GRPO's objective has two biases:
  - **Response-level length bias:** dividing by response length favours short correct answers and long wrong ones.
  - **Question-level difficulty bias:** dividing by the group's reward std up-weights prompts that are too easy or too hard.

  Dr. GRPO removes both normalisations. The authors also find the same length normalisation in popular open-source PPO implementations (Sec. 3.1).
- **Key numbers:** AIME 2024 = 43.3% with a 7B base model, then the state of the art (abstract). All experiments ran on 8 A100 GPUs, each finishing in "about one day" (App. G).
- **Size / cost:** 7B; about 8 × A100 for one day per run (App. G).
- **Use in our paper:** Report length is a quality axis we must not distort, so the length-unbiased loss matters more for us than for math. TRL's docstring now calls its original `"grpo"` loss "Not recommended due to length bias" ([grpo_config.py](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_config.py)). Use `loss_type="dr_grpo"` or `"dapo"`, with `scale_rewards` set to `"batch"` or off rather than per-group. Serves stability.
- **Caveats:** The evidence comes from R1-Zero-style math RL on base models. Without std scaling, advantage size follows the reward's scale, so the reward terms must be normalised (C4).

### C4 GDPO: GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization
- **Ref:** Liu et al. (NVIDIA), technical report (preprint), 2026 · [arXiv:2601.05242](https://arxiv.org/abs/2601.05242) · the paper lists implementations for HF-TRL, verl and NeMo-RL. In TRL it is `multi_objective_aggregation="normalize_then_sum"`.
- **Verified:** arXiv abstract page and HTML (Sec. 1, results) fetched 2026-12-07; TRL option and docstring checked in `grpo_config.py` on main (1.20.0.dev0).
- **What it does:** Standard GRPO with several rewards sums them, then normalises within the group. The paper shows this collapses distinct reward combinations into identical advantages, which lowers the resolution of the training signal and sometimes causes early training failure. GDPO instead normalises each reward within the group separately, sums them, then normalises the advantage over the batch.
- **Key numbers:** Up to 6.3% (DeepSeek-R1-1.5B) and 2.3% (Qwen3-4B-Instruct) higher AIME accuracy than GRPO, "while keeping more responses short" (Sec. 1). GDPO also removes a GRPO training collapse in math reasoning (Fig. 5).
- **Size / cost:** 1.5B–4B models in the cited results; compute n/c.
- **Use in our paper:** RL-ACRGNet's reward is a weighted sum (embedding cosine + BLEU + METEOR + ROUGE-L), and we will likely add clinical terms. GDPO keeps each term's signal and needs only one TRL flag. Serves stability and reward design.
- **Caveats:** NVIDIA report, not peer-reviewed. Tested on tool calling, math and code, not on text-similarity rewards.

### C5 ScaleRL: The Art of Scaling Reinforcement Learning Compute for LLMs
- **Ref:** Khatri et al., ICLR 2026 · [arXiv:2510.13786](https://arxiv.org/abs/2510.13786) · no official code found (not searched exhaustively)
- **Verified:** arXiv abstract page and HTML (Sec. 3–4, App. A.17) fetched 2026-12-07. The ICLR 2026 [poster](https://iclr.cc/virtual/2026/poster/10010607) and [oral](https://iclr.cc/virtual/2026/oral/10010608) pages were seen in search results.
- **What it does:** A study of more than 400,000 GPU-hours that fits sigmoidal compute–performance curves to RL runs. It ablates loss type, logit precision, loss aggregation, advantage normalisation, filtering, curriculum and the asynchronous off-policy setup, and finds that most of these choices change compute efficiency rather than the final ceiling (abstract). The resulting recipe combines:
  - PipelineRL, an asynchronous setup with bounded off-policyness;
  - the CISPO loss, with prompt-level loss averaging and batch-level advantage normalisation;
  - FP32 precision for the logits;
  - zero-variance filtering;
  - No-Positive-Resampling, which permanently removes high-pass-rate prompts from later epochs.
- **Key numbers:** Each leave-one-out ablation costs 16,000 GPU-hours, and one run is scaled to 100,000 GPU-hours with predicted validation performance (abstract, Sec. 4). App. A.17 compares the losses:
  - CISPO is "markedly more robust to the choice of IS-clipping parameter" and more efficient than DAPO in the leave-one-out run.
  - "On multiple occasions, GSPO runs diverged mid-training." Restarting from a stable checkpoint recovered the 8B model but failed on the 17B×16 MoE (Scout).
- **Size / cost:** 8B dense and Llama-4 17B×16 MoE (Scout); more than 400k GPU-hours in total.
- **Use in our paper:** Adopt the cheap parts: the CISPO or DAPO loss, FP32 logits at the LM head, zero-variance filtering, and a curriculum that retires solved prompts. Their method of fitting a sigmoid to short runs lets us compare recipes cheaply on one GPU. Serves stability and sample efficiency, and gives independent evidence on GSPO for MoE.
- **Caveats:** The rewards are verifiable math and code, at 8B and above. The conclusions about the ceiling may not carry over to a 1–4B report generator trained on dense similarity rewards.

### C6 GSPO: Group Sequence Policy Optimization
- **Ref:** Zheng et al. (Qwen), preprint, 2025 · [arXiv:2507.18071](https://arxiv.org/abs/2507.18071) · official repo n/c. Available as TRL `importance_sampling_level="sequence"`, a [verl](https://github.com/volcengine/verl) recipe, [EasyR1](https://github.com/hiyouga/EasyR1) and [Unsloth](https://unsloth.ai/docs/new/vision-reinforcement-learning-vlm-rl).
- **Verified:** arXiv abstract page and HTML (Sec. 4–5) fetched 2026-12-07.
- **What it does:** Replaces GRPO's per-token importance ratios with one sequence-likelihood ratio per response, and does "sequence-level clipping, rewarding, and optimization" (abstract). The ratio is length-normalised "to reduce the variance" (Sec. 4). The paper claims better efficiency than GRPO and stable MoE training without Routing Replay, the trick of caching the old policy's activated experts. It states that "GRPO necessitates the Routing Replay training strategy for the normal convergence of MoE RL" (Sec. 5; see §5.3).
- **Key numbers:** The fraction of clipped tokens differs by "two orders of magnitude" between GSPO and GRPO (GSPO clips more), yet GSPO trains more efficiently (Sec. 5, Fig. 2). Results are curves only. The abstract credits GSPO for the gains in Qwen3.
- **Size / cost:** Qwen3 models, including MoE (exact sizes not recorded); compute n/c.
- **Use in our paper:** If we choose a small MoE decoder, GSPO is a one-flag option in TRL and Unsloth, and its sequence-level ratio matches our sequence-level report reward. Serves the MoE goal.
- **Caveats:** The MoE claim is contested:
  - ScaleRL saw GSPO diverge, and the MoE run did not recover (C5).
  - R3 ([ICML 2026](https://arxiv.org/abs/2510.11370)) reports beating GSPO on MoE stability.
  - Qwen's later SAPO, used to train Qwen3-VL ([2511.20347](https://arxiv.org/abs/2511.20347)), replaces GSPO's hard clip with a soft gate.

### C7 RLVR boundary: Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?
- **Ref:** Yue et al., NeurIPS 2025 (Oral), 2025 · [arXiv:2504.13837](https://arxiv.org/abs/2504.13837) · code n/c
- **Verified:** arXiv abstract page fetched 2026-12-07; journal-ref reads "NeurIPS 2025 Oral; ICML 2025 AI4MATH workshop best paper".
- **What it does:** Measures pass@k at large k across model families, six RLVR algorithms, and math, code and visual-reasoning benchmarks (abstract):
  - RLVR models win at small k, but base models win at large k.
  - Coverage and perplexity analyses show that the reasoning of RL-trained models "originate[s] from and [is] bounded by the base model".
  - The six algorithms perform similarly and fall far short of the base model's potential.
  - Distillation, by contrast, can add reasoning patterns that are new.
- **Key numbers:** n/a. The results are pass@k curves; the claims above come from the abstract.
- **Size / cost:** several model families; sizes not recorded.
- **Use in our paper:** Treat RL as a sharpening stage. The supervised stage (cross-entropy training or distillation from a larger model) sets the ceiling, and RL raises pass@1 within it. So spend effort on SFT data and on distilling into the small model, and report best-of-n or pass@k beside greedy decoding. Serves the "small models" goal and the evaluation design.
- **Caveats:** Contested. ProRL ([2505.24864](https://arxiv.org/abs/2505.24864)) reports that prolonged RL with KL control and reference resets expands the boundary. [2606.15455](https://arxiv.org/abs/2606.15455) attributes the decline at high k to overtraining. All of this evidence is on verifiable tasks, not free-text reports.

### C8 VLM-R1: VLM-R1: A Stable and Generalizable R1-style Large Vision-Language Model
- **Ref:** Shen et al., preprint, 2025 · [arXiv:2504.07615](https://arxiv.org/abs/2504.07615) · [github.com/om-ai-lab/VLM-R1](https://github.com/om-ai-lab/VLM-R1)
- **Verified:** arXiv abstract page and HTML (Sec. 1, Tables 2 and 5, Sec. 5.3.1 and 6.2) fetched 2026-12-07. Repo README read: it has scripts for full and LoRA GRPO, and multi-node training.
- **What it does:** A GRPO framework for VLMs, using rule-based rewards on referring-expression comprehension (REC) and open-vocabulary detection (OVD). The RL model generalises out of domain better than SFT. The paper documents reward hacking in detection and counters it with a length-penalised reward it calls odLength (Sec. 5.3.1, 6.2).
- **Key numbers:** Qwen2.5-VL-3B, RL vs SFT (Sec. 1; Table 2):
  - LISA-Grounding (out of domain): 63.16 vs 54.82.
  - COCO OVD: 21.1 vs 17.8 AP (14.2 for the 7B base model).
  - OVDEval: 31.01 vs 26.50 nms-AP (29.08 for the 7B model).
- **Size / cost:** 3B (and 7B) Qwen2.5-VL; compute n/c.
- **Use in our paper:** Evidence that GRPO works on a 3B VLM and generalises better than SFT. The reward-hacking lesson carries over: pair every similarity reward with length and format guards. Serves VLM RL and retention.
- **Caveats:** The rewards are box/IoU-style and verifiable. A report reward is softer and easier to hack.

### C9 Framework inclusion: From RL Papers to Framework Code: Inclusion and Review in Seven Open-Source Training Frameworks
- **Ref:** Pan, preprint, Oct 2026 · [arXiv:2610.28027](https://arxiv.org/abs/2610.28027) · data and code linked from the arXiv page (not opened)
- **Verified:** arXiv abstract page and HTML fetched 2026-12-07. The first six rows of Table 1 and the text before it were checked against the exact text; Table 5 and the rest of Table 1 were read through a page summary.
- **What it does:** Traces seven frameworks (verl, TRL, OpenRLHF, NeMo-RL, ROLL, slime, AReaL) through their commit histories and links them to 6,939 arXiv papers from January 2025 to June 2026. It measures which RL methods actually became config options, and which ones the reports of 13 large open-weight models say they used.
- **Key numbers:** 37 of 1,598 papers proposing a general RL method reached any framework (abstract). Table 1 counts the frameworks that include each method:
  - checked against exact text: clip-higher 7, GSPO 7, dynamic sampling 6, Dr. GRPO 6, CISPO 6, TIS 6;
  - via page summary: MIS 6, REINFORCE++ 5, token-level loss 5, overlong filtering/penalty 5, rollout routing replay 5, SAPO 3, GDPO 3.

  The text before Table 1 says one framework turned on token-level loss aggregation in August 2025 and sets the KL coefficient to zero by default; the caption confirms that framework is TRL. Included papers trained policies of 30B or more far more often than other papers (41% vs 10%, abstract).
- **Size / cost:** n/a (meta-study).
- **Use in our paper:** Shortlist only methods that are one flag away in TRL or verl. Anything outside Table 1 means custom code with no community debugging. Serves reproducibility and engineering cost.
- **Caveats:** Single-author preprint. Inclusion measures adoption, not quality, and favours papers at 30B scale and above. No July–December 2026 method can appear in Table 1, because the paper window ends in June 2026.

## Algorithm comparison

| Algorithm (source) | Critic? | KL to reference | Clipping | Level | Models in GPU memory during RL | Best use for us |
|---|---|---|---|---|---|---|
| RL-ACRGNet actor–critic ([2606.02035](https://arxiv.org/abs/2606.02035), after [Ren et al. 2017](https://arxiv.org/abs/1704.03899)) | Yes: value net, plus a reward net | none in the stated losses (actor −log π·A, critic A², per brief) | none | sequence reward, per-step value | policy, value net, embedding reward net, old behaviour policy | baseline only |
| SCST ([1612.00563](https://arxiv.org/abs/1612.00563), CVPR 2017) | No: greedy-decode baseline | No | No | sequence | policy | origin of critic-free captioning RL; the baseline to beat |
| PPO ([1707.06347](https://arxiv.org/abs/1707.06347)) | Yes | usual in RLHF (n/c) | token ratio clip | token (GAE) | policy, critic of "comparable size" ([C1](https://arxiv.org/abs/2402.03300)), plus reference and reward models if used | only with ample compute (see VAPO) |
| GRPO (C1) | No: group mean/std | Yes, in the loss (0.04) | token ratio clip | token ratio, sequence advantage | policy, reference | starting point; use the fixed variants |
| RLOO ([2402.14740](https://arxiv.org/abs/2402.14740), ACL 2024) | No: leave-one-out mean of k samples | in the reward; "robust to … KL penalty" | none in REINFORCE form (OpenRLHF adds PPO-clip) | sequence | policy (+ reference) | simplest unbiased baseline; equals Dr. GRPO's advantage up to a k/(k−1) factor (our derivation) |
| REINFORCE++ / -baseline ([2501.03262](https://arxiv.org/abs/2501.03262)) | No: global-batch advantage normalisation | n/c | PPO-clip ("PPO tricks without critic", [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)) | token | policy (+ reference) | small groups; OpenRLHF calls -baseline "best for RLVR" |
| DAPO (C2) | No | No (removed, Sec. 2.3) | asymmetric token clip, 0.2 / 0.28 | token-level loss | policy only | default loss (TRL's default) |
| Dr. GRPO (C3) | No: mean only, no std | n/c | token clip | token, constant normaliser | policy (+ reference if β > 0) | length-sensitive outputs such as reports |
| GSPO (C6) | No | not stated in the parts read | sequence-level clip on a length-normalised ratio | sequence | policy | MoE and sequence rewards (contested, C5) |
| CISPO ([2506.13585](https://arxiv.org/abs/2506.13585); C5) | No | No: "There is no KL penalty term in CISPO" | clips the IS weights; every token keeps its gradient | token | policy only | robust default; ScaleRL's choice |
| VAPO ([2504.05118](https://arxiv.org/abs/2504.05118)) | Yes, with fixes for value bias, mixed lengths and sparse reward | n/c | PPO-clip | token (GAE) | policy, critic | when a critic is affordable (60.4 on AIME 2024, Qwen 32B) |
| GMPO ([2507.20673](https://arxiv.org/abs/2507.20673)) | No | n/c | token clip; the geometric mean keeps ratios in "a more stable range" | token (geometric mean) | policy (+ reference) | instability from outlier ratios; custom code |
| SAPO ([2511.20347](https://arxiv.org/abs/2511.20347)) | No | n/c | soft temperature gate instead of a hard clip | sequence-coherent, token-adaptive | policy | MoE; used for Qwen3-VL; TRL `loss_type="sapo"` |
| GDPO (C4) | No | n/a: an advantage normalisation that pairs with any loss | n/a | per-reward group normalisation | policy | multi-term rewards like ours |

**Frameworks for VLM + LoRA RL on one 24 GB GPU** (all checked 2026-12-07):

| Framework | VLM RL | LoRA RL | Evidence for one 24 GB GPU | Algorithms as flags | Published time / memory figures |
|---|---|---|---|---|---|
| TRL `GRPOTrainer`, main 1.20.0.dev0 ([docs](https://huggingface.co/docs/trl/main/en/grpo_trainer), [config source](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_config.py)) | Yes. Tested: Gemma3-4B, LLaVA-NeXT, Qwen2-VL-2B, Qwen2.5-VL-3B, SmolVLM2-2.2B; Qwen3-VL-2B is listed among supported models | Yes: `peft_config`, plus QLoRA via `quantization_config`. Docs advise LoRA on the vision-language projection layers and 4-bit loading to save memory | vLLM can share the training GPU (`vllm_mode="colocate"`, `vllm_gpu_memory_utilization=0.3`, optional sleep mode). Default `beta=0.0`, so no reference model is loaded | `loss_type`: `grpo`, `dr_grpo`, `dapo` (default), `bnpo`, `cispo`, `sapo`, `vespo`. GSPO via `importance_sampling_level="sequence"`; GDPO via `normalize_then_sum`. TIS/MIS correction for vLLM; entropy controls (`top_entropy_quantile`, adaptive entropy) | none published |
| Unsloth ([vision RL docs](https://unsloth.ai/docs/new/vision-reinforcement-learning-vlm-rl), [README](https://github.com/unslothai/unsloth)) | Yes: notebooks for Qwen2.5-VL-7B, Qwen3-VL-8B and Gemma-3-4B; the README lists a Qwen3.5-4B vision GSPO notebook | Yes: LoRA or QLoRA (`load_in_4bit`) | Claims Qwen3-VL-8B RL trains "on a free Colab T4" (16 GB) | GRPO, GSPO, Dr. GRPO | Vendor claims: "90% less VRAM", "15× longer context" and "1.5–2× faster" than FA2 setups; README: Qwen3.5-4B vision GSPO is "2x faster" with "70% less" memory. Limits: with vLLM fast inference the vision layers cannot get LoRA (`finetune_vision_layers=False`); Qwen2.5-VL learned only after about 60 steps |
| EasyR1 ([README](https://github.com/hiyouga/EasyR1)), based on verl | Yes: Qwen2-VL, Qwen2.5-VL, Qwen3-VL | Yes ("LoRA training", e.g. `qwen3_vl_4b_geo3k_grpo_lora.sh`) | Hardware table, marked "estimated": GRPO full BF16 1.5B → 1×24 GB; GRPO LoRA (AMP) 1.5B → 1×12 GB, 3B → 1×24 GB, 7B → 2×32 GB; GRPO full AMP 3B → 4×40 GB | GRPO, DAPO, Reinforce++, RLOO, GSPO, CISPO | memory table only; no time figures |
| verl ([README](https://github.com/volcengine/verl)) | Yes: multimodal RL with Qwen2.5-VL and Kimi-VL | Yes ("Multi-gpu LoRA RL support to save memory"); April 2026: Megatron-backend LoRA and router replay | none stated; built for multi-GPU Ray clusters | PPO, GRPO, GSPO (recipe), ReMax, REINFORCE++, RLOO, DAPO and others | none for one GPU |
| OpenRLHF ([README](https://github.com/OpenRLHF/OpenRLHF)) | Yes since v0.10 (April 2026): VLM RLHF ("VLMs like Qwen3.5") and multi-turn VLM RL | Yes (`--ds.lora.rank`, `--ds.load_in_4bit`) | none stated; Ray + vLLM | PPO, REINFORCE++, REINFORCE++-baseline, GRPO, RLOO; DAPO dynamic filtering and overlong penalty | none for one GPU |

## Checked, not kept

Every abstract page below was opened on 2026-12-07; numbers are from the abstract unless a section is named.

**Origins**
- **PPO**, Schulman et al., preprint 2017, [1707.06347](https://arxiv.org/abs/1707.06347): origin of the clipped ratio used by every method above. Its critic is exactly what we drop.
- **SCST**, Rennie et al., CVPR 2017, [1612.00563](https://arxiv.org/abs/1612.00563): origin of critic-free captioning RL with a greedy-decode baseline. GRPO and RLOO replace that baseline with k sampled reports. Keep SCST as the comparison baseline in experiments.
- **Ren et al. 2017**, [1704.03899](https://arxiv.org/abs/1704.03899) (venue not stated on the arXiv page): source of RL-ACRGNet's policy, value and embedding-reward design. Superseded; see Takeaways.

**Critic-free variants**
- **RLOO**, Ahmadian et al., ACL 2024, [2402.14740](https://arxiv.org/abs/2402.14740) ([ACL Anthology 2024.acl-long.662](https://aclanthology.org/2024.acl-long.662), seen in search results): vanilla REINFORCE beats PPO by 3.2–20.3% in win-rate, and RLOO beats PPO, DPO and RAFT (Sec. 1). Not kept: Dr. GRPO without std scaling gives the same advantage up to scale, and frameworks expose that.
- **REINFORCE++**, Hu et al., preprint, [2501.03262](https://arxiv.org/abs/2501.03262): global-batch advantage normalisation; included in 5 frameworks (C9). Not kept: the idea is covered by `scale_rewards="batch"` and ScaleRL's batch-level normalisation.
- **MiniMax-M1 / CISPO**, MiniMax technical report, [2506.13585](https://arxiv.org/abs/2506.13585): clips the IS weights and has no KL. "CISPO achieves a 2x speedup compared to DAPO" on Qwen2.5-32B (Sec. 1). The model has 456B total / 45.9B active parameters, and its full RL ran on 512 H800s in three weeks for $534,700. Not kept: its evidence is folded into C5.
- **GMPO**, Zhao et al., preprint, [2507.20673](https://arxiv.org/abs/2507.20673): a geometric-mean objective; average Pass@1 up to 4.1% above GRPO at 7B. Not kept: in fewer than 3 frameworks.
- **SAPO**, Gao et al. (Qwen), preprint, [2511.20347](https://arxiv.org/abs/2511.20347): a soft gate instead of a hard clip; used to train Qwen3-VL; available as TRL `loss_type="sapo"`. Not kept: little independent evidence yet. It is our second option for an MoE.
- **GPG**, Chu et al., ICLR 2026, [2504.02546](https://arxiv.org/abs/2504.02546): a minimal policy-gradient baseline. Not kept: not widely included in frameworks.
- **"Tricks or Traps?" (Lite PPO)**, Liu et al., preprint, [2508.08221](https://arxiv.org/abs/2508.08221): "a minimalist combination of two techniques" with the vanilla PPO loss beats GRPO and DAPO. Which two techniques was n/c. Not kept: overlaps C2 and C3.

**Critic-based**
- **VAPO**, Yue et al., preprint, [2504.05118](https://arxiv.org/abs/2504.05118): value-based PPO scoring 60.4 on AIME 2024 with Qwen 32B, more than 10 points above DAPO in identical settings. It reaches the state of the art within 5,000 steps with no crashes. This is the best current case for a learned critic. Not kept: a critic the same size as the policy does not fit our budget.
- **Open-Reasoner-Zero**, Hu et al., preprint, [2503.24290](https://arxiv.org/abs/2503.24290): "vanilla PPO with GAE (λ=1, γ=1) … without any KL regularization" scales on Qwen2.5-32B. Evidence for dropping KL; critic-based.

**MoE and stability**
- **R3 (Rollout Routing Replay)**, Ma et al., ICML 2026, [2510.11370](https://arxiv.org/abs/2510.11370): records the inference engine's routing and replays it in training; beats GSPO and TIS on MoE stability. Hold in reserve for an MoE.
- **DeepSeek-V3.2**, [2512.02556](https://arxiv.org/abs/2512.02556): abstract page opened. Its "Keep Routing" (a routing-replay variant) is known only from C9's Table 5, so the details are UNVERIFIED.
- **Ring-1T**, Ling Team, [2510.18855](https://arxiv.org/abs/2510.18855): the source of masked importance sampling (MIS), which is in 6 frameworks (C9). Not kept: trillion-parameter scale.
- **FP16 vs BF16**, Qi et al., preprint, [2510.26788](https://arxiv.org/abs/2510.26788): BF16 rounding breaks the consistency between training and inference, and switching to FP16 removes the mismatch. Cheap to try, but a single study.

**Analyses of RL with verifiable rewards (RLVR)**
- **Entropy Mechanism**, Cui et al., preprint, [2505.22617](https://arxiv.org/abs/2505.22617): fits R = −a·e^H + b, i.e. performance is bought by spending entropy; proposes Clip-Cov and KL-Cov. Not kept: covered by clip-higher and TRL's entropy controls.
- **"Beyond the 80/20 Rule"**, Wang et al., NeurIPS 2025, [2506.01939](https://arxiv.org/abs/2506.01939): updating only the 20% of tokens with the highest entropy matches full updates on Qwen3-8B and beats them on Qwen3-32B (+11.04 AIME'25, +7.71 AIME'24). Not kept: the gain grows with model size, so little is expected at our scale.
- **1-shot RLVR**, Wang et al., [2504.20571](https://arxiv.org/abs/2504.20571) (venue not on the arXiv page): a single example lifts Qwen2.5-Math-1.5B on MATH500 from 36.0% to 73.6%, matching a 1.2k-example set; an entropy loss helps. Not kept: math only, but it supports using a small, curated RL set.
- **TTRL**, Zuo et al., preprint, [2504.16084](https://arxiv.org/abs/2504.16084): uses a majority vote as the reward on unlabeled test data, raising Qwen-2.5-Math-7B's AIME 2024 pass@1 by about 211%. Not kept: free-text reports have no majority vote.
- **ProRL**, Liu et al. (NVIDIA), preprint, [2505.24864](https://arxiv.org/abs/2505.24864): prolonged RL with KL control and reference resets "consistently outperform[s] base models across a wide range of pass@k". The main counterpoint to C7.
- **Spurious Rewards**, Shao et al., preprint, [2506.10947](https://arxiv.org/abs/2506.10947): random rewards add 21.4 points on MATH-500 for Qwen2.5-Math-7B, against 29.1 for true rewards, through GRPO's clipping bias. The effect depends on the model. Motivates a random-reward control run.
- **NSR (negative-sample reinforcement)**, Zhu et al., NeurIPS 2025, [2506.01347](https://arxiv.org/abs/2506.01347): training only on negative samples improves the whole pass@k spectrum up to k = 256, while positive-only training improves pass@1 but hurts high k.
- **"The Invisible Leash"**, Wu et al., preprint (v5, Oct 2026), [2507.14843](https://arxiv.org/abs/2507.14843): in their framework, which tracks which questions keep a verified solution, "the shrinkage of observed support outweighs its expansion".
- **Overtraining lens**, Yuan et al., preprint (Jun 2026), [2606.15455](https://arxiv.org/abs/2606.15455): restricting updates to problems with zero observed successes lifts Pass@256 above the base model; proposes Bayesian Boundary Gating.
- **Pass@k inversion**, Zhou, preprint (Jul 2026), [2607.20543](https://arxiv.org/abs/2607.20543): ordinary GRPO loses rare correct trajectories on boundary prompts; Per-Problem Base Anchoring keeps them. Single author.
- **"Beyond Sharpening"**, Fan, preprint (Nov 2026), [2611.37158](https://arxiv.org/abs/2611.37158): argues that GRPO's sharpening comes from its own pass@1 objective.

**Off-policy training**
- **"Group-Relative REINFORCE Is Secretly an Off-Policy Algorithm"**, Yao et al., ICLR 2026, [2509.24203](https://arxiv.org/abs/2509.24203): derives a native off-policy reading of group-relative REINFORCE, with two principles: regularise the updates and shape the data distribution. Theory; relevant if we reuse old samples.
- **RFPO**, Xie et al., preprint (Nov 2026), [2611.38446](https://arxiv.org/abs/2611.38446): GRPO "degrades" when batches are reused or rollouts come from a separate engine, and "collapses on coding". It replaces the ratio with reward-weighted maximum likelihood plus z-score advantages, negative samples and a per-token trust region. Too new to adopt.
- **KLPO**, Zhang, preprint (Oct 2026), [2610.08963](https://arxiv.org/abs/2610.08963): anchors the KL term at the sampler and needs no importance weights. Built for asynchronous agents, so not kept.
- **GPPO**, Cai et al., preprint (Oct 2026), [2610.13015](https://arxiv.org/abs/2610.13015): an f-divergence trust-region view that unifies the clipping variants. Theory.

**Scaling**
- **Critical batch size**, Bansal et al., preprint (Dec 2026), [2612.07110](https://arxiv.org/abs/2612.07110): for on-policy GRPO, adding prompts sustains near-linear step savings "to substantially larger batch sizes" than adding generations per prompt. Used in the Takeaways.

**RL for vision-language models**
- **Vision-R1**, Huang et al., ICLR 2026, [2503.06749](https://arxiv.org/abs/2503.06749): 200K cold-start multimodal chain-of-thought examples, then GRPO with Progressive Thinking Suppression Training on 10K math problems; Vision-R1-7B scores 73.5% on MathVista. Not kept: needs a large cold-start set and focuses on math.
- **Visual-RFT**, Liu et al., [2503.01785](https://arxiv.org/abs/2503.01785) (venue not on the arXiv page): verifiable perception rewards (e.g. IoU) with GRPO; +24.3% on one-shot fine-grained classification. Not kept: perception tasks only, though it supports data efficiency.
- **VL-Rethinker**, Wang et al., preprint, [2504.08837](https://arxiv.org/abs/2504.08837): abstract page opened (RL for self-reflection in VLMs). Not kept: math-reasoning focus.
- **GLM-4.1V-Thinking / GLM-4.5V**, V Team technical report, [2507.01006](https://arxiv.org/abs/2507.01006): abstract page opened (scalable RL for multimodal reasoning). Not kept: very large scale; details n/c.
- **MSPO**, Cho et al., preprint (Nov 2026), [2611.32687](https://arxiv.org/abs/2611.32687): trains the vision encoder on its own perception-based advantage instead of the outcome advantage. Relevant only if we unfreeze the encoder.
- **FT-GRPO**, Shapland et al., accepted to EACL 2027 Findings (arXiv comment), [2612.06666](https://arxiv.org/abs/2612.06666): GRPO-trained VLMs can repeat themselves until the generation budget runs out, as attention drifts away from the image. An attention probe used only to break reward ties gives +3.4 in-domain and +2.4 out-of-domain on Qwen3-VL-8B-Thinking. Relevant to repetition in long reports.
- **TARS**, Park et al., preprint (Nov 2026), [2611.37281](https://arxiv.org/abs/2611.37281): GRPO's gains do not reach tail classes; it rescales advantages for under-represented classes. Relevant to rare findings; passed to the medical-RL researcher.

**Text generation**
- **TIAO**, Li et al., preprint (Sep 2026), [2609.16748](https://arxiv.org/abs/2609.16748): weights advantages by token importance for summarization, the closest text-generation analogue to reports. Not kept: early work on one dataset.

**Out of scope (flagged to other researchers)**
- **C-GRPO**, Fayyazi et al., NeurIPS 2026 (arXiv comment), [2611.05591](https://arxiv.org/abs/2611.05591): conformal stopping rules for adaptive rollout budgets, with a finite-sample coverage guarantee. For the conformal-prediction researcher.
- **EditGRPO**: chest X-ray report generation with GRPO, seen only in the EasyR1 README's list of projects. UNVERIFIED and medical-specific; for the medical-RL researcher.

**Other**
- **"What Broke & Why"**, Verma, a 648-page book (Nov 2026), [2611.10844](https://arxiv.org/abs/2611.10844): a practitioner reference on GRPO failures, MoE and rollout engines. Not a study.
- **LPO**, Qu et al. (May 2026), [2605.06139](https://arxiv.org/abs/2605.06139), and **a first-principles survey**, Shen et al. (Jun 2026), [2606.16733](https://arxiv.org/abs/2606.16733): background only.

## Takeaways for the design
- **Algorithm: critic-free, group-relative policy gradient with the 2025 fixes.**
  - Sample a small group of reports per image and normalise each reward term within its group (GDPO, C4).
  - Use the group mean as the baseline, without per-group std scaling (Dr. GRPO, C3).
  - Train with the token-level loss, asymmetric clipping and no KL (DAPO, C2), or with CISPO, which ScaleRL found least sensitive to its clipping setting (C5).
  - In TRL this is a handful of flags: `loss_type="dapo"` or `"cispo"`, `epsilon_high=0.28`, `beta=0.0`, `multi_objective_aggregation="normalize_then_sum"`, `scale_rewards="batch"`.
  - Add images per batch before adding samples per image ([2612.07110](https://arxiv.org/abs/2612.07110)). A group of 4–8 is our choice, not a tested value.
- **Why this beats RL-ACRGNet's off-policy actor–critic:**
  - **Memory:** no value network, which is usually "another model of comparable size" (C1). With `beta=0.0` there is no reference model either, so only the LoRA-adapted policy sits on the GPU.
  - **Bias and variance:** the group mean is a Monte-Carlo baseline from the same image. A learned V(s) on a sparse, sequence-level reward needs dedicated fixes before it competes; VAPO had to address "value model bias, … heterogeneous sequence lengths, and the sparsity of reward signals".
  - **Stability:** training on a stale behaviour policy is a known failure mode ([RFPO](https://arxiv.org/abs/2611.38446)). Current recipes keep any off-policyness bounded and corrected (CISPO, TIS/MIS, ScaleRL's PipelineRL).
  - **Curriculum:** the last-words-to-whole-report curriculum is replaced by prompt-level curricula: retire solved prompts and keep prompts whose groups carry signal (C2, C5).
  - **Inference:** value-guided beam search is not needed. RL already sharpens greedy, single-sample quality (C7), and extra inference compute can go to best-of-n reranking with the reward or the conformal module (our inference).
- **Framework:** on one 24 GB GPU, use TRL `GRPOTrainer` with PEFT (LoRA, or QLoRA if needed) and colocated vLLM; Unsloth on top claims large memory savings.
  - TRL exposes every method above as a flag and already defaults to the DAPO loss with `beta=0.0`.
  - EasyR1 is the alternative for Qwen-VL models: its estimates put 3B LoRA GRPO on 1×24 GB and 1.5B full BF16 GRPO on 1×24 GB, while 7B LoRA needs 2×32 GB.
  - To scale up, move to verl or OpenRLHF (Ray, multi-GPU, router replay for MoE).
  - If the model stays custom (DenseNet + LSTM), a short GRPO/RLOO loop in plain PyTorch is less work than any framework (our inference).
- **MoE:** GSPO's claim to stabilise MoE training is unsettled: ScaleRL's MoE run diverged, R3 beats GSPO, and Qwen moved to SAPO for Qwen3-VL.
  - For a small MoE, start with a sequence-level ratio (the GSPO or SAPO flag in TRL), and run rollout and training in the same engine.
  - Add routing replay (R3, in 5 frameworks) only if a separate inference engine produces the rollouts.
- **What RL can and cannot do:**
  - RL mostly sharpens what the model can already do (C7, Spurious Rewards, Invisible Leash). Prolonged or targeted RL can expand coverage (ProRL, [2606.15455](https://arxiv.org/abs/2606.15455)).
  - Entropy collapse is the main failure mode. Fixes: clip-higher, Clip-Cov/KL-Cov, or updating only high-entropy tokens.
  - KL is now routinely dropped (DAPO, CISPO, Open-Reasoner-Zero, TRL's default), but ProRL keeps KL with reference resets for long runs.
  - TTRL's majority vote does not transfer to free-text reports.
  - So: build a strong SFT or distilled model first, run RL briefly, track entropy and best-of-n, and include a random-reward control run.

### Gaps
- No framework publishes wall-clock time for VLM + LoRA RL on one 24 GB GPU. The only wall-clock figure found is Dr. GRPO's (8 × A100, about one day, 7B, math), and Unsloth's speed and memory figures are relative vendor claims. Time per step must be measured.
- No 2024–2026 RL-algorithm paper tests report-like rewards (BLEU, ROUGE, embedding cosine); all the evidence above comes from math, code or detection. TIAO (summarization) is the closest.
- For July–December 2026, I found many preprints but none yet adopted in three or more frameworks (C9's window ends in June 2026). Search did not surface any H2-2026 technical report from DeepSeek, Qwen, Moonshot, MiniMax or ByteDance Seed, so their 2026 RL details are UNVERIFIED.
- Also UNVERIFIED: DeepSeek-V3.2's "Keep Routing" (known only through C9); the meaning of TRL's `vespo` loss (option name only); EditGRPO; Molt (an NVIDIA framework the OpenRLHF README recommends); the venues of Visual-RFT and 1-shot RLVR. KL usage in GSPO, Dr. GRPO, VAPO, GMPO and SAPO was not checked.
