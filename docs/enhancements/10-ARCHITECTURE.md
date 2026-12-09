# Architecture: Small-Model RL for Chest X-Ray Report Generation

This file is the end-to-end blueprint. It explains what the system does, in what order, why, and how the parts fit. It also explains the jargon used in the code and the papers.

## 1. One-screen summary

1. Take a chest X-ray image from the IU-Xray dataset.
2. Encode the image with a frozen (weights do not change) vision model called RAD-DINO. Save the features (numbers that represent the image) to disk.
3. Feed the features to a small language model (the writer, the model that writes reports). It writes a report.
4. Train the writer in three stages: supervised (SFT, train the model to copy reference reports), rejection-sampling (RFT, generate reports, keep the best, train on them), then reinforcement learning (RL, generate reports, score them, train the model to prefer better ones).
5. In RL, generate several reports per image, score each one with a composite reward, and update the writer so better reports become more likely.
6. Evaluate on a held-out test set with clinical metrics, plus checks that test whether the model truly sees the image.
7. Repeat across seeds and methods. Report mean and standard deviation.

The whole thing runs on one free Kaggle T4 GPU (15 GB memory).

## 2. End-to-end pipeline: step by step

This section walks through every step in the order it runs. Each step says what it does, why, and what the data looks like after it.

### Step 1: Load the dataset and split

**Code**: `smallrl.load_iu(root, split_file)`

- Read `indiana_reports.csv` (reports) and `indiana_projections.csv` (image filenames).
- For each study in the split (train/val/test), pick a frontal view and a lateral view (or a second frontal if no lateral).
- Store each study as `{uid, report, images: [first, second]}`.
- The split has 2,069 train / 296 val / 590 test studies (IU-Xray R2Gen split).

**Why this matters**: The split is fixed. Everyone uses the same test set, so results are comparable.

**Data after**: A dict of lists of study dicts. ~2,955 studies total.

### Step 2: Encode images into features (cached)

**Code**: `smallrl.get_features(splits)` calls `encode_studies()` if no cache exists.

- Load RAD-DINO (a vision transformer trained on chest X-rays). It is frozen: weights do not change.
- For each image: decode PNG, resize, pass through RAD-DINO. Get patch tokens (14x14 grid of 768-dim vectors).
- Pool the 14x14 grid down to 12x12 (adaptive average pooling). This saves memory.
- Store as float16 on CPU. Shape per study: (2 views, 144 patches, 768 dims).
- Save to `features_raddino_p12.pt` on disk. Next run loads from disk.

**Why frozen**: Training the encoder needs far more GPU memory than a T4 has. Freezing it is standard for small-GPU work.

**Why cached**: Encoding 2,955 studies takes minutes. Caching means you only do it once.

**Why pool to 12x12**: The original 14x14 grid is 196 patches. Pooling to 12x12 gives 144 patches. Smaller = less memory in the writer. The pool size (12) is a config knob (`POOL`).

**Data after**: A dict `{uid: tensor(2, 144, 768)}`. ~2,955 entries. Saved to disk.

### Step 3: Build the writer

**Code**: `smallrl.build_writer(sft_dir=None)`

- Load the decoder (e.g., Qwen3-0.6B-Base) in float16 or float32.
- Add LoRA (rank 16, alpha 32) to all linear layers. Only these weights train.
- Create the Writer module: a 2-layer projection (768 -> decoder dim) + view embedding (2 views) + the decoder with LoRA.
- Initialize the view embedding to zeros. (The default N(0,1) init made image tokens 8-33x larger than word vectors, causing fp16 overflow on T4.)
- Normalize image tokens with RMS norm scaled to word-vector magnitude. This keeps fp16 stable.
- Enable gradient checkpointing to save memory (recomputes activations during backward pass).
- If `sft_dir` is given: load the SFT adapter, merge it into the base model, then add a fresh LoRA on top. Freeze the SFT projector and view embedding. The new LoRA is the only trainable part.

**Why LoRA**: Full fine-tuning of a 0.6B model needs ~12 GB of optimizer states. LoRA trains ~1% of the parameters, fitting in 15 GB.

**Why merge SFT then add fresh LoRA**: The merged SFT model becomes the KL reference (frozen). RL trains only the new LoRA. This means the RL model starts from SFT quality and can diverge, but the KL penalty keeps it close.

**Data after**: A Writer model (~600M total params, ~10M trainable). Plus tokenizer and prompt token ids.

### Step 4: Choose the stage

**Code**: `v2.entry.main()` reads `STAGE` env var.

| Stage | What it does | When to use |
|---|---|---|
| `checks` | Six unit checks. No data, no GPU. ~10 seconds. | First thing after code changes. |
| `canary` | End-to-end smoke: features + 1 SFT epoch + 2 RL steps + eval. Measures seconds/RL-step and peak memory. | Before any real run. Sets the budget. |
| `sft` | Supervised fine-tuning. Trains on all training reports. | Once per decoder. |
| `rft` | Rejection-sampling fine-tuning. Needs SFT adapter. | Baseline comparison. |
| `rl` | Group RL. Needs SFT adapter. | Main experiment. |
| `seeds` | Reads all JSON files in output dir. Prints seed table. | After all runs finish. |

### Step 5: SFT (Supervised Fine-Tuning)

**Code**: `smallrl.train_sft()` (called by `v2.drivers.train_sft()`)

- For each epoch:
  - Shuffle training studies.
  - For each batch of `BATCH_SFT` studies:
    - Get features from cache.
    - Tokenize reference reports (teacher forcing: the model sees the reference tokens as input).
    - Compute prefix: project image features + view embedding + prompt tokens.
    - Concatenate prefix with report token embeddings.
    - Forward pass through decoder. Get logits.
    - Compute cross-entropy loss (NLL) between predicted and reference tokens.
    - Backpropagate. Update LoRA + projector weights.
  - After each epoch: compute validation NLL. If it improved, save snapshot. If no improvement for PATIENCE epochs, stop early.
- After training: restore the best snapshot (early stopping).

**Why teacher forcing**: The model learns to predict the next token given the image and all previous tokens. This is standard language model training.

**Why early stopping**: Prevents overfitting. IU-Xray is small (2,069 train studies). The model can memorize.

**Why NLL as the metric**: Lower NLL = the model assigns higher probability to the reference report. A good starting point.

**Data after**: SFT adapter saved to `sft_{decoder}/proj.pt` + LoRA weights. Best validation NLL recorded.

### Step 6: RFT (Rejection-Sampling Fine-Tuning) [optional baseline]

**Code**: `v2.drivers.train_rft()`

- For each batch of training studies:
  - Generate `RFT_SAMPLES` reports per study (sampling, temperature 1.0).
  - Score all reports with the composite reward.
  - Keep the top `RFT_KEEP` fraction (e.g., 50% of 6 = 3 best reports).
  - Create pseudo-labels: each study gets its best generated report.
- Train on the pseudo-labels with SFT (teacher forcing on generated reports, not reference reports).

**Why this matters**: RFT is a simple baseline. If RL does not beat RFT, the paper's claim changes. (Published: RL beats RFT by 10.9 points on held-out test, but RFT recovers only 3.2 of those 10.9.)

**Data after**: RFT adapter saved. Training log records reward per chunk.

### Step 7: RL (Group Reinforcement Learning) [main experiment]

**Code**: `v2.drivers.train_rl()` (v2 version) or `smallrl.train_rl()` (original)

This is the core. Step by step:

1. **Sample studies**: Pick `B_STUDIES` (16) random studies from training set.
2. **Generate reports**: For each study, generate `GROUP` (8) reports by sampling (temperature 1.0). Total = 16 x 8 = 128 reports.
3. **Score**: Run each report through the reward book:
   - Compute per-term scores (chexbert, radgraph, setdist, etc.).
   - Apply stuffing guard (penalty for long reports).
   - Mix terms into one reward per report (gdpo/dara/sum).
4. **Compute advantages**: For each group of 8 reports:
   - Advantage = reward - baseline (group mean or shrinkage baseline).
   - Divide by group std (for grpo/dapo/drgrpo).
   - For SCST: advantage = reward - greedy report's reward.
5. **Filter groups**: Drop groups where all 8 reports got the same reward (zero variance = no learning signal). This is DAPO's dynamic sampling.
6. **Compute old log-probs**: Run the current model on the generated reports to get log-probabilities (no gradient). These are the "old" probabilities for the importance ratio.
7. **Compute reference log-probs**: If the algorithm uses KL penalty (grpo), run the SFT model (adapter disabled) to get reference log-probs.
8. **Optimize**: For each minibatch:
   - Compute new log-probs (with gradient).
   - Compute the clipped surrogate loss (PPO-style).
   - Add KL penalty if applicable.
   - Backpropagate. Update LoRA weights.
9. **Log**: Record reward, length, word count, per-term means, activity, clip fraction, time, memory.

**Why generate 8 reports per image**: Group RL needs multiple samples to compute a relative advantage. Without a group, there is no "better than average."

**Why clip the loss**: Without clipping, one good report could push the model too far. Clipping limits the update size. This is the PPO trick.

**Why KL penalty**: Keeps the RL model close to the SFT model. Prevents the model from forgetting how to write coherent text. Some algorithms (DAPO) drop the KL penalty and rely on clipping alone.

**Data after**: RL adapter saved. Training log with per-step records. Audit curves (reward up, length down = hacking signal).

### Step 8: Generate test reports

**Code**: `smallrl.write_reports()`

- For each test study, generate one report (greedy decoding, no sampling).
- Batch size = EVAL_BATCH (32 studies at a time).
- Output: a list of report strings, one per test study.

**Why greedy**: Evaluation should be deterministic. Sampling would add noise to the metrics.

### Step 9: Evaluate

**Code**: `smallrl.evaluate()` + `v2.evals`

- **Clinical metrics**: CheXbert F1 (micro/macro over 14 labels), RadGraph F1 (partial), GREEN (held-out, never used as reward), RaTEScore.
- **Text metrics**: BLEU-1..4, ROUGE-L, CIDEr, METEOR (if Java is available).
- **Basic stats**: Mean word count, distinct reports, most-common-report rate, copied-train-report rate.
- **Bootstrap CIs**: 1,000 bootstrap resamples for 95% confidence intervals on key metrics.
- **Floor reports**: Evaluate "most common training report" and "nearest training image's report" on the same test set. A model must beat these.

**Why floors**: IU-Xray is small and mostly normal. A model that outputs "no acute cardiopulmonary abnormality" for everything gets a high score. The floor exposes this.

### Step 10: Seeing checks

**Code**: `smallrl.seeing_checks()`

- **Visual benefit**: NLL of the true report with a swapped image minus NLL with the true image. Higher = the model uses the image.
- **Label flip rate**: Generate reports with swapped images. Compare CheXbert labels. If labels change, the model sees the image.
- **Blank image**: Generate a report from all-zero features. If it is distinct, the model is not just memorizing.

**Why this matters**: A model can get high clinical scores by memorizing common reports without looking at the image. These checks expose that.

### Step 11: Save results

**Code**: `v2.entry.main()` writes JSON.

- Save the writer adapter to `OUT_DIR/{name}/`.
- Write `{tag}.json` with all settings, metrics, seeing checks, audit log, and timing.
- Write `{tag}_hyps.json` with the generated reports.
- Print a summary (excluding the full log and test details).

### Step 12: Seed table (after all runs)

**Code**: `v2.entry` with `STAGE=seeds`

- Read every JSON file in the output directory.
- Group by (stage, algo, reward, decoder).
- For each group and each metric: report n, mean, s.d., min, max.
- A difference smaller than the s.d. is not claimed in the paper.

## 3. The data flow

```mermaid
flowchart TD
    A[IU-Xray dataset<br/>images + reports] --> B[load_iu<br/>R2Gen split]
    B --> C[get_features<br/>RAD-DINO encoder, frozen]
    C --> D[Feature cache on disk]
    D --> E[build_writer<br/>decoder + LoRA + projection head]
    E --> F{Stage?}
    F -->|checks| G[Six unit checks<br/>no data, no GPU]
    F -->|canary| H[End-to-end smoke<br/>features + SFT + 2 RL steps + eval]
    F -->|sft| I[Supervised fine-tuning]
    F -->|rft| J[Rejection-sampling fine-tuning]
    F -->|rl| K[Group RL]
    F -->|seeds| L[Seed table from JSON files]
    I --> M[Save writer adapter to disk]
    J --> M
    K --> M
    M --> N[write_reports<br/>generate test reports]
    N --> O[evaluate<br/>clinical + text metrics]
    N --> P[seeing_checks<br/>does it really see?]
    O --> Q[JSON record with settings + results]
    P --> Q
```

## 4. Components

### 4.1 Dataset and split

- **Dataset**: IU-Xray (Indiana University chest X-rays). Each study has one or more images and one radiology report.
- **Split**: R2Gen split (train / val / test), loaded by `smallrl.load_iu()`. The split file is `research/smallrl/data/iu_r2gen_split.json`.
- **Max studies**: A canary sets `MAX_STUDIES=32` to cut the data short for a fast end-to-end test. A full run uses all studies.

### 4.2 Visual encoder (RAD-DINO)

- **What it is**: RAD-DINO, a vision transformer (a neural network for images) trained on chest X-rays. It turns an image into a set of feature vectors (numbers that represent the image).
- **Frozen**: its weights do not change during training. We only use it to extract features (numbers that represent the image).
- **Cached**: features are computed once and saved to disk. This saves GPU time and memory.
- **Why frozen**: Training the encoder would need far more GPU memory than a T4 has. Freezing it is a common trick for small-GPU work.

**Jargon**: "Frozen" means the model's weights do not change during training. "Feature" means a list of numbers that represents the image.

### 4.3 Writer (the model that writes reports)

- **Decoder**: A small language model. Default is Qwen3-0.6B-Base. The smoke test uses SmolLM-135M.
- **LoRA** (Low-Rank Adaptation): a small set of extra weights (an adapter) added on top of the frozen decoder. Only these extra weights train. This keeps memory low.
  - Rank (r) = 16 by default. Higher rank = more capacity, more memory.
- **Projection head**: A small layer that connects the image features to the decoder's input space.
- **Output**: A text report (findings + impression).

**Jargon**: "LoRA" (Low-Rank Adaptation) means you add a tiny trainable matrix instead of changing all the model's weights. "Adapter" is another word for these extra weights. "Decoder" is the part of a language model that generates text word by word.

### 4.4 Scorers (clinical reward and eval)

- **CheXbert**: a model that reads a report and outputs 14 yes/no labels (e.g., cardiomegaly present or absent). Used to compare generated vs. reference reports.
- **RadGraph**: a model that extracts medical entities (findings, anatomy) and relations from a report. Used to compare generated vs. reference reports.
- **Memory-safe choice**: `v2/scorers.py` uses `radgraph` (base) by default, not `radgraph-xl`, because the XL model plus CheXbert plus the writer does not fit a T4 (15 GB).

**Jargon**: "CheXbert" and "RadGraph" are clinical NLP models that turn a free-text report into structured labels. They are used as reward signals and as evaluation metrics.

### 4.5 Reward terms

The reward is a mix of one or more terms. Each term scores a generated report against the reference report.

| Term | What it measures | Source paper |
|---|---|---|
| `setdist` | Set distance between sentences of two reports (Chamfer/Hausdorff over frozen sentence embeddings). Order does not matter. Paraphrases score high. | 2606.00440 |
| `chexbert` | CheXbert label agreement (14 findings) | - |
| `radgraph` | RadGraph entity/relation F1 | - |
| `unigram` | Unigram F1 (word overlap) | - |
| `random` | Random number, deterministic in study id. Control: if RL works on this, the metric is broken. | 2506.10947 |
| `guard` | Penalty for reports much longer than the reference (entity stuffing guard). | 2607.10147 |

### 4.6 Reward mixing

When more than one term is used, they must be combined into one number per report.

| Mode | How it works |
|---|---|
| `sum` | Plain addition. Only valid for one term or for SCST's greedy baseline. |
| `gdpo` | Z-score each term within its group, then add. |
| `dara` | GDPO, then each term scaled by 1/sqrt(activity). A rare term (active in few groups) is not drowned by a dense term. |

**Jargon**: "Group" means the set of reports generated for the same image (e.g., 8 reports per image). "Activity" means how often a term varies across groups. "Z-score" means subtract the mean and divide by the standard deviation.

### 4.7 Advantage rules

In group RL, each report gets a reward. The advantage tells the model how much better or worse a report is compared to the others in its group.

| Rule | What it does | Source |
|---|---|---|
| `scst` | Reward minus the greedy (best single) report's reward | - |
| `rloo` | Reward minus the leave-one-out mean of the other reports | - |
| `grpo` | Reward minus group mean, divided by group std | - |
| `drgrpo` | GRPO without the std division (avoids length inflation) | - |
| `dapo` | GRPO + asymmetric clipping + dynamic sampling (drop zero-variance groups) | - |
| `gspo` | Sequence-level ratio instead of token-level | - |
| `cispo` | Clipped importance sampling | - |
| `shrink` | DAPO loss with a shrinkage baseline (group mean pulled toward batch mean) | 2511.03710 |
| `random` | DAPO loss, random reward (control) | 2506.10947 |

**Jargon**: "Advantage" is the signal that tells the model "this report was better than average." "Group" is the set of reports generated for one image. "Baseline" is the reference point (group mean) subtracted from each reward. "Clipping" limits how much the model can change in one step. "Dynamic sampling" drops groups where all reports got the same reward (no learning signal).

### 4.8 Training stages

```mermaid
flowchart LR
    S1[SFT<br/>Supervised fine-tuning] --> S2[RFT<br/>Rejection-sampling fine-tuning]
    S2 --> S3[RL<br/>Group reinforcement learning]
    S1 --> S3
```

- **SFT (Supervised Fine-Tuning)**: Train the writer to copy reference reports. Standard next-token prediction. This gives a decent starting point.
- **RFT (Rejection-Sampling Fine-Tuning)**: Generate several reports per image, keep the best ones, then train on them (supervised). Simple baseline. Answers "is RL even needed?"
- **RL (Reinforcement Learning)**: Generate several reports per image, score each, update the writer to prefer better reports. The main experiment.

Each stage saves its writer adapter to disk. RFT and RL load the SFT adapter first.

### 4.9 Evaluation

| What | What it measures |
|---|---|
| Clinical metrics | CheXbert F1, RadGraph F1, GREEN (held-out, never used as reward), RaTEScore |
| Text metrics | BLEU, ROUGE, BERTScore |
| Floor reports | "Most common training report" and "nearest training image's report". A model that does not beat these learned nothing. |
| Seeing checks | Visual benefit (swap image), label flip rate, blank-image output. Tests whether the model truly sees the image or just memorizes text. |
| Seed table | Mean, s.d., n, min, max per (stage, algo, reward, decoder). A difference smaller than the s.d. is not claimed. |

**Jargon**: "Floor" is a trivial baseline. If your model cannot beat "always output the most common report," it learned nothing. "Seeing checks" test whether the model uses the image or just the text pattern.

## 5. The RL loop in detail

```mermaid
sequenceDiagram
    participant T as Train set
    participant W as Writer (model)
    participant B as Reward Book
    participant O as Optimizer

    T->>W: Sample B_STUDIES images
    W->>W: Generate GROUP reports per image
    W->>B: Score all reports (composite reward)
    B->>B: Mix terms (gdpo/dara/sum) + stuffing guard
    B->>W: One reward per report
    W->>W: Compute advantages (group mean baseline)
    W->>W: Drop zero-variance groups (DAPO dynamic sampling)
    W->>O: Clipped surrogate loss + backprop
    O->>W: Update LoRA weights
    W->>W: Log audit curves (reward, length, words, per-term, clip frac)
```

Step by step:

1. **Sample**: Pick `B_STUDIES` images from the training set (default 16).
2. **Generate**: For each image, generate `GROUP` reports (default 8). Total = 16 x 8 = 128 reports.
3. **Score**: Run each report through the reward book. Get per-term scores (chexbert, radgraph, setdist, etc.).
4. **Guard**: Apply the stuffing penalty to discourage entity repetition.
5. **Mix**: Combine terms into one reward per report (gdpo, dara, or sum).
6. **Advantages**: Subtract the group mean (or shrinkage baseline). Divide by group std (for grpo/dapo).
7. **Filter**: Drop groups where all reports got the same reward (no learning signal).
8. **Loss**: Clipped surrogate loss. Limits how much the model changes per step.
9. **Update**: Backpropagate and update LoRA weights.
10. **Log**: Record reward, length, word count, per-term means, activity, clip fraction, time, memory.

## 6. What runs on Kaggle

- **GPU**: One T4 (15 GB). Free tier: 30 hours per week.
- **Precision**: fp16 (half precision) to fit everything.
- **Memory management**: Empty the CUDA cache after feature extraction. Use the base RadGraph model, not XL.
- **Batch sizes**: Small (BATCH_SFT=4, B_STUDIES=16, GROUP=8, MICRO=16) to avoid out-of-memory errors.
- **Watcher**: `scripts/kaggle_watch.sh` prints only status changes and exits on timeout. Saves GPU hours.
- **Session tokens**: Save them. Stop the session when not in use.

## 7. Config knobs (environment variables)

Every setting comes from an environment variable. No file is edited between runs. Each result JSON records its settings.

| Variable | Default | What it does |
|---|---|---|
| `STAGE` | canary | Which stage to run: checks, canary, sft, rft, rl, seeds |
| `DECODER` | Qwen3-0.6B-Base | The writer model |
| `ALGO` | dapo | Which RL objective |
| `REWARD` | setdist+chexbert+radgraph | Which reward terms (plus-separated) |
| `MIX` | gdpo | How to mix terms: gdpo, dara, sum |
| `SEED` | 0 | Random seed |
| `PRECISION` | fp32w | fp16, fp32w, or fp32 |
| `MAX_STUDIES` | 0 (all) | Cut the data for a canary |
| `RL_STEPS` | 300 | Number of RL steps |
| `B_STUDIES` | 16 | Images per RL step |
| `GROUP` | 8 | Reports per image |
| `RADGRAPH_MODEL` | radgraph | radgraph (small) or radgraph-xl (needs bigger GPU) |
| `GUARD_LENGTH` | 1.6 | Penalty threshold for long reports |
| `SMOKE` | 0 | 1 = use tiny models and settings for a fast test |

## 8. Dataset statistics

| Property | Value |
|---|---|
| Dataset | IU-Xray (Indiana University chest X-rays) |
| Split | R2Gen (train/val/test) |
| Train studies | 2,069 |
| Val studies | 296 |
| Test studies | 590 |
| Total studies | 2,955 |
| Images per study | 1-2 (frontal + lateral) |
| Report section used | Findings only |
| Image source | raddar/chest-xrays-indiana-university (Kaggle) |
| Split source | R2Gen (HuggingFace, verified 2026-12-08) |
| Image format | PNG, RGB, ~512x512 to ~3000x2500 |
| Report length | ~30-80 words typical |
| Labels | 14 CheXbert findings per report |

**Note**: IU-Xray is small and mostly normal. This is why floor reports and seeing checks are mandatory. A model that outputs "no acute cardiopulmonary abnormality" for everything gets a high score.

## 9. The paper's five contributions

From the counting rule in `3-TECHNIQUE-MATRIX.md`, the paper claims exactly these five things. Anything else is a related-work sentence.

1. **Seven-objective comparison** at fixed data, model, and budget. Seven RL objectives (scst, rloo, grpo, drgrpo, dapo, gspo, cispo) plus two repairs (shrink, random). Measured across seeds with s.d.
2. **Set-distance composite reward** against token F1. Set distance (Chamfer/Hausdorff over sentence embeddings) replaces token F1. Tested on 20 hand-written pairs.
3. **Seeing-vs-wording controls** on every cell. Three controls (V1, V2, V3) that test whether the gain is seeing or wording.
4. **Cost curve per GPU-hour**. Accuracy against GPU-hours, not accuracy alone. This is the paper's cost claim.
5. **Retention audit with a worst-case number**. Held-out general-text NLL plus a fixed instruction set, measured after SFT and after RL. Mean hides the collapse; report the worst.

## 10. Evaluation protocol

### 10.1 The reward firewall

- CheXbert and RadGraph are used as **reward terms** during training.
- GREEN, RaTEScore, and QAScore are used as **headline metrics** only. They are never used as rewards.
- This prevents the model from gaming the metric it is evaluated on.
- The firewall must be stated in the table caption.

### 10.2 Bootstrap confidence intervals

- 1,000 bootstrap resamples (with replacement) on the test set.
- 95% CI reported for CheXbert-F1-micro-14, RadGraph-F1-partial, and BLEU-4.
- The CI shows whether a difference between two methods is real or noise.

### 10.3 Matched-length reporting

- Every headline metric is reported at matched mean length.
- If matched-length scores equal raw scores, the length term is inert and must be removed.
- This stops a length gain from looking like a quality gain.

### 10.4 Floor reports

Two floors every table shows:
1. **Most common training report**: the single most frequent report in the training set, repeated for every test study.
2. **Nearest neighbour**: the training report whose RAD-DINO features are closest (cosine) to the test image.

A model that does not beat both floors learned nothing.

### 10.5 Seeing-vs-wording controls

Three controls that test whether the model truly uses the image:

| Control | What it measures | How |
|---|---|---|
| V1: Visual benefit | Does RL improve seeing or only wording? | NLL of true report with swapped image minus NLL with true image. Higher = uses image. |
| V2: Generation-path assert | Score the token ids the model actually produced | Removes a class of silent bugs. |
| V3: Label flip rate | Do CheXbert labels change when image is swapped? | Generate with swapped images, compare labels. |

### 10.6 Seed budget

- 3 methods x 10 seeds for the ranking (which method is best).
- 7 methods x 1-3 seeds for screening (which methods are worth testing).
- Report mean, s.d., n, min, max per setting.
- A difference smaller than the s.d. is not claimed.

## 11. Comparison with prior work

| Paper | Model size | Method | What we differ on |
|---|---|---|---|
| OraPO (2509.18600) | 3B | GRPO + DPO, fact-entailment reward | We test under 1B. We use set-distance reward. |
| RadHiera (2511.10065) | 3B | GRPO, hierarchical rewards | We test under 1B. We test 7 objectives. |
| EditGRPO (2509.22812) | 3B | GRPO + sentence editing | We test under 1B. We use set-distance. |
| DiTPO (2603.04022) | 3B | Token-weighted GRPO + diversity sampling | We test under 1B. We add shrinkage baseline. |
| UR2-MLLM (2608.22217) | 3B | 3-stage (perception, reasoning, GRPO) | We test under 1B. We focus on the RL objective. |
| MRG-R1 (2512.16145) | 7B | GRPO, CheXbert cosine reward | We test under 1B. We use multi-term reward. |
| REVA-PO (2607.10147) | 7B | GRPO + response-weighted reg + policy reset | We test under 1B. We use set-distance. |
| CXRMate-2 (2604.18967) | 3B | GRPO, composite reward + ARN guard | We test under 1B. We use set-distance + DARA. |
| CARE-X (2608.03890) | 3.8B | DAPO, auxiliary heads + grounding | We test under 1B. We focus on RL objective. |
| BoxMed-RL (2504.18453) | 2B | CoT + spatially verifiable RL | Smallest verified RL run. We go smaller. |
| CheXmate-RRG24/ED | 0.2B | SCST | Predates group-RL family. We test newer methods. |

**The open gap**: no 2025-2026 RL-for-CXR-report paper runs under 1B parameters. The smallest verified RL runs are 2B (BoxMed-RL) and 3B (OraPO, RadHiera, DiTPO, EditGRPO, UR2-MLLM). The sub-1B slot is open.

## 12. The size curve

| Size | Model | Role |
|---|---|---|
| 0.36B | SmolLM-360M or Qwen3-0.6B | Smallest point. May collapse (see 2601.06677: 0.6B specialists collapse). |
| 0.6B | Qwen3-0.6B-Base (default) | Main study point. |
| 1.7B | Qwen3-1.7B or Llama-3.2-1B | Larger point. May need NF4 quantization on T4. |

**Claim**: accuracy against GPU-hours, not accuracy alone. This is the paper's cost claim.

**Risk**: 2601.06677 shows that specialised small models (0.6B) collapse under RL. If ours collapses too, that is a result, not a failure.

## 13. The Kaggle job builder

**Code**: `research/smallrl/kaggle_v2.py`

- Builds a job folder with all source files needed for the run.
- Copies v2 modules + smallrl.py + data split.
- Writes a kernel metadata file with the title matching the slug.
- The user pushes with `kaggle kernels push -p /tmp/job --accelerator NvidiaTeslaT4`.
- All settings come from environment variables in the metadata.

**Important**: the kernel slug must equal the metadata title, or Kaggle renames it.

## 14. Failure modes and how they are handled

| Failure | Cause | Handling |
|---|---|---|
| CUDA out of memory | RadGraph-XL + CheXbert + writer on T4 | Use base RadGraph model (`RADGRAPH_MODEL=radgraph`). Empty CUDA cache after feature extraction. |
| fp16 inf/NaN | Image tokens 8-33x word-vector size | RMS norm on image tokens. View embedding initialized to zeros. |
| Validation NLL is NaN | fp16 overflow during SFT | `PRECISION=fp32w` (fp32 weights, fp16 autocast) or `fp32`. |
| METEOR hangs | pycocoevalcap keeps a lock after failure | Lock release in `nlg_metrics()`. METEOR is optional. |
| Kernel queued forever | No `--accelerator` flag | Always push with `--accelerator NvidiaTeslaT4`. |
| Slug renamed by Kaggle | Title != slug in metadata | Ensure title matches slug. |
| All reports identical | Model collapsed to one output | Floor reports expose this. Seeing checks catch it. |
| Reward rises, quality flat | Reward hacking | Audit curves (reward, length, entity count) show it. Held-out GREEN metric catches it. |

## 15. The conformal bridge (planned)

**Code**: `docs/crrgn/code/conformal_decision.py` (existing, not yet connected)

- Per-class miss control on cached scores (FindingBands).
- Per-site audit of the guarantee (pooled numbers hide violations).
- Graded risk with e-values.
- Report rejection/deferral share, not only validity.
- A gate that rejects everything is valid and useless.

**Status**: Not yet connected to the pipeline. Planned for a later paper.

## 16. Files in this system

| File | Job |
|---|---|
| `research/smallrl/smallrl.py` | The tested engine: data loading, encoder, writer, scorers, metrics, generate, evaluate. |
| `research/smallrl/v2/config.py` | All knobs, read once from the environment. |
| `research/smallrl/v2/rewards.py` | Reward terms, mixing (sum/gdpo/dara), stuffing guard, embedder. |
| `research/smallrl/v2/algos.py` | Advantage rules (7 objectives + shrink + random), loss shapes. |
| `research/smallrl/v2/drivers.py` | SFT, RFT, RL training loops with audit curves. |
| `research/smallrl/v2/evals.py` | Metrics, floors, seeing checks, seed table. |
| `research/smallrl/v2/checks.py` | Six unit checks, no data, no GPU. |
| `research/smallrl/v2/scorers.py` | Clinical scorers with memory-safe RadGraph choice. |
| `research/smallrl/v2/entry.py` | One stage per run. Entry point. |
| `research/smallrl/kaggle_v2.py` | Builds a Kaggle job folder. |
| `scripts/kaggle_watch.sh` | Watches a Kaggle kernel, prints only status changes. |
| `scripts/build_kb.py` | Generates the paper inventory from research logs. |

## 17. What is NOT in this system (yet)

These are planned but not coded. See `9-ROADMAP-PIPELINE.md` for the full list.

1. DPO and KTO baselines.
2. Contrastive decoding and section forcing.
3. Retention audit (worst-1 drop).
4. Omission-aware labels.
5. Adapter merge / checkpoint soup.
6. QA-style primary metric.
7. Conformal bridge to `docs/crrgn/code/conformal_decision.py`.
8. Negation reward.
9. Laterality reward.
10. RL over controlled vocabulary.