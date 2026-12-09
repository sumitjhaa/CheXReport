# RL-ACRGNet, explained

> **Paper:** Yogesh Kumar Meena, Saurabh Agarwal, K. V. Arya. *RL-ACRGNet: Reinforcement Learning-Based Chest Radiology Report Generation Network.* **arXiv:[2606.02035](https://arxiv.org/abs/2606.02035)**, June 2026, submitted to IEEE.
> **In this folder:** [`paper.pdf`](paper.pdf) (arXiv v1, CC BY 4.0) · [`figures/`](figures/) · [`code/`](code/): no public code exists ([SOURCE](code/SOURCE.md)); §9 lists what you would need to build it.
>
> **In one sentence:** a CNN–LSTM that writes chest X-ray reports. It is first trained to copy radiologists word by word, then fine-tuned with actor–critic reinforcement learning so that *whole* reports score well on image–text agreement and on BLEU / METEOR / ROUGE-L.

This is the third step in the same group's work. [MultiFusionNet](../1-multifusionnet/EXPLAINED.md) and [CNN-O-ELMNet](../2-cnn-o-elmnet/EXPLAINED.md) say *which* disease; RL-ACRGNet tries to describe the image *in words*, as a radiologist's report would. General terms (LSTM, beam search, BLEU, policy, advantage …) are in [GLOSSARY.md](../../GLOSSARY.md), §5 and §6.

---

## 1. TL;DR

- **Problem.** Writing reports is slow. Models trained word by word write fluent but generic text, and they never optimise the report *as a whole*.
- **Idea.** An encoder–decoder (DenseNet → two LSTMs + multi-head attention) combined with the three-network RL framework of Ren et al. (CVPR 2017):
  - a **policy** network that writes,
  - a **value** network that predicts how good the finished report will be,
  - a **reward** network that scores how well the report matches the image, plus a score from NLP metrics.
  It trains in two phases, then uses beam search guided by the value network.
- **Results.**

  | Dataset | BLEU-4 | METEOR | ROUGE-L | Verdict |
  |---|---:|---:|---:|---|
  | IU-Xray | 0.276 | 0.384 | 0.518 | Best on every metric in its comparison table |
  | MIMIC-CXR | 0.124 | 0.164 | 0.274 | Mixed |

- **Catch.** The reward contains the very metrics used for evaluation, there is no clinical-accuracy metric, and several details are inconsistent (backbone size, the "percent" gains).

---

## 2. Jargon this paper introduces

| Term | What it means here |
|---|---|
| **ACRGS** | Automatic chest X-ray report generation system. |
| **Policy network q<sub>π</sub>** | **The writer.** CNN<sub>q</sub> encodes the image; RNN<sub>q</sub> (an LSTM) gives a probability for every possible next word, given the image and the words so far. |
| **Value network V<sub>θ</sub>** | **The forecaster.** CNN<sub>v</sub> and RNN<sub>v</sub> read the image and a *partial* report; MLP<sub>v</sub> predicts the reward the finished report will get. |
| **Reward network** | **The grader.** CNN<sub>r</sub> (frozen) and RNN<sub>r</sub> map an image and a report into one shared space. How close they land there is reward r<sub>1</sub>. |
| **Visual–semantic embedding** | That shared vector space, where an image and a report describing it end up close together. |
| **lml(·)** | The linear layer that maps image features into the shared space. |
| **Bidirectional ranking loss** | Trains the shared space: a true image–report pair must score higher, by a margin γ, than a mismatched pair. This must hold both ways (image → wrong report, report → wrong image). |
| **r<sub>1</sub>, r<sub>2</sub>, r** | r<sub>1</sub> = image–report similarity. r<sub>2</sub> = weighted BLEU / ROUGE-L / METEOR against the reference report. r = r<sub>1</sub> + r<sub>2</sub>. |
| **Lookahead inference** | Beam search that ranks candidate next words using both the policy (likely *now*) and the value network (good *in the end*). |
| **BASE, BASE+RL** | Ablation variants: the supervised CNN–RNN alone; the same plus RL fine-tuning, with or without attention. |
| **Notation traps** | The paper writes *b* for an action and uses *r* for both the **state** and the **reward**. The subscripts shift too. The text calls the policy's parts CNN<sub>q</sub> / RNN<sub>q</sub>, but Fig. 2 labels them CNN<sub>p</sub> / RNN<sub>p</sub>. The text then uses CNN<sub>p</sub> / RNN<sub>p</sub> for the *value* network, which Fig. 3 labels CNN<sub>v</sub> / RNN<sub>v</sub>. These notes follow the text for the policy and the figure for the value network. |

---

## 3. The problem

Report generation looks like image captioning, but it is harder:

- **Long text.** A report is several sentences, not one caption.
- **Mostly boilerplate.** Most sentences describe normal findings ("heart size is normal"), and the abnormal finding that matters is rare.
- **Exposure bias.** Standard training uses *teacher forcing*: the decoder always sees the true previous word. When it writes alone, it has to live with its own mistakes, which it never practised.
- **The objective doesn't match the goal.** Cross-entropy rewards each next word separately. What we actually care about is the *whole* report: overall similarity to the reference and clinical correctness.

Reinforcement learning fixes the last two by letting the model write complete reports and learn from a score given to the whole report.

### What came before

The related-work section sorts earlier report generators into families:

- **CNN–RNN.** Jing et al. (2018) first predict medical tags, then write with co-attention and a hierarchical LSTM; the paper notes their limited vocabulary. TieNet pairs disease classification with report writing. Other work retrieves topic words, or uses a memory network.
- **CNN–RNN + RL**, RL-ACRGNet's own family:
  - HRGR-Agent (Li et al., 2018) decides, sentence by sentence, whether to copy a stored sentence or generate a new one.
  - Liu et al. (2019) use RL rewards aimed at clinical accuracy as well as CIDEr.
  - Other work uses several cooperating agents, or adversarial training.
- **Transformers.** Xiong et al. (2019) tune a transformer for CIDEr with RL. Variants add relational memory (R2Gen) or conditioning.
- **Recent captioning-style models:** CvT + DistilGPT2, and ChestX-Transcribe (a Swin Transformer + DistilGPT).

**The gap they claim:** a flexible CNN–RNN–RL model that learns how images and text relate, and writes full reports for different X-ray views.

---

## 4. The big idea

**Analogy: a reporting room with three people.**

- **The junior radiologist** (the policy) dictates a report word by word.
- **The senior** (the value network) glances at a half-finished report and predicts how good it will turn out.
- **The examiner** (the reward network plus the metrics) grades the finished report against the image and the reference report.

Training happens in two phases:

1. **Phase 1:** each of the three learns their role separately.
2. **Phase 2:** the junior practises with the senior's feedback. At first the junior only finishes the *last few words* of real reports, then longer and longer endings, and finally whole reports.

```mermaid
flowchart LR
    subgraph AG["Agent"]
        P["Policy network<br/>(writer)"]
        V["Value network<br/>(forecaster)"]
    end
    S["Environment<br/>X-ray + words so far"]
    G["Reward<br/>r1: image–report match<br/>+ r2: BLEU / ROUGE-L / METEOR"]
    A["Advantage<br/>r − predicted value"]
    P -- "next word" --> S
    S -- "state" --> P
    S -- "state" --> V
    S -- "finished report" --> G
    G --> A
    V --> A
    A -- "update" --> P
    A -- "update" --> V
```

**Where the design comes from.** The policy / value / reward trio, the ranking loss, curriculum learning and lookahead inference all come from **Ren et al., "Deep Reinforcement Learning-based Image Captioning with Embedding Reward" (CVPR 2017)**, which the paper cites as [16]. RL-ACRGNet brings that framework to chest X-rays and adds three things: the metric reward r<sub>2</sub>, the DenseNet + two-LSTM + attention architecture, and an off-policy training phase.

---

## 5. How it works, step by step

### 5.1 The base captioner (CNN–RNN, Fig. 1)

![Fig. 1: CNN-RNN network](figures/fig1-cnn-rnn.png)
*Fig. 1 of the paper: the CNN encodes the X-ray, the text passes through an embedding and two LSTMs, and an attention layer combines the two. Figures © the authors, CC BY 4.0.*

```
X-ray ─► DenseNet (ImageNet, frozen) ─► global average pool ─► visual vector (paper: 1,536 numbers, computed once and cached)
                                                                    │
report so far ─► tokens (top 1,004 words, <unk>, startseq) ─► word embeddings ─► LSTM-I (256) ─► LSTM-II (512)
                                                                    │                                   │
                                                                    └──────► multi-head attention ◄─────┘
                                                                                     │
                                                       dense layers + dropout ─► softmax over 1,004 words ─► next word
```

### 5.2 The policy network: the writer (Fig. 2, Eqs. 1–4)

![Fig. 2: policy network](figures/fig2-policy-network.png)

| Equation | In words |
|---|---|
| i<sub>0</sub> = M<sub>i,v</sub> · CNN<sub>q</sub>(I) | The image is projected into the LSTM's input space and fed in as its very first input. |
| z<sub>t</sub> = RNN<sub>q</sub>(z<sub>t−1</sub>, i<sub>t</sub>) | At each step the LSTM updates its memory using the latest input. |
| i<sub>t</sub> = φ(s<sub>t−1</sub>) | That input is the embedding of the previous word. |
| π(b<sub>t</sub> \| r<sub>t</sub>) = ϕ(z<sub>t</sub>) | The memory is turned into a probability for every word in the vocabulary. The chosen word is the action. |

### 5.3 The value network: the forecaster (Fig. 3, Eq. 5)

![Fig. 3: value network](figures/fig3-value-network.png)

V(state) ≈ the expected final reward, given the image and a partial report, if the policy finishes it (Eq. 5). The CNN encodes the image, the RNN encodes the partial report, and an MLP combines the two into one number. It is trained with mean squared error against the rewards that reports actually receive.

### 5.4 The reward network: the grader (Fig. 4, Eqs. 6–9)

![Fig. 4: reward network](figures/fig4-reward-network.png)

**Training the grader (Eq. 6, bidirectional ranking loss).** Take a batch of true image–report pairs (k, C). For each pair:

- the true report must be closer to its image than any *other* report C⁻ in the batch is, by at least a margin γ;
- the true image must be closer to its report than any other image k⁻ is, by at least γ.

Every violation costs max(0, γ − true score + wrong score). CNN<sub>r</sub> stays frozen; RNN<sub>r</sub> and lml(·) learn.

**The reward for a generated report C, given image features k\*:**

- **r<sub>1</sub>** = cos( lml(k\*), h<sub>T</sub>(C) ), the cosine similarity in the shared space (Eq. 7). It asks: does this text *describe this image*?
- **r<sub>2</sub>** = 0.175·BLEU-1 + 0.075·BLEU-2 + 0.075·BLEU-3 + 0.175·BLEU-4 + 0.2·ROUGE-L + 0.3·METEOR, each measured against the reference report (Eq. 8, with the weights from §IV-E). It asks: does this text *read like the radiologist's*? The weights sum to 1. Eq. 8 also shows an extra factor of 1/6, which the text never applies.
- **r = r<sub>1</sub> + r<sub>2</sub>** (Eq. 9).

#### r<sub>2</sub> by hand

A simplified example: one sentence, exact word matches only. Real toolkits pool counts over the whole test set, and METEOR also matches word stems and synonyms.

**Reference:** *the heart is normal in size there is no pleural effusion*

| Candidate | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | METEOR | **r<sub>2</sub>** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A**, right but reworded: *the heart is normal in size no pleural effusion is seen* | 0.909 | 0.798 | 0.707 | 0.603 | 0.818 | 0.897 | **0.810** |
| **B**, wrong (an effusion instead of none): *the heart is normal in size there is a pleural effusion* | 0.909 | 0.853 | 0.786 | 0.742 | 0.909 | 0.905 | **0.865** |

**B reverses the key finding and still scores higher.** It changes one word and keeps more of the reference's word order. A tells the truth in different words.

Where A's BLEU numbers come from:
- 10 of its 11 words appear in the reference (1-grams);
- 7 of its 10 word pairs (2-grams);
- 5 of its 9 triples (3-grams);
- 3 of its 8 four-word runs (4-grams).

BLEU-4 is the geometric mean of those four rates: (10/11 · 7/10 · 5/9 · 3/8)<sup>¼</sup> = 0.603. Both candidates are as long as the reference, so there is no brevity penalty.

### 5.5 Training in two phases

```mermaid
flowchart TD
    subgraph P1["Phase 1: train each network on its own"]
        A1["Policy: cross-entropy (Eq. 10)<br/>lr 1e-4 · batch 256 · ~100k steps"]
        A2["Reward network: ranking loss (Eq. 6)<br/>lr 1e-6 · batch 128 · ~50k steps · final loss 0.4"]
        A3["Value network: MSE to rewards<br/>lr 1e-5 · batch 128 · ~50k steps · final loss 0.04"]
    end
    subgraph P2["Phase 2: train policy and value together"]
        B1["Off-policy actor–critic<br/>an older policy picks the words,<br/>the current policy learns"]
        B2["Curriculum: RL on the last few words first,<br/>then longer endings, then whole reports"]
    end
    A1 --> A3
    A2 --> A3
    A3 --> B1
    B1 --- B2
```

All of it uses the Adam optimiser. The phase-2 update, as the paper describes it:

```
advantage   A = r − V(state)            "how much better than expected did this report turn out?"
actor loss    = − log π(chosen word | state) · A     A > 0: make that word more likely
critic loss   = A²                                    teach the forecaster to predict better
total loss    = actor loss + critic loss
```

- **Why curriculum?** If the model starts by writing whole reports, it makes dozens of uncertain choices before any reward arrives, so the learning signal is very noisy. Finishing only the last few words means only a few choices, which gives a clean signal. The model then extends its reach step by step.
- **Why off-policy?** The words are chosen by an *older* copy of the policy (the behaviour policy) while the *current* copy learns. This makes training more stable. The paper doesn't say how often the old copy is refreshed or whether it corrects for the mismatch between the two (for example with importance weights).

### 5.6 Writing a report: lookahead beam search

```
start: the X-ray features + startseq
repeat until endseq or the maximum length:
   1. the policy proposes next words for each of the B partial reports in the beam
   2. keep the B most probable candidates                  (local: "likely next word")
   3. score each candidate's continuation with the value network   (global: "leads to a good report")
   4. keep the best B overall
```

Ren et al. combine the two scores as λ·log π + (1 − λ)·V. The RL-ACRGNet paper gives neither its formula nor the beam size B.

---

## 6. Data and training

| | |
|---|---|
| **IU-Xray** | Indiana University: 7,470 images (PA + lateral) and 3,955 reports |
| **MIMIC-CXR** | Beth Israel Deaconess: 473,057 images and 206,563 reports |
| **Splits / pre-processing** | Follow Nguyen et al. 2021 ([arXiv:2108.12126](https://arxiv.org/abs/2108.12126)) |
| **Text** | `startseq` / `endseq` added to every report; the 1,004 most frequent words kept, the rest → `<unk>` |
| **Image features** | DenseNet via Keras Applications → GAP → a 1,536-long vector, computed once and stored |
| **Optimiser** | Adam throughout; learning rates and batch sizes as in §5.5 |
| **Not reported** | Which DenseNet; image size; how PA and lateral views are combined; beam size B; λ; margin γ; the curriculum schedule; maximum report length; number of attention heads; dropout rate |

---

## 7. Results

**Table I: comparison with published methods** (higher is better):

| Dataset | Method | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L |
|---|---|---:|---:|---:|---:|---:|---:|
| IU-Xray | AdaAttn | 0.478 | 0.314 | 0.224 | 0.166 | 0.203 | 0.390 |
| | METransformer | 0.483 | 0.322 | 0.228 | 0.172 | 0.192 | 0.380 |
| | R2Gen | 0.429 | 0.307 | 0.232 | 0.179 | 0.195 | 0.426 |
| | "DenseNet with RL" (HRGR-Agent, Li et al. 2018) | 0.438 | 0.298 | 0.208 | 0.151 | 0.322 | 0.414 |
| | PPKED | 0.491 | 0.321 | 0.241 | 0.155 | 0.149 | 0.377 |
| | PureT | 0.496 | 0.319 | 0.241 | 0.175 | – | 0.377 |
| | KiUT | 0.525 | 0.360 | 0.251 | 0.185 | 0.242 | 0.409 |
| | **RL-ACRGNet** | **0.592** | **0.447** | **0.387** | **0.276** | **0.384** | **0.518** |
| MIMIC-CXR | AdaAttn | 0.299 | 0.185 | 0.124 | 0.088 | 0.118 | 0.266 |
| | METransformer | 0.386 | 0.250 | 0.169 | **0.124** | 0.152 | **0.291** |
| | R2Gen | 0.352 | 0.218 | 0.145 | 0.103 | 0.142 | 0.277 |
| | "DenseNet with RL" | 0.348 | 0.237 | 0.135 | 0.114 | 0.146 | 0.268 |
| | PPKED | 0.360 | 0.224 | 0.149 | 0.106 | 0.149 | 0.284 |
| | PureT | 0.351 | 0.223 | 0.157 | 0.118 | – | 0.287 |
| | KiUT | 0.393 | 0.243 | 0.159 | 0.113 | 0.160 | 0.285 |
| | **RL-ACRGNet** | **0.401** | **0.258** | **0.171** | **0.124** | **0.164** | 0.274 |

**Who the baselines are**, from the paper's reference list:

| Baseline | Reference | What it is |
|---|---|---|
| AdaAttn | Lu et al., CVPR 2017 | A *general* image-captioning model, not built for radiology. A "visual sentinel" lets it decide when to look at the image. |
| METransformer | Wang et al., CVPR 2023 | A report-writing transformer with several learnable "expert" tokens. |
| R2Gen | Chen et al., 2020 | A transformer with a memory that records patterns shared across reports. |
| "DenseNet with RL" | Li et al., NeurIPS 2018 (HRGR-Agent) | An RL agent that either copies a template sentence or generates a new one. |
| PPKED | Liu et al., CVPR 2021 | Explores and distils "posterior" knowledge (what this image shows) and "prior" knowledge (medical knowledge and past reports). |
| PureT | Wang et al., IEEE TMI 2022 | A transformer-only report generator trained against several criteria. |
| KiUT | Huang et al., CVPR 2023 | A U-shaped transformer with injected clinical knowledge. |

**Table II: ablation:**

| Variant | IU B-4 | IU METEOR | IU ROUGE-L | MIMIC B-4 | MIMIC METEOR | MIMIC ROUGE-L |
|---|---:|---:|---:|---:|---:|---:|
| BASE (supervised CNN–RNN) | 0.114 | 0.247 | 0.358 | 0.089 | 0.135 | 0.248 |
| BASE + RL, no attention | **0.287** | **0.389** | 0.512 | 0.121 | 0.159 | 0.270 |
| BASE + RL + attention (final) | 0.276 | 0.384 | **0.518** | **0.124** | **0.164** | **0.274** |

How to read it:

- **RL does almost all the work.** On IU-Xray, BLEU-4 goes from 0.114 to 0.287 with RL alone.
- **Attention adds little.** On IU-Xray it slightly *lowers* BLEU-2/3/4 and METEOR, and raises only BLEU-1 and ROUGE-L.
- **IU-Xray:** best on every metric. BLEU-4 is 0.276 against 0.185 for the next best (KiUT), a very large jump for this benchmark.
- **MIMIC-CXR:** best BLEU-1/2/3 (BLEU-3 only by Table I's number; see §8) and METEOR; ties METransformer on BLEU-4; ROUGE-L is below five of the seven baselines.

![Fig. 5: qualitative results](figures/fig5-qualitative-results.png)
*Fig. 5 of the paper: X-ray, Grad-CAM heat map, the heat map split into chest zones, the reference report, the generated report, and the predicted disease tag and location.*

---

## 8. Reading it critically

### What the authors say themselves

- **Limitations:** possible bias in the training data, and the model is hard to interpret. The authors call for "rigorous clinical validation".
- **Future work:** evaluation with "greater emphasis on clinical relevance and efficacy". That is the clinical metric item 3 below says is missing.

### What else to watch for

1. **The "percent" gains are really fractions.** The paper says "+0.47% BLEU-4" over HRGR-Agent [50]. In fact BLEU-4 goes from 0.151 to 0.276: +0.125 absolute, or **+83%** relative to the old score. Four of the paper's five "gains" (BLEU-2, BLEU-3, BLEU-4, METEOR) match (new − old) / new, a fraction of the *new* score, computed with the **no-attention** variant's scores from Table II rather than the final model's. For BLEU-4: (0.287 − 0.151) / 0.287 = 0.47. The abstract's "ROUGE-L (0.518)" is the score itself, not a gain.
2. **"Better than everything on MIMIC-CXR except METransformer's ROUGE-L" is not quite true.** The 0.274 is also below R2Gen, PPKED, PureT and KiUT. And Table II gives the final model's MIMIC-CXR BLEU-3 as 0.164, not Table I's 0.171. With 0.164, METransformer (0.169) is ahead on BLEU-3 too.
3. **It is taught to the test.** r<sub>2</sub> directly rewards BLEU / ROUGE-L / METEOR against the reference, and the same metrics are used for evaluation, so rising scores are expected. They don't show that the reports are *clinically* right, and no clinical metric (such as CheXpert-label F1) is reported. Fig. 5, row 1: the reference says "markedly enlarged cardiac silhouette", while the generated report starts "Bilateral lung fields are clear" and mentions enlargement only "at right heart border". §5.4 works through an example in which a report with the opposite finding scores higher.
4. **IU-Xray is small and formulaic** (3,955 reports). N-gram metrics there reward reproducing common phrasings.
5. **The backbone doesn't match its description.** A feature size of 1,536 fits no standard DenseNet (DenseNet-121 gives 1,024, DenseNet-169 gives 1,664, DenseNet-201 gives 1,920). The introduction's description (kernels from 1×1 to 7×7, grouping from none to depth-wise) doesn't describe DenseNet either. Several other Keras Applications models do output 1,536 numbers, for example EfficientNet-B3, Inception-ResNet-v2 and ConvNeXt-Large (which is built from 7×7 depth-wise convolutions). Which encoder was really used is unclear.
6. **"Epochs" are probably steps.** 100,000 full passes over the data would mean hundreds of millions of training examples on IU-Xray and tens of billions on MIMIC-CXR. These are almost certainly iterations (batches).
7. **The conclusion describes a different model.** It mentions a sentence-level hierarchical decoder and "discriminators" trained by maximum likelihood, neither of which appears in the method section.
8. **Fig. 5's extra outputs are barely explained.**
   - **Location:** it comes from splitting a Grad-CAM heat map into six regions. The results section describes this in two sentences and doesn't say which network the heat map is computed from.
   - **Disease tag:** nothing in the method produces it.
   - **Names:** the figure's locations ("LLL", "RML", "LML") are lobe-style names, but the text calls the six regions LUC, LMC, LLC, RUC, RMC and RLC. And "LML" can't be a lobe, because the left lung has no middle lobe ([picture](../../figures/lobes-vs-zones.svg)).
9. **The comparison may not be like-for-like.** The baselines' numbers presumably come from their own papers, with their own splits and pre-processing. Only RL-ACRGNet is stated to follow Nguyen et al.'s splits.
10. **Details needed to reproduce it are missing:** the off-policy specifics, the lookahead weighting, and everything listed under "Not reported" in §6.
11. **CIDEr is promised but never reported.** §IV-A lists CIDEr among the evaluation metrics, but neither table includes it.
12. **Our reproduction does not reach its numbers.** On a Kaggle T4, RL beat BASE and attention helped, but the final BLEU-4 was 0.172, not 0.276, and its METEOR matches a non-standard implementation. See [REPRODUCED](REPRODUCED.md).

---

## 9. Code map

**No public code exists** (see [SOURCE](code/SOURCE.md)). If you build it in this repo, here is everything the paper fixes and everything you must decide yourself:

| Component | What the paper specifies | What you must decide |
|---|---|---|
| Image encoder | DenseNet from Keras Applications, ImageNet weights, frozen; GAP → 1,536 features, cached | Which DenseNet (1,536 matches none of them); input size; how to combine PA and lateral views |
| Tokeniser | Top 1,004 words + `<unk>`; `startseq` / `endseq` | Lower-casing, punctuation, maximum length |
| Decoder (policy) | Pre-trained word embeddings → LSTM 256 → LSTM 512 (tanh) → multi-head attention with the visual features → dense + dropout → softmax | Which embeddings (GloVe? trained from scratch?); number of heads; dropout rate |
| Policy pre-training | Cross-entropy; Adam, lr 1e-4, batch 256, ~100k steps | – |
| Reward network | Frozen CNN<sub>r</sub>; RNN<sub>r</sub> + linear lml(·); bidirectional ranking loss; lr 1e-6, batch 128, ~50k steps | Margin γ; size of the shared space; how negatives are sampled (a common choice is the other pairs in the same batch) |
| r<sub>2</sub> | 0.175·B1 + 0.075·B2 + 0.075·B3 + 0.175·B4 + 0.2·ROUGE-L + 0.3·METEOR | Whether to apply Eq. 8's 1/6; which metric implementation (e.g. `pycocoevalcap`) |
| Value network | CNN<sub>v</sub> + RNN<sub>v</sub> + MLP<sub>v</sub>; MSE; lr 1e-5, batch 128, ~50k steps | Layer sizes; how many partial reports to sample per image |
| RL phase | Off-policy actor–critic: A = r − V, actor loss −log π · A, critic loss A²; curriculum from the last few words up to whole reports | How often to refresh the behaviour policy; the curriculum schedule; learning rates |
| Inference | Beam search of size B with value lookahead | B and λ |
| Data | IU-Xray and MIMIC-CXR with Nguyen et al.'s splits | – |

---

## 10. Check yourself

<details><summary>1. Why can't cross-entropy training alone optimise BLEU?</summary>

Cross-entropy scores each next word separately, with the true previous words given (teacher forcing). BLEU scores the whole generated text, and computing it involves discrete choices that can't be differentiated. RL can optimise any score of the finished report, because it needs only the score, not its gradient.
</details>

<details><summary>2. What does the value network predict, and why is it useful when writing a report?</summary>

It predicts the final reward from a *partial* report. During beam search it acts as lookahead: it keeps candidates that will lead to a good report, not just the ones whose next word is most likely.
</details>

<details><summary>3. Explain the bidirectional ranking loss with a batch of three image–report pairs.</summary>

For image 1, report 1 must score higher than reports 2 and 3 by a margin γ. For report 1, image 1 must score higher than images 2 and 3 by γ. Repeat for pairs 2 and 3, and add up every max(0, γ − true + wrong) violation.
</details>

<details><summary>4. The reward includes BLEU-4. Why should a big BLEU-4 gain make you cautious?</summary>

The model was trained to maximise that very number. It can learn to reproduce the reference reports' wording (often boilerplate) without getting the findings right. A separate, clinical metric is needed to show real improvement.
</details>

<details><summary>5. A finished report gets r = 0.9 and the value network had predicted V = 0.6. What happens to the words chosen?</summary>

The advantage is A = 0.9 − 0.6 = +0.3 > 0, so the actor update makes those word choices more likely. The critic update (A² = 0.09) moves V's prediction towards 0.9.
</details>
