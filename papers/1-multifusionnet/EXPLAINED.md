# MultiFusionNet, explained

> **Paper:** Saurabh Agarwal, K. V. Arya, Yogesh Kumar Meena. *MultiFusionNet: multilayer multimodal fusion of deep neural networks for chest X-ray image classification.* **Soft Computing**, 2024. [doi:10.1007/s00500-024-09901-x](https://doi.org/10.1007/s00500-024-09901-x)
> **In this folder:** [`paper.pdf`](paper.pdf) is the arXiv preprint ([2401.00728](https://arxiv.org/abs/2401.00728), CC BY 4.0), which may differ slightly from the published version · [`figures/`](figures/) · [`code/`](code/), the official code ([SOURCE](code/SOURCE.md))
>
> **In one sentence:** take two pre-trained CNNs, pull features from several depths of each (not just the last layer), resize them so they fit together, and combine everything to classify a chest X-ray as COVID-19, pneumonia or normal.

General terms (CNN, feature map, pooling, transfer learning, …) are explained in [GLOSSARY.md](../../GLOSSARY.md). This file defines only the terms the paper itself introduces.

---

## 1. TL;DR

- **Problem.** Ordinary CNN classifiers decide from the last layer only. Detail that earlier layers captured may be lost along the way.
- **Idea.** Fuse feature maps from **several depths** (multilayer) of **two different CNNs**, ResNet50V2 and InceptionV3 (which the paper calls "multimodal"). A small resizing module, **FDSFM**, makes maps of different sizes stackable.
- **Result.** 97.21% (3-class) and 99.60% (2-class) accuracy on the authors' merged 21,272-image dataset, Cov-Pneum. Each ingredient adds 1–3 points in their ablation.
- **Catch.** Both backbones are frozen, so 16.0 M parameters are trained, but every prediction still runs 61.4 M. The released code contains only the ResNet half.

---

## 2. Jargon this paper introduces

| Term | What it means here |
|---|---|
| **Multilayer fusion** | Combining feature maps taken from several depths of the **same** network. Also called layer-wise fusion. |
| **Multimodal fusion** | Here: combining two **different CNN architectures** that look at the same image. Also called model-wise fusion. ⚠️ Elsewhere, "multimodal" usually means different *kinds of data* (image + text, X-ray + blood test). Read it as **multi-model**. |
| **Single-layer fusion** | Fusing only the final outputs of each network (sub-model M3). |
| **Early fusion** | Merging features *before* the classifier decides. The opposite, late fusion, merges the decisions of separate classifiers. |
| **FDSFM** | *Fusion of Different-Sized Feature Maps*: max-pool each map to a common height × width, concatenate along the channels, then apply a 1×1 convolution. |
| **FM1 … FM4** | The four intermediate feature maps taken from each backbone. |
| **Cov-Pneum** | The authors' merged dataset: 21,272 CXRs (4,296 COVID-19 · 5,824 pneumonia · 11,152 normal) drawn from three public Kaggle collections. |
| **M1 – M4** | The four variants compared. M1: multilayer ResNet50V2. M2: multilayer InceptionV3. M3: single-layer multimodal. **M4: multilayer multimodal, the proposed MultiFusionNet.** |
| **2-C / 3-C** | 2-class (COVID-19 vs normal) / 3-class (COVID-19 vs pneumonia vs normal). |

---

## 3. The problem

1. **Need:** radiologists are scarce and COVID-19 PCR tests take hours to days. A chest X-ray is cheap and available almost everywhere, so automatic CXR classification is attractive.
2. **Data is small:** labelled medical images are few, so the authors start from CNNs pre-trained on ImageNet (transfer learning).
3. **Detail gets lost:** a CNN shrinks the image step by step. For a 224×224 input, the last ResNet layer is only 7×7, so each cell summarises a 32×32-pixel patch. A faint, fine texture such as a ground-glass haze can be averaged away. Earlier layers still hold that detail at higher resolution.
4. **Sizes don't match:** maps from different depths have different sizes (28×28, 14×14, 7×7), and the two architectures end at different sizes (ResNet 7×7, Inception 5×5). You can't stack them directly.

### What came before

The paper's related-work section sorts earlier COVID-19 and pneumonia classifiers into families:

- **Transfer learning with pre-trained CNNs.** Gour & Jain (2020) stacked VGG19 sub-models (93%, 3 classes, 2,764 images). Rahimzadeh & Attar (2020) concatenated Xception and ResNet50 (91.4%, 11,302 images). The authors' complaint: high false-detection rates "because of the loss of features".
- **New architectures.** CoroNet (Xception-based: 89.6% on 4 classes, 95% on 3), DarkCovidNet (98.08% on 2 classes, 87.02% on 3) and COVID-Net (lightweight "PEPX" blocks). The complaint: features get lost between the early layers and the dense layers.
- **Feature fusion**, the family MultiFusionNet belongs to:
  - Muhammad & Hossain (2021) fused layers inside one CNN (+5.9% accuracy).
  - Ilhan et al. (2022) combined seven CNNs by majority vote.
  - Al-Waisy et al. (2020) fused ResNet34 and HRNet.
  - Fang et al. (2021) fused several stages of a ResNet-18, and are a baseline in Table 3.
- **CNN + ELM.** Wu et al. (2021) replaced a CNN's classification layer with an Extreme Learning Machine tuned by a sine-cosine algorithm. That is the recipe [paper 2](../2-cnn-o-elmnet/EXPLAINED.md) develops, with ICA as the tuner.

**The gap they claim:** earlier models raise many false alarms and overfit because labelled images are scarce. Their answer is a larger merged dataset (Cov-Pneum), plus fusing feature maps from several depths.

---

## 4. The big idea

```mermaid
flowchart LR
    X["Chest X-ray<br/>224×224×3"] --> R["ResNet50V2<br/>(frozen)"]
    X --> I["InceptionV3<br/>(frozen)"]
    R --> RF["4 intermediate maps<br/>+ final map"]
    I --> IF["4 intermediate maps<br/>+ final map"]
    RF --> RS["FDSFM<br/>pool to 7×7, stack,<br/>1×1 conv, GAP"]
    IF --> IS["FDSFM<br/>already 5×5: stack,<br/>1×1 conv, GAP"]
    RS --> RV["2,048 numbers"]
    IS --> IV["2,048 numbers"]
    RV --> ADD(("+"))
    IV --> ADD
    ADD --> H["Dense 256<br/>Dense 3 + softmax"]
    H --> Y["COVID-19 / Pneumonia / Normal"]
```

**Analogy: two radiologists with different training.** Each one (ResNet, Inception) looks at the X-ray at several magnifications and writes notes at each. The notes are photocopied to the same page size (FDSFM), stapled together (concatenation) and condensed into a 2,048-item summary (1×1 conv + global average pooling). The two summaries are added into a single opinion, and a small decision-maker (two dense layers) gives the diagnosis.

**Why should this help?**

- **Different depths see different things.** Shallow layers catch detail; deep layers catch context. Using both keeps both. (See *feature hierarchy* in the glossary.)
- **Different architectures make different mistakes.** ResNet's residual blocks and Inception's parallel multi-scale filters fail on different images. Combining them averages out errors, for the same reason a second opinion helps.

The paper's own drawing of the architecture:

![Fig. 1: MultiFusionNet architecture](figures/fig1-architecture.png)
*Fig. 1 of the paper: InceptionV3 (blocks 1–11) and ResNet50V2 (blocks 1–5), each with an FDSFM module, joined by addition (⊕) and followed by the classifier. Figures © the authors, CC BY 4.0.*

---

## 5. How it works, step by step

### 5.1 Tap four layers of each backbone

Input: 224×224×3, with pixels scaled to (−1, 1). The **ResNet50V2** taps, with the shapes from the paper's Table 1:

| Tap | Layer in stock Keras ResNet50V2 ¹ | Shape | Pooled to 7×7 by |
|---|---|---|---|
| FM1 | `conv3_block3_2_conv` | 28 × 28 × 128 | max-pool 4×4 |
| FM2 | `conv4_block6_3_conv` | 7 × 7 × 1024 | already 7×7 |
| FM3 | `conv3_block4_3_conv` | 14 × 14 × 512 | max-pool 2×2 |
| FM4 | `conv2_block3_3_conv` | 28 × 28 × 256 | max-pool 4×4 |
| final | backbone output | 7 × 7 × 2048 | already 7×7 |

¹ The paper gives shapes but no layer names. The released code uses names with an extra digit (`conv13_block3_2_conv`, …). With that digit removed, they are these stock Keras layers, and their shapes match Table 1 exactly.

The **InceptionV3** taps are already the same size: four 5×5 maps (Table 1: 384, 448, 384 and 448 channels) plus the final 5×5×2048 output. FDSFM only has to stack them.

### 5.2 FDSFM: make different sizes fit

![Fig. 2: FDSFM module](figures/fig2-fdsfm-module.png)
*Fig. 2 of the paper: each layer's feature map is pooled, all of them are concatenated, and a small convolution fuses them. (The figure's "Conv 2×2" is really 1×1; see §5.5.)*

The ResNet branch, with real shapes:

```
FM1  28×28×128  ──max-pool 4×4──►  7×7×128   ┐
FM2   7×7×1024  ─────────────────►  7×7×1024  │
FM3  14×14×512  ──max-pool 2×2──►  7×7×512   ├─ concat ─► 7×7×1920 ┐
FM4  28×28×256  ──max-pool 4×4──►  7×7×256   ┘                     ├─ concat ─► 7×7×3968
final 7×7×2048  ───────────────────────────────────────────────────┘
       ─► BatchNorm ─► 1×1 conv (2048 filters, ReLU) ─► 7×7×2048 ─► global average pool ─► 2048 numbers
```

- **Why max pooling?** It keeps the strongest response in each block, so a small bright lesion survives the shrinking where averaging would dilute it. Output size = ⌊(W − f)/s⌋ + 1, so (28 − 4)/4 + 1 = 7 and (14 − 2)/2 + 1 = 7. (The paper's Eq. 2 writes (W − f + 1)/s, which would give 6.25; use the standard formula.)
- **Why concatenate along channels?** Once the maps share the same 7×7 grid, concatenation simply stacks their sheets: 128 + 1024 + 512 + 256 = 1920 channels, plus 2048 from the final map = 3968. This is the paper's Eq. 1, written with ∪.
- **Why a 1×1 conv afterwards?** Concatenation only piles 3,968 channels together. The 1×1 conv *learns* which combinations matter and compresses them to 2,048.
- **Why GAP?** It turns the 7×7×2048 map into a 2,048-long vector. That matters in the next step.

### 5.3 Fuse the two models by addition

The ResNet branch gives a 2,048-vector *r*; the Inception branch gives a 2,048-vector *i*. GAP has removed the 7×7 vs 5×5 mismatch, so they can be added element by element: **z = r + i** (the paper's Eq. 3; its ⊙ symbol usually means multiplication, but here it means addition). The authors report that addition worked better than concatenation. It also keeps the next layer small: 2,048 × 256 weights instead of 4,096 × 256.

### 5.4 Classify and train

**z** → dropout 30% → Dense 256 (ReLU) → Dense 3 (softmax) → probabilities for COVID-19, pneumonia and normal. Eqs. 4–6 are softmax and categorical cross-entropy written out. Training uses Adam (learning rate 0.001), batch 32 and 100 epochs, with both backbones frozen.

### 5.5 Where the 61 million parameters are (the numbers add up exactly)

| Part | Parameters | Trained? |
|---|---:|---|
| ResNet50V2 backbone (no top) | 23,564,800 | frozen |
| InceptionV3 backbone (no top) | 21,802,784 | frozen |
| 2 × BatchNorm (3,968 and 3,584 channels) | 30,208 | γ, β trained (15,104); running mean and variance not trained (15,104) |
| 1×1 conv, ResNet branch: 3,968 → 2,048 | 8,128,512 | ✓ |
| 1×1 conv, Inception branch: 3,584 → 2,048 | 7,342,080 | ✓ |
| Dense 2,048 → 256 | 524,544 | ✓ |
| Dense 256 → 3 | 771 | ✓ |
| **Total** | **61,393,699** | **16,011,011 trained** |

Check: 23,564,800 + 21,802,784 + 15,104 = 45,382,688, which is exactly the paper's "non-trainable" count. And 3,968 × 2,048 + 2,048 = 8,128,512 holds only for a **1×1** kernel, so Table 1's "K: 2×2" is a typo.

**Takeaway:** training is cheap (16 M parameters), but **every prediction runs both full backbones (61.4 M)**.

---

## 6. Data and training

| | |
|---|---|
| **Dataset** | Cov-Pneum, 21,272 CXRs merged from the COVID-19 Radiography Database (Chowdhury 2020 / Rahman 2021), Kaggle *Chest X-ray Images (Pneumonia)* and COVIDx CXR. 4,296 COVID-19 · 5,824 pneumonia · 11,152 normal. The authors' merged dataset was not published; the code README lists only its sources. |
| **Split** | 12,157 train / 3,219 validation / 5,896 test |
| **Pre-processing** | Bilinear resize to 224×224; pixels scaled to (−1, 1) |
| **Augmentation** | Shear 0.1, zoom 0.1 |
| **Training** | ImageNet-pretrained, frozen backbones; Adam with lr 0.001; batch 32; 100 epochs. Chosen by grid search over lr 0.0001–0.1, batch 16–128 and epochs 10–100. |
| **Re-run baselines** | DarkCovid-Net, CoroNet, CovidNet, CovidGAN, transfer learning with VGG19 / ResNet50V2 / Xception / InceptionV3, Fang et al., Tang et al. ("Shanjiang"), all trained on Cov-Pneum |
| **External test** | The DarkCovid-Net dataset (1,125 images) and the Rahimzadeh dataset (15,085 images) |
| **Hardware** | "Intel Xeon Z440", 8 GB RAM, TensorFlow/Keras in Jupyter |

---

## 7. Results

**Accuracy on Cov-Pneum** (selected rows of Table 3, %):

| Model | 3-class | 2-class |
|---|---:|---:|
| Transfer learning, ResNet50V2 | 91.74 | 94.78 |
| Transfer learning, InceptionV3 | 93.87 | 95.74 |
| Fang et al. 2021 | 95.29 | 97.47 |
| Tang et al. 2021 (best earlier model) | 95.69 | 98.09 |
| M1: multilayer ResNet50V2 | 94.01 | 97.82 |
| M2: multilayer InceptionV3 | 94.18 | 97.47 |
| M3: single-layer multimodal | 95.95 | 98.05 |
| **M4: MultiFusionNet** | **97.21** | **99.60** |

How to read it:

- **Multilayer helps a single network.** ResNet goes from 91.74 to 94.01 (+2.3); Inception from 93.87 to 94.18 (+0.3).
- **Two networks help.** M3 (95.95) beats either single network even with multilayer fusion.
- **Both together are best.** M4 reaches 97.21, which the authors report as significant against every other model (p < 0.05, Wilcoxon).

Per class (M4, Table 3): COVID-19 P 0.96 / R 0.98 / F1 0.97 · pneumonia 0.99 / 0.97 / 0.98 · normal 0.94 / 0.96 / 0.95.

Other findings:

- **Dropout sweep:** 0.2 → 94.20 · 0.25 → 95.58 · **0.3 → 97.21** · 0.35 → 96.25 · 0.4 → 94.15.
- **How many layers to fuse:** four is best; adding a fifth hurts (redundant maps, more compute).
- **External data:** on the DarkCovid-Net dataset, 95.96% (3-class) and 98.25% (2-class), against DarkCovid-Net's own 87.02% and 98.08%.

![Fig. 4: confusion matrices](figures/fig4-confusion-matrices.png)
*Fig. 4 of the paper: rows are the true class and columns the predicted class (C = COVID-19, N = normal, P = pneumonia). Top row: 3-class; bottom row: 2-class. Read §8 point 3 before trusting the (c)/(d) labels.*

![Fig. 6: Grad-CAM](figures/fig6-gradcam.png)
*Fig. 6 of the paper: Grad-CAM heat maps for (a) normal, (b) pneumonia, (c) COVID-19. Hot colours mark the regions the model relied on most.*

The training curves ([Fig. 3](figures/fig3-training-curves.png)) and ROC curves ([Fig. 5](figures/fig5-roc-curves.png)) give the same ranking. According to the paper, M4 reaches the highest training accuracy and the largest area under the ROC curve.

---

## 8. Reading it critically

### What the authors say themselves

- **Future work:** test the model on other lung diseases (lung cancer, TB and pneumothorax), which is exactly what [paper 2](../2-cnn-o-elmnet/EXPLAINED.md) does next. Also combine images with other patient data, such as blood tests.
- **Limitations:** the paper doesn't list any.

### What else to watch for

1. **"Multimodal" means multi-model** (see §2). There is only one data type: the X-ray.
2. **The parameter comparison isn't like-for-like.** Table 4 compares MultiFusionNet's 16.01 M **trainable** parameters with other models' **total** counts. At prediction time MultiFusionNet uses 61.4 M parameters, more than ResNet50V2 and InceptionV3 combined. It is cheaper to *train*, not to *run*.
3. **Fig. 4 panels (c) and (d) look swapped.** Panel (c), labelled "single-layer", works out to (630 + 1252 + 3850) / 5896 = **97.2%**, the proposed model's figure. Panel (d), labelled "multilayer", works out to 95.95%, M3's figure. The paper's text also quotes panel (c)'s numbers (630 COVID-19 correct, 25 pneumonia errors) for the proposed model.
4. **The test set is two-thirds pneumonia.** The matrices show 680 COVID-19, 1,341 normal and **3,875 pneumonia** test images (66%), although pneumonia is only 27% of the dataset. Overall accuracy is therefore driven mostly by pneumonia. The class-balanced view of panel (c) is (630/680 + 1252/1341 + 3850/3875) / 3 ≈ **95.1%**.
5. **Smaller inconsistencies.** The per-class precision, recall and F1 quoted in the text don't match Table 3; this file uses Table 3. The Rahimzadeh-dataset accuracies are exactly the DarkCovid-Net ones (98.25 / 95.96), probably a copy error. Table 1's Inception channels (384 + 448 + 384 + 448 + 2048 = 3,712) don't match its own 3,584 concatenation. "ResNet50V3" in §3 means ResNet50V2.
6. **Risk from merging datasets.** When the classes come from different source datasets, a model can learn to recognise the *source* (scanner, hospital, burned-in text) instead of the disease. This is a known trap in COVID-19 CXR work (DeGrave et al., *Nature Machine Intelligence*, 2021). The paper doesn't test across sources, so treat ~97–99% with that in mind.
7. **Which split chose the hyperparameters?** The grid search doesn't say whether the winner was picked on the validation set or the test set.
8. **Reproducibility.** The merged dataset isn't released, and the code is incomplete (§9).

---

## 9. Code map

[`code/`](code/) is the official repository, **HAIx-Lab/MultiFusionNet** at commit `9fc1bec` (Apache-2.0); see [SOURCE.md](code/SOURCE.md). The paper's printed link (`MIILab-IITGN/MultiFusionNet`) no longer works.

| Paper | Code | Matches? |
|---|---|---|
| Frozen ImageNet ResNet50V2, 224×224×3 input | [`MultifusionNet.py:17-26`](code/MultifusionNet.py#L17-L26) | ✓ |
| ResNet FM1–FM4 + max pooling (FDSFM) | [`MultifusionNet.py:29-57`](code/MultifusionNet.py#L29-L57) | ~ Taps the same four layers three times over (names `conv1x_…`, `conv2x_…`, `conv3x_…`) with copy-paste bugs: `a` is overwritten on line 40, and `m` (line 56) and `I` (line 59) are undefined |
| Concatenate with final map → BN → 1×1 conv (2048) → GAP | [`MultifusionNet.py:59-66`](code/MultifusionNet.py#L59-L66) | ✓ |
| InceptionV3 branch (taps, FDSFM, `conc1`) | [`MultifusionNet.py:69-72`](code/MultifusionNet.py#L69-L72) | ✗ The model is loaded but never tapped; `conc1` is never defined |
| Model-level addition (Eq. 3) | [`MultifusionNet.py:77-83`](code/MultifusionNet.py#L77-L83) | ✓ `Lambda` adds `conc + conc1` |
| Dropout 0.3 → Dense 256 → Dense 3 | [`MultifusionNet.py:87-90`](code/MultifusionNet.py#L87-L90) | ✗ Dropout is applied to `T` (line 87), but line 89 builds the dense layer on `added_features`, so **dropout never runs** |
| Adam, lr 0.001, categorical cross-entropy | [`MultifusionNet.py:93`](code/MultifusionNet.py#L93) | ✓ (Keras' default Adam lr is 0.001) |
| Pixels scaled to (−1, 1); shear 0.1, zoom 0.1 | [`MultifusionNet.py:125-143`](code/MultifusionNet.py#L125-L143) | ✗ Code scales to [0, 1] (`rescale=1./255`) and also flips images horizontally |
| 100 epochs, batch 32 | [`MultifusionNet.py:165-176`](code/MultifusionNet.py#L165-L176) | ✓ |
| Confusion matrix, report, ROC | [`MultifusionNet_Test.py`](code/MultifusionNet_Test.py) | ~ Uses an undefined `model1` (line 20). The ROC uses column 1 (line 78), which is **Normal** (classes sorted as Covid-19, Normal, Viral Pneumonia), not COVID-19 |

**What it would take to make it run:**

1. Build the Inception branch: tap four 5×5 layers of InceptionV3 (for example inside blocks `mixed9`/`mixed10`), concatenate them with `base_model2.output`, then BN → `Conv2D(2048, 1×1)` → GAP → `conc1`.
2. Keep one set of four ResNet taps (FM1–FM4) and delete the duplicated, broken lines.
3. Wire in the dropout: `T = Dropout(0.3)(added_features); T = Dense(256, activation='relu')(T)`.
4. Use each backbone's `preprocess_input`, which scales to (−1, 1), instead of `rescale=1./255`; drop `horizontal_flip`.
5. Replace the `'path'` placeholders and remove the Colab `!` lines. Import `to_categorical` from `tensorflow.keras.utils`; the old `keras.utils.np_utils` path is gone in current TensorFlow.
6. Fix `requirement.txt`: it lists `POT` and `pyriemann` (EEG tools this code never imports) and is missing `tensorflow` and `seaborn`.

---

## 10. Check yourself

<details><summary>1. Why can't you concatenate a 28×28×128 map with a 7×7×1024 map directly?</summary>

Concatenation along channels needs the same height and width at every position. FDSFM max-pools 28×28 down to 7×7 first (4×4 window, stride 4).
</details>

<details><summary>2. What does the 1×1 conv after concatenation do, and how many weights does it have in the ResNet branch?</summary>

At every pixel it mixes the 3,968 stacked channels into 2,048 learned combinations: 3,968 × 2,048 weights + 2,048 biases = 8,128,512.
</details>

<details><summary>3. Why is global average pooling needed before the two branches are added?</summary>

The ResNet branch ends at 7×7 and the Inception branch at 5×5, so their maps can't be added. GAP turns both into 2,048-long vectors, which can be added element by element.
</details>

<details><summary>4. What does "multimodal" mean in this paper, and what does it usually mean?</summary>

Here it means two different CNN *models* looking at the same image. Usually it means several *data types*, such as image + text or X-ray + lab results.
</details>

<details><summary>5. The model reaches 97.21% accuracy. Why is that number mostly about pneumonia?</summary>

3,875 of the 5,896 test images (66%) are pneumonia, so pneumonia dominates any overall average. Per-class recall, or the balanced accuracy (~95.1%), is fairer.
</details>

<details><summary>6. MultiFusionNet "has fewer parameters than ResNet50V2". True?</summary>

Only for *trainable* parameters (16.0 M vs 24–25 M). It runs both frozen backbones at prediction time, 61.4 M parameters in total.
</details>
