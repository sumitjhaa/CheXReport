# CNN-O-ELMNet, explained

> **Paper:** Saurabh Agarwal, K. V. Arya, Yogesh Kumar Meena. *CNN-O-ELMNet: Optimized Lightweight and Generalized Model for Lung Disease Classification and Severity Assessment.* **IEEE Transactions on Medical Imaging** 43(12): 4200–4210, Dec 2024. [doi:10.1109/TMI.2024.3416744](https://doi.org/10.1109/TMI.2024.3416744)
> **In this folder:** [`paper.pdf`](paper.pdf), the publisher's version (© IEEE, personal use only, kept out of git) · [`figures/`](figures/) · [`code/`](code/), an *unofficial* re-implementation ([SOURCE](code/SOURCE.md))
>
> **In one sentence:** a big frozen CNN turns each image into 1,280 numbers; an Extreme Learning Machine, a one-hidden-layer network solved with linear algebra instead of backpropagation, classifies them; and the Imperialist Competitive Algorithm improves the ELM's random hidden weights.

General terms are in [GLOSSARY.md](../../GLOSSARY.md); see especially §7, *Optimization without gradients*. The paper is © IEEE, so the pictures below were **drawn for these notes**. The original figures are in `paper.pdf` at the pages given.

---

## 1. TL;DR

- **Problem.** Deep-learning CAD systems are heavy and usually built for one disease. The authors want one light, general classifier.
- **Idea.** Frozen EfficientNetV2-L features feed an **O-ELM**: an ELM whose input weights are chosen by an evolutionary search (ICA) instead of being left random.
- **Tested on four tasks:** TB vs normal (CXR), pneumothorax vs not (CXR), lung cancer vs healthy (CT), and COVID-19 severity mild / moderate / severe (CXR, Brixia score).
- **Results:** TB 97.85–98.2%, cancer 97.7%, severity 96.2%, pneumothorax 84.7% (MCC only 0.44). Tuning with ICA adds 2–11 points over a plain ELM.
- **Catch.** "2,481 trainable parameters" leaves out the frozen ~118 M-parameter feature extractor that runs on every image. The pneumothorax result is weak, and its confusion matrix looks mislabelled (§8).

---

## 2. Jargon this paper introduces

| Term | What it means here |
|---|---|
| **CNN-O-ELMNet** | A CNN feature extractor followed by an Optimized ELM classifier. |
| **O-ELM** | *Optimized* Extreme Learning Machine: an ELM whose input-to-hidden weights and hidden biases are picked by ICA instead of left random. |
| **S-ELM / G-ELM** | Baselines: a simple ELM with random hidden weights / an ELM tuned by a genetic algorithm. |
| **C-BP / TL-ENet / S-T** | Baselines: a CNN with an ordinary backpropagation head / EfficientNetV2-L with transfer learning and its own classifier head / a Swin Transformer. |
| **WB vector, or "country"** | All of the ELM's input-to-hidden weights and hidden biases flattened into one long vector. One country is one candidate solution for ICA. |
| **Imperialist / colony / empire** | ICA's names for the best candidates / the remaining candidates / one imperialist together with its colonies. |
| **Cost and power** | Cost = the ELM's training MSE with that country's weights. Power = 1 / cost. |
| **Assimilation** | Colonies moving towards their imperialist: the local search step. |
| **Imperialistic competition** | The weakest empire loses its weakest colony to a stronger empire. Empires left with no colonies collapse. |
| **Possession probability** | Each empire's chance of winning the contested colony, proportional to its normalised total power. |
| **H, C, T, π** | H = the hidden-layer outputs (N samples × p neurons). C = the hidden-to-output weights. T = the one-hot targets. π = the network's outputs. |
| **Brixia categories** | Mild 0–7, moderate 8–12, severe 13–18. The paper writes 7.1–12 and 12.1–18, but the scores are whole numbers. |
| **P vs NP · TB vs N · C vs H · M vs Mo vs S** | The four tasks: pneumothorax vs not · tuberculosis vs normal · cancer vs healthy · mild vs moderate vs severe. |

---

## 3. The problem

1. **The burden:** lung diseases cause about 10% of deaths worldwide (WHO). Lung cancer killed 1.8 million people in 2020; TB has about 10 million cases a year.
2. **CAD gaps:** current systems usually target one disease, have high false-positive rates, and are computationally heavy. Many clinics can't run large models.
3. **The classifier head:** training a head with backpropagation needs many epochs and careful tuning. An ELM trains in one linear-algebra step, but its random hidden weights can be a poor draw, so accuracy varies.

### What came before

The related-work section groups earlier lung-disease classifiers by approach:

- **Deep CNNs**, for example Masood et al. (93.3% for lung cancer). The authors' complaint: heavy computation and long training.
- **Lightweight models:** a fine-tuned MobileNetV2 (Ukwandu et al.), LightEfficientNetV2 (Huang & Lio), small custom CNNs (Hussein et al.).
- **Segment, then classify:** Iqbal et al.'s TB-UNet finds the lungs, then TB-DenseNet classifies (97.7% for TB).
- **Transfer learning and fusion:** Agarwal & Arya, the authors' own earlier work, fused ResNet50, InceptionV3 and Xception features (94.05% for COVID-19 and pneumonia).
- **ELM-based:**
  - Zhang et al. used an ELM on lung CT for pneumonia, TB and lung cancer (95.7%, on a small dataset).
  - Qi et al. used an ELM on gene-expression data for lung cancer (96.2%).

**The gap they claim:** deep models still need checking on larger and more varied data, and their computing demands get in the way of clinical use. The authors want one model that generalises across diseases, stays accurate, and is light enough for small devices.

---

## 4. The big idea

```mermaid
flowchart LR
    A["CXR or CT image"] --> B["Pre-process<br/>resize, scale to (−1, 1)<br/>CT: U-Net lung segmentation"]
    B --> C["EfficientNetV2-L<br/>ImageNet weights, frozen"]
    C --> D["Global average pooling<br/>→ 1,280 numbers"]
    D --> E["O-ELM<br/>random-projection layer,<br/>weights tuned by ICA"]
    E --> F["Class<br/>e.g. TB / normal"]
```

Three sentences of intuition:

1. A pre-trained CNN already knows how to *describe* images, so reuse it unchanged as a feature extractor.
2. An ELM is about the cheapest classifier that is still non-linear: a random hidden layer plus an output layer solved exactly by least squares.
3. A single random draw is a gamble. So instead, ICA runs a tournament among many draws and keeps the best one.

### 4.1 The ELM in one picture

![ELM: random hidden layer, solved output layer](figures/intuition-elm.svg)

The maths of Eqs. 1–4, in words:

1. For every training image *i*, compute the hidden outputs *h<sub>ij</sub>* = f(**a**<sub>j</sub> · **ψ**<sub>i</sub> + b<sub>j</sub>) and stack them into **H** (N × p). Here f is the activation; the paper doesn't name it, but sigmoid is the usual ELM choice.
2. We want **H C ≈ T**, with T the one-hot labels. The best least-squares answer is **C = H†T**, using the pseudoinverse. No epochs and no learning rate.
3. To predict, compute π = H<sub>new</sub> C and take the largest output.
4. The quality of a choice of (**a**, b) is the **MSE** between π and T on the training data (Eq. 4). This is the cost that ICA minimises.

The same thing in 5 lines of numpy:

```python
import numpy as np

def elm_cost(X, T, W, b):                    # X: N×n features, T: N×m one-hot, W: n×p, b: p
    H = 1 / (1 + np.exp(-(X @ W + b)))       # hidden layer
    C = np.linalg.pinv(H) @ T                # output weights in one step (Eq. 3)
    return C, np.mean((H @ C - T) ** 2)      # MSE = what ICA minimises (Eq. 4)
```

### 4.2 ICA in one picture

![ICA: empires competing for colonies](figures/intuition-ica-empires.svg)

```mermaid
flowchart TD
    S["Random population of WB vectors ('countries')"] --> C["Cost of each = ELM training MSE"]
    C --> E["Best few become imperialists;<br/>the rest are shared out as colonies<br/>(more power → more colonies)"]
    E --> M["Assimilation: each colony moves towards<br/>its imperialist, plus a random deviation"]
    M --> X{"Is a colony now better<br/>than its imperialist?"}
    X -- yes --> W["Swap their roles"]
    X -- no --> P
    W --> P["Empire cost = imperialist cost<br/>+ ϕ × mean colony cost"]
    P --> K["Competition: the weakest empire's weakest colony<br/>goes to an empire picked by possession probability"]
    K --> D["Empires with no colonies collapse"]
    D --> Q{"One empire left?"}
    Q -- no --> M
    Q -- yes --> R["Its imperialist = final W, b<br/>then C = H†T"]
```

The details, from paper §III-E to §III-I:

- **Movement:** a colony moves a distance d ~ U(0, α·D) towards its imperialist, where D is the distance between them. Because α > 1, it can overshoot. The direction is randomly turned by φ ~ U(−δ, δ) so nearby regions get explored too. The authors tried uniform, binomial, normal and Poisson distributions for d; uniform worked best.
- **Empire strength:** total cost = cost(imperialist) + ϕ · mean(cost(colonies)), with ϕ between 0 and 1, so the imperialist counts most.
- **Picking the winner:** compute the possession probabilities **P**, draw a random vector **R** of the same length, and give the colony to the empire with the largest element of **P − R**. This is a cheap roulette wheel.
- **Why ICA?** The authors cite its local *and* global search, fast convergence and reasonable computing time. It also needs no gradients, because it only ever asks for the cost of a candidate.

#### ICA by numbers

A toy run with 4 imperialists and 10 colonies. In the real run, each cost is a training MSE.

| Imperialist | Cost ζ | Normalised cost ζ − max ζ (Eq. 5) | Share of power (Eq. 6) | Colonies = round(share × 10) (Eq. 7) |
|---|---:|---:|---:|---:|
| A | 0.10 | −0.20 | 0.20 / 0.48 = 0.42 | 4 |
| B | 0.12 | −0.18 | 0.38 | 4 |
| C | 0.20 | −0.10 | 0.21 | 2 |
| D | 0.30 | 0 | 0 | 0 |

1. **Forming empires.** The weakest imperialist, D, gets no colonies, so its empire is the first to collapse.
2. **Empire strength (Eq. 10, with ϕ = 0.1).** Say A's, B's and C's colonies have mean costs 0.40, 0.30 and 0.50. The empire costs are then 0.10 + 0.1 × 0.40 = 0.14 for A, 0.15 for B and 0.25 for C.
3. **Competition (Eqs. 11–12).** Normalise again (cost − max): −0.11, −0.10, 0. The possession probabilities are then P = (0.52, 0.48, 0). Draw R = (0.70, 0.20, 0.50). Then P − R = (−0.18, 0.28, −0.50), so **B** wins C's weakest colony, even though A is stronger. This randomness keeps weaker empires in play for a while.

The paper's Eq. 5 takes the maximum over the *other* imperialists (j ≠ i). Taken literally, that makes the shares add up to more than 1 (1.53 here), so it is probably a typo. Standard ICA takes the maximum over all imperialists, as above.

### 4.3 Severity via the Brixia score

![Brixia score: 6 zones, 0–3 points each](figures/intuition-brixia-zones.svg)

Zone boundaries come from the Brixia definition. The upper zones are above the lower edge of the aortic arch. The middle zones run down to the right inferior pulmonary vein, at the level of the hilum. The lower zones are below that. The glossary's [anatomy picture](../../figures/cxr-anatomy.svg) shows the aortic knob and the hila. CNN-O-ELMNet doesn't predict the six zone scores; it treats the three categories as three classes for a multi-class ELM.

---

## 5. How it works, step by step

1. **Pre-process.** Bilinear resize; pixels scaled to (−1, 1). CT scans (lung cancer task) are first segmented with a **U-Net** to isolate the lungs and nodules. Pneumothorax images are converted from DICOM to PNG at 512×512.
2. **Extract features.** Run the frozen, ImageNet-pretrained **EfficientNetV2-L** and apply global average pooling, giving one vector per image. Its length is 1,280, the network's output width; the paper doesn't state it.
3. **Train the O-ELM** (the paper's Algorithm 1):
   - Randomly create a population of WB vectors.
   - For each one, compute **H**, solve **C = H†T**, and measure its cost (MSE).
   - Run ICA (assimilation → swap → competition → collapse) for *k* iterations, or until one empire remains.
   - Return the best WB vector and its **C**.
4. **Predict.** Features → **H** (using the best W, b) → H·C → the largest output is the class.

**The scale of the search:** with n = 1,280 features and p = 1,200 hidden neurons, one WB vector holds n·p + p = **1,537,200 numbers**. ICA searches a space of roughly 1.5 million dimensions, and every cost evaluation needs a pseudoinverse of an N × 1,200 matrix.

---

## 6. Data and training

| Task | Dataset | Images | Test images | Notes |
|---|---|---|---:|---|
| Pneumothorax vs not (CXR) | SIIM-ACR (a subset of NIH ChestX-ray14) | 12,051, of which 2,668 have pneumothorax | 1,372 | Heavily imbalanced, so **SMOTE** was used; 512×512 PNG |
| TB vs normal (CXR) | Rahman et al. (merged NLM, Belarus and RSNA) | 3,500 TB + 3,500 normal | 1,400 | Balanced |
| Cancer vs healthy (CT) | Subset of LIDC-IDRI | 666 cancer + 228 healthy scans | 308 | U-Net segmentation first |
| Severity (CXR) | Brixia COVID-19 | 4,707 | 2,373 | Score 0–18 → 3 classes |

**Hyperparameters**, chosen by sweeping and keeping the best accuracy:

| | Searched | Best |
|---|---|---|
| ICA population size / imperialists ¹ | from (5, 50) in steps of (5, 50) | (25, 250) cancer · (20, 250) TB · (20, 200) others |
| Hidden neurons p | from 750 in steps of 50 | 1,000 cancer · 1,200 others |
| ICA iterations (the paper calls them "epochs") | from 5 | 50 |
| Not reported | | α, δ, ϕ (the ICA constants) and the activation f |

¹ The paper calls these "countries" and "imperialists" respectively. Imperialists are a *subset* of the countries, so "20 countries and 250 imperialists" can't be literal. The two names are probably swapped.

---

## 7. Results

**Per task**, from the paper's Table II (%):

| Task | Sensitivity | Precision | F1 | Accuracy | MCC |
|---|---:|---:|---:|---:|---:|
| TB vs normal (Rahman) | 97.42 | 98.34 | 97.78 | 97.85 | 0.96 |
| Cancer vs healthy (LIDC-IDRI) | 99.20 | 91.71 | 95.33 | 97.72 | 0.93 |
| Pneumothorax (SIIM-ACR) | 95.86 | 86.34 | 90.85 | 84.69 | **0.44** |
| Severity (Brixia) | 96.28 | 96.89 | 96.63 | 96.24 | – |

![The paper's Fig. 5 confusion matrices, redrawn](figures/confusion-matrices.svg)
*The paper's Fig. 5 (PDF page 7), redrawn from its numbers. The original has no axis titles. Reading each column as the true class is the only way to reproduce the paper's own metrics. §8 explains why the pneumothorax labels look swapped.*

**Against the baselines**, from Table III (accuracy, %). Significance was tested with a Wilcoxon test, p < 0.05:

| Task | C-BP | TL-ENet | Swin-T | S-ELM | G-ELM | **O-ELM** |
|---|---:|---:|---:|---:|---:|---:|
| TB vs normal | 96.10 | 94.86 | 90.25 | 95.93 | 96.76 | **98.20** |
| Cancer vs healthy | 89.36 | 95.45 | 91.56 | 95.05 | 97.24 | **97.70** |
| Pneumothorax | 81.40 | 82.09 | 80.74 | 73.76 | 80.23 | **84.69** |
| Severity | 78.25 | 94.24 | 92.36 | 92.31 | 94.78 | **96.20** |

How to read it:

- **Tuning vs not tuning** (O-ELM against S-ELM, the ablation): +2.27 TB · +2.65 cancer · +10.93 pneumothorax · +3.89 severity. Tuning the random weights helps most where a plain ELM was weakest.
- **ICA vs a genetic algorithm** (O-ELM against G-ELM): +1.44 · +0.46 · +4.46 · +1.42. The choice of search method matters much less than tuning at all.
- **Against the same backbone with an ordinary transfer-learning head** (TL-ENet): the O-ELM wins by 2.0–3.3 points on all four tasks.

**Against other published work** (Table IV, selected rows):

| Task | Prior work | Their result | CNN-O-ELMNet |
|---|---|---|---|
| TB vs normal | Rahman et al.: transfer learning with 9 CNNs | 96.57% accuracy | 97.85% |
| Cancer vs healthy | Majidpourkhoei et al.: Gaussian mixture model | 90.01% | 97.70% |
| Pneumothorax | Agrawal & Choudhary: ALCNN | 83.01% accuracy, F1 64.25 | 84.69%, F1 90.85 |

**The paper's curves, in words:**

- **Fig. 6 (PDF page 8), accuracy over "epochs":** the O-ELM beats every baseline on all four tasks, and accuracy rises until 50 epochs. For the O-ELM, an epoch is presumably one ICA iteration. The plain ELM is solved in one step, and the paper doesn't say what changes for it from one epoch to the next.
- **Fig. 7 (page 8), accuracy against hidden-layer size (750–1,200):** the O-ELM beats S-ELM, G-ELM and C-BP at almost every size. It peaks at 1,000 neurons for cancer and 1,200 for the other tasks.
- **Fig. 8 (page 9), accuracy against ICA population (countries and imperialists):** the best settings are the ones in §6's table.

---

## 8. Reading it critically

### What the authors say themselves

- **Limitations:** more varied and balanced datasets are needed to validate the model.
- **Future work:** add other data types and other diseases.
- **A claim to check:** the conclusion says the model reduces "time and cost", but the paper reports no training or prediction times.

### What else to watch for

1. **"Lightweight" means a light head, not a light model.** The abstract says 2,481 trainable parameters and the discussion says 2,438. But every image still passes through EfficientNetV2-L (117.74 M parameters by the paper's own count). And the ICA-tuned input weights alone are about 1.5 M numbers (§5), which are learned, just not by backpropagation. The paper doesn't say what the ~2.5 k count covers.

2. **The pneumothorax confusion matrix looks mislabelled** (Fig. 5, p. 7). Its cells are 1,043 · 165 / 45 · 119, with the big cell labelled "pneumothorax".
   - **Reading the columns as the true class** is the only reading that reproduces the paper's own numbers: "246 of 248 cancer cases", "685 of 700 TB cases", and Table II's 95.86% sensitivity and 86.34% precision. Under it, the test set holds **1,088 pneumothorax and 284 normal** images: 79% pneumothorax. But only 22% of SIIM-ACR is pneumothorax.
   - **If the two labels are swapped,** the counts fit the dataset (about 21% pneumothorax). The model then finds **119 of 284 pneumothoraxes, about 42%**, and the "95.86% sensitivity" is really its specificity on healthy images.
   - **The MCC of 0.44** can't settle it: MCC is the same whichever class you call positive. (The matrix itself gives 0.47.) Against 0.93–0.96 on the other tasks, it shows pneumothorax is the weak spot either way. Look at Fig. 5 yourself.

3. **The same experiment gives different numbers in different places.** TB accuracy is 97.85% in the abstract and Tables II and IV, but 98.2% in Table III and the text. The confusion matrix gives (685 + 690) / 1,400 = **98.2%**; 97.85% equals 685 / 700, which is the TB *recall*. The ablation paragraph lists the four accuracies in a scrambled task order (Table III has the right mapping). The "+9.74%" pneumothorax gain doesn't match Table III, which gives +10.93. Table II's cancer precision (91.71%) doesn't match Fig. 5 either: the matrix gives 246 / 251 = 98.0%. The 91.71% is close to the specificity, 55 / 60 = 91.7%.

4. **Was the test set used for tuning?** The hyperparameters were picked by the best reported accuracy, and no separate validation split is mentioned. That tends to make the numbers optimistic.

5. **Table IV isn't like-for-like.** CheXzero is a zero-shot model that was never trained on SIIM-ACR. The 97.17% cancer result is on LUNA16, not LIDC-IDRI. Rows mix sensitivity, F1 and accuracy, with gaps.

6. **Severity as three classes** throws away both the 0–18 score and the zone information. The borderline cases (7 vs 8, 12 vs 13) are the hardest and the most clinically arguable.

7. **Hard to reproduce:** there is no official code, the ICA constants (α, δ, ϕ) aren't given, and the activation function isn't named.

---

## 9. Code map

**There is no official code.** [`code/`](code/) holds an **unofficial third-party project** ([SOURCE](code/SOURCE.md), GPL-3.0) that implements a simplified version of the core idea for Brixia severity. Most of the project is other things: a MultiRes U-Net for segmentation, handcrafted GLCM and HOG features, a disease classifier and a Streamlit app. The relevant part is the **last code cell of [`Notebook_1.ipynb`](code/Notebook_1.ipynb)**, the one starting `# STEP 1: IMPORTS`. The same cell appears again in `Notebook_2.ipynb`.

| Paper | Third-party code | Difference from the paper |
|---|---|---|
| Brixia score → 3 classes | `STEP 3` `brixia_to_severity` | Mild is ≤ 6 (paper: 0–7) |
| EfficientNetV2-L + GAP features | `STEP 6` | Same backbone; 224×224 input with EfficientNet's preprocessing |
| ELM, C = H†T | `STEP 8` `evaluate_fitness` | 200 hidden neurons (paper: 1,000–1,200); sigmoid; cost = 1 − training accuracy (paper: MSE) |
| ICA (Algorithm 1) | `STEP 9` `run_custom_ica` | Much simpler: colonies step 10% towards an imperialist plus Gaussian noise, then everyone is re-ranked. No empire power, colony transfer or collapse. Population 10, 3 imperialists, 100 iterations. |
| Prediction | `STEP 11`, and [`app.py:110-120`](code/app.py#L110-L120) `predict_severity` | Same: H = sigmoid(features·W + b), output = H·β |

Use it to *see* an ICA-tuned ELM in about 60 lines, not as a faithful reproduction of the paper.

---

## 10. Check yourself

<details><summary>1. Why does an ELM need no learning rate or epochs for its output layer?</summary>

Once the hidden weights are fixed, the output is linear in C, so the best C has a closed-form least-squares solution: C = H†T. One matrix operation replaces gradient descent.
</details>

<details><summary>2. What is one "country" in ICA here, and how long is it?</summary>

One complete set of the ELM's input-to-hidden weights and hidden biases, flattened into a vector: n·p + p numbers, about 1.5 million for n = 1,280 and p = 1,200.
</details>

<details><summary>3. Why might tuning help most on pneumothorax (+10.9 points) and least on TB (+2.3)?</summary>

When the classes are easy to separate in feature space (TB vs normal), almost any random projection works, so there is little to gain. When they are hard to separate (small, subtle pneumothoraxes), a random projection often loses the signal, so searching for a better one pays off most. This is an interpretation; the paper doesn't test it.
</details>

<details><summary>4. The model has ~2,500 trainable parameters. Can it run on a phone?</summary>

Not cheaply. Every prediction first runs EfficientNetV2-L, about 118 M parameters. The light part is the head and its training, not the full model.
</details>

<details><summary>5. From the TB confusion matrix [[685, 10], [15, 690]] (columns = true class), what is the accuracy, and what is the TB recall?</summary>

Accuracy = (685 + 690) / 1,400 = 98.2%. TB recall = 685 / (685 + 15) = 97.86%. That second number is the "97.85% accuracy" in the abstract.
</details>
