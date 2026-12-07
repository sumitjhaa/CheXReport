# Glossary: read this first

Every **general** term used in the three explainers, in plain words. Terms that a paper invents itself (FDSFM, O-ELM, reward network, …) are defined at the top of that paper's `EXPLAINED.md`, before they are used.

Every entry has the same three parts:

- **Meaning**: what it is.
- **Intuition**: a picture to keep in your head.
- **Used in**: which paper needs it.

**P1** = MultiFusionNet · **P2** = CNN-O-ELMNet · **P3** = RL-ACRGNet

Sections: [1 Medicine and imaging](#1-medicine-and-imaging) · [2 Learning from data](#2-learning-from-data) · [3 Convolutional neural networks](#3-convolutional-neural-networks) · [4 Measuring results](#4-measuring-results) · [5 Writing text with networks](#5-writing-text-with-networks) · [6 Reinforcement learning](#6-reinforcement-learning) · [7 Optimization without gradients](#7-optimization-without-gradients)

---

## 1. Medicine and imaging

![A frontal chest X-ray with the landmarks that reports mention](figures/cxr-anatomy.svg)

| Term | Meaning | Intuition | Used in |
|---|---|---|---|
| **Chest X-ray (CXR)** | A 2-D image made by sending a small dose of X-ray radiation through the chest. Dense tissue (bone, fluid) blocks more rays and looks white; air looks black. | A shadow picture. Healthy lungs are mostly air, so they look dark. Anything that fills them casts a white shadow. | P1 P2 P3 |
| **PA / AP / lateral view** | PA: the beam goes back-to-front, with the patient standing against the detector; this is the standard view. AP: front-to-back, used at the bedside; it makes the heart look bigger. Lateral: side view. | One chest, three camera angles. Report datasets (P3) often pair a PA image with a lateral one. | P3 |
| **CT scan** | Computed tomography: many X-rays from different angles combined into a 3-D stack of slices. More detail than a CXR, but more radiation and cost. | A CXR is one shadow photo. A CT is a loaf of bread you can inspect slice by slice. | P2 |
| **DICOM** | The standard file format for medical images. It stores the pixels plus patient and scanner details, and is usually converted to PNG or JPEG for deep learning. | A photo with the patient's chart stapled to it. | P2 |
| **Radiology report** | The radiologist's written description of an image. *Findings* say what is seen ("the heart is enlarged"). The *impression* is the conclusion ("cardiomegaly"). | Findings are the evidence; the impression is the verdict. | P3 |
| **Mediastinum** | The middle of the chest between the two lungs: heart, great vessels, trachea and oesophagus. | The soft-tissue wall between two air-filled lungs. | P3 |
| **Cardiac silhouette** | The heart's outline on an X-ray. With the mediastinum it forms the "cardiomediastinal silhouette". Reports say whether it is normal or enlarged. | The heart's shadow. | P3 |
| **Hilum (hilar)** | Where the bronchi, arteries and veins enter each lung, near the middle of the chest. Brixia's zone borders are drawn relative to these structures. | The lung's root. | P2 |
| **Trachea, carina** | The windpipe, and the point where it splits into the two main bronchi. | A tree trunk and its first fork. | P3 |
| **Costophrenic angle** | The sharp lower outer corner where the diaphragm meets the chest wall. Fluid collects there first and "blunts" it. | The lowest outer corner of each lung. | P3 |
| **Hemidiaphragm** | Each half of the dome-shaped muscle under the lungs. Flattened domes suggest over-inflated lungs, as in COPD. | The lungs' floor. | P3 |
| **Opacity** | Any area that looks whiter (denser) than it should. | Fog on a window that should be clear. | P1 P3 |
| **Ground-glass opacity (GGO)** | A hazy increase in lung density through which vessels are still visible. Typical of COVID-19 pneumonia. | Frosted bathroom glass: blurred but not blocked. | P1 |
| **Consolidation** | Lung air spaces filled with fluid, pus or cells, so the region looks solid white. | A sponge soaked full of water. | P1 P3 |
| **Interstitial vs alveolar** | Two patterns of lung disease. *Interstitial*: the tissue between the air sacs thickens (fine lines). *Alveolar*: the air sacs themselves fill up (dense, fluffy consolidation). "Infiltrate" is the loose word for either. | The walls of a sponge thicken, vs the sponge's holes fill with water. | P2 (Brixia points) |
| **Pleural effusion** | Fluid between the lung and the chest wall. It shows as a white layer at the lung base. | Water pooling at the bottom of a bag. | P1 |
| **Cardiomegaly** | An enlarged heart. On a PA view the heart is wider than about half the chest. | The heart's shadow takes up too much of the picture. | P3 |
| **COPD** | Chronic obstructive pulmonary disease, a long-term blockage of airflow. On X-ray the lungs look over-inflated and the diaphragm looks flat. | Lungs that can't empty fully, so they stay over-filled. | P3 |
| **Pneumonia** | Infection of the lung's air sacs by bacteria or viruses. COVID-19 pneumonia is caused by the SARS-CoV-2 virus. | Air sacs filling with inflammatory fluid, which shows up as consolidation or GGO. | P1 |
| **Tuberculosis (TB)** | A bacterial lung infection. It often shows as patchy opacities and cavities high in the lungs. | A slow infection that leaves shadows and holes. | P2 |
| **Pneumothorax** | Air leaking into the space between the lung and the chest wall, so the lung partly collapses. On the image, a thin lung edge has a dark area with no lung markings beyond it. | A punctured balloon inside a box. Often small and subtle, which is why it is hard to detect. | P2 |
| **Lung nodule / lung cancer** | A nodule is a small round spot (under 3 cm) in the lung. Some nodules are cancer. | A coin-shaped shadow: harmless or malignant? | P2 |
| **Lobes vs zones** | Lobes are anatomy: the right lung has upper, middle and lower lobes; the left lung has only upper and lower. Zones are regions of the image (upper, middle and lower third of each lung) used for scoring and for saying where something is. | Lobes are rooms in a house; zones are stripes drawn on a photo of it. [Picture](figures/lobes-vs-zones.svg). | P2 P3 |
| **Brixia score** | A COVID-19 severity score for CXRs. The image is split into 6 zones, each zone is scored 0–3, and the scores are added to give 0–18. | Six boxes, each graded 0–3, then summed. There's a picture in P2's explainer. | P2 |
| **Computer-aided diagnosis (CAD)** | Software that analyses medical images to *help* the clinician, not to replace them. | A second reader who never tires but can be confidently wrong. | P1 P2 |

---

## 2. Learning from data

| Term | Meaning | Intuition | Used in |
|---|---|---|---|
| **Supervised learning** | Learning to map inputs to known answers (labels) from many examples. | Studying with an answer key. | P1 P2 P3 |
| **Label / class** | The answer attached to an example (for instance "COVID-19"). A *class* is one of the possible answers. | The sticker on each training image. | P1 P2 |
| **Binary / multi-class** | Choosing between 2 classes, or among 3 or more. P1 writes these as "2-C" and "3-C". | A yes/no question vs multiple choice. | P1 P2 |
| **Train / validation / test split** | Train: the data the model learns from. Validation: data used to choose settings. Test: data kept back until the very end to measure real performance. | Homework, a mock exam, the final exam. The final exam must never be seen beforehand. | P1 P2 P3 |
| **Overfitting** | Memorising the training examples instead of learning general patterns. Training scores rise while test scores fall. | A student who memorised last year's answers. | P1 P2 |
| **Generalisation** | Doing well on new data, especially data from other hospitals and machines. | Passing an exam set by a different teacher. | P1 P2 P3 |
| **Shortcut learning** | The model learns a cue that happens to go with the label (which hospital or scanner an image came from, a text marker) instead of the disease itself. A real risk when classes come from different source datasets. | Guessing exam answers from the colour of the paper. | P1 |
| **Zero-shot** | Using a model on a task or dataset it was never trained on, without any examples. | Answering questions in a subject you never studied, from general knowledge. | P2 (CheXzero in Table IV) |
| **Data augmentation** | Creating extra training images with small random edits such as shear, zoom or flips. | Showing the same chest at slightly different angles so the model doesn't depend on exact position. | P1 |
| **Class imbalance** | Some classes have far more examples than others. Plain accuracy then mostly measures the big class. | If 95% of emails are not spam, a filter that never flags anything is "95% accurate". | P1 P2 |
| **SMOTE** | Synthetic Minority Over-sampling Technique. It creates new examples of the rare class by interpolating between existing ones in feature space. | Drawing new points on the line between two real rare-class points. | P2 |
| **Normalisation** | Rescaling pixel values to a fixed range, such as (−1, 1), so training is stable. | Converting all prices to one currency before comparing them. | P1 P2 |
| **Resizing (bilinear interpolation)** | Changing an image's size. Bilinear interpolation computes each new pixel as a weighted average of the four nearest old pixels. | Smoothly stretching or shrinking a photo. | P1 P2 |
| **Hyperparameter** | A setting you choose rather than learn: learning rate, batch size, number of neurons. | The oven temperature, not the cake. | P1 P2 P3 |
| **Batch / iteration / epoch** | Batch: a small group of examples processed together. Iteration: one weight update on one batch. Epoch: one full pass over the training set. | Reading a book a few pages at a time; finishing the whole book once is one epoch. | P1 P2 P3 |
| **Loss function** | A number measuring how wrong the model is. Training tries to make it small. | The penalty score you are trying to minimise. | P1 P2 P3 |
| **Cross-entropy loss** | The usual loss for classification: −log(the probability the model gave the correct answer). | Confidently wrong costs a lot; confidently right costs almost nothing. | P1 P3 |
| **Mean squared error (MSE)** | The average squared difference between predictions and targets. | Average squared distance from the bullseye. | P2 P3 |
| **Gradient** | For every weight, how much the loss would change if that weight changed slightly. | The slope under your feet. | P1 P3 |
| **Gradient descent** | Repeatedly nudging all weights downhill, in the direction that lowers the loss. | Walking downhill in fog by feeling the slope. | P1 P3 |
| **Backpropagation** | The algorithm that computes the gradient for every weight, working backwards from the loss. | Tracing the blame for a mistake back through every step that caused it. | P1 P2 P3 |
| **Learning rate** | How big each downhill step is. | Stride length: too long and you overshoot, too short and it takes forever. | P1 P3 |
| **Optimizer (SGD, Adam)** | The rule that turns gradients into weight updates. Adam adapts the step size for each weight separately. | SGD walks; Adam walks with momentum and a different stride for each direction. | P1 P3 |
| **Softmax** | Turns a list of raw scores into probabilities that add up to 1. | Converting vote counts into percentages. | P1 P3 |
| **One-hot encoding** | Writing class *k* of *K* as a vector of *K* zeros with a single 1 at position *k*. | A row of switches with exactly one switched on. | P2 |
| **Regularisation** | Anything that discourages memorising: dropout, weight penalties, augmentation. | Training with a handicap so the model can't lean on quirks. | P1 |
| **Dropout** | During training, randomly switching off a fraction of the neurons (30% in P1) at every step. | A team that practises with random players missing, so nobody becomes indispensable. | P1 P3 |

---

## 3. Convolutional neural networks

How an image becomes "features", and what pooling does:

```
image 224×224×3 ──[conv: many 3×3 filters]──► feature maps 224×224×64 ──[pool]──► 112×112×64 ──► … ──► 7×7×2048
(R, G, B pixels)    each filter = one          one 2-D map per filter:            smaller,           deep layers:
                    pattern detector           "where does my pattern occur?"     keeps the gist     few pixels, many concepts

max pooling 2×2 (stride 2): keep the largest value in each 2×2 block
┌───┬───┬───┬───┐
│ 1 │ 3 │ 2 │ 0 │          ┌───┬───┐
├───┼───┼───┼───┤          │ 4 │ 2 │
│ 4 │ 2 │ 1 │ 1 │   ───►   ├───┼───┤
├───┼───┼───┼───┤          │ 6 │ 8 │
│ 0 │ 6 │ 5 │ 8 │          └───┴───┘
├───┼───┼───┼───┤
│ 2 │ 1 │ 3 │ 7 │
└───┴───┴───┴───┘
```

| Term | Meaning | Intuition | Used in |
|---|---|---|---|
| **Neuron, weight, bias** | A neuron computes a weighted sum of its inputs, adds a bias, then applies an activation. Training adjusts the weights and biases. | A voter who gives each piece of evidence a different weight, then decides. | all |
| **Layer** | A group of neurons that all read the same input. "Deep" networks stack many layers. | One station on an assembly line. | all |
| **Activation (ReLU, tanh, sigmoid)** | The non-linear function applied after the weighted sum. ReLU = max(0, x); tanh squashes values into (−1, 1); sigmoid into (0, 1). | Without it, any stack of layers would collapse into one linear formula. | all |
| **Convolution, kernel, filter** | A small grid of weights (for example 3×3) slid across the image. At each position it outputs how well that patch matches its pattern. | A stencil swept over a picture that lights up wherever the shape fits. | P1 P2 P3 |
| **Feature map (H × W × C)** | The output of a convolution layer: one 2-D map per filter. H × W is the spatial size and C the number of channels. "28×28×256" means 256 maps, each 28×28. | A stack of transparent sheets, each highlighting where one pattern occurs. | P1 P2 P3 |
| **Channel** | One sheet in that stack. For the input image, the channels are red, green and blue. | One layer of a layered cake. | P1 |
| **Stride** | How many pixels the filter moves at each step. Stride 2 halves the height and width. | Taking every second step. | P1 |
| **Pooling / max pooling** | Shrinking a feature map by summarising each small block. Max pooling keeps the largest value. Output size = ⌊(W − f) / s⌋ + 1 for a window f and stride s. | A thumbnail that keeps the brightest dot of each block, so a small bright lesion survives shrinking. | P1 |
| **Global average pooling (GAP)** | Averaging each whole channel down to one number, so H×W×C becomes C. | Summarising each sheet by its average brightness. It turns maps of *any* size into a vector of fixed length. | P1 P2 P3 |
| **1×1 convolution** | A convolution that looks at one pixel position at a time but mixes all the channels. Used to change the number of channels. | Re-mixing the paints at each spot without blurring the picture. | P1 |
| **Batch normalisation (BN)** | Re-centres and rescales each channel using statistics of the batch, then applies two learned numbers per channel (γ, β). It also stores a running mean and variance, which are not trained. | Re-zeroing a scale before each weighing so readings don't drift. | P1 |
| **Dense / fully connected layer** | Every input connects to every output. Usually the final decision layers. | A committee where every member hears every piece of evidence. | P1 P3 |
| **Receptive field** | The region of the input image that affects one value in a feature map. It grows with depth. | Early layers peek through a keyhole; deep layers see the whole room. | P1 |
| **Feature hierarchy** | Shallow layers detect simple local patterns (edges, textures) at high resolution. Deep layers detect complex, abstract ones (organ shapes, disease patterns) at low resolution. | Letters → words → sentences. P1 is built on this idea. | P1 |
| **Trainable vs frozen parameters** | Trainable parameters change during training; frozen ones (for example a pre-trained backbone) stay fixed. **Both still cost computation at prediction time.** | Furniture you can rearrange vs furniture bolted down: both take up the room. | P1 P2 |
| **Backbone and head** | The backbone is the large part that extracts features (for example ResNet). The head is the small task-specific part on top of it. | The engine and the steering wheel. | P1 P2 P3 |
| **ImageNet** | About 1.28 million everyday photos in 1,000 classes. The standard source of pre-trained weights. | General visual schooling before medical specialisation. | P1 P2 P3 |
| **Pre-trained model / transfer learning** | Starting from a network trained on a big dataset and reusing what it learned (edges, textures, shapes) for a new task with less data. | A trained photographer learns to read X-rays faster than a complete beginner. | P1 P2 P3 |
| **Fine-tuning vs feature extraction** | Fine-tuning keeps training the pre-trained weights. Feature extraction freezes them and trains only a new head. **All three papers mostly freeze their backbones.** | Retraining the photographer vs handing them a new checklist. | P1 P2 P3 |
| **ResNet / residual (skip) connection** | ResNet adds each block's input to its output (x + F(x)), so signals and gradients can bypass the block. ResNet50V2 is the 50-layer "pre-activation" version. | An express lane next to every station of the assembly line. | P1 |
| **Vanishing gradient** | In very deep networks, gradients can shrink towards zero on the way back, so early layers stop learning. Skip connections fix this. | A whisper passed down a long line of people. | P1 |
| **Inception module (InceptionV3)** | Runs filters of several sizes in parallel on the same input (1×1, 3×3, and larger ones built from stacked smaller filters), then stacks the results. | Looking at the same spot through three magnifying glasses at once. | P1 |
| **DenseNet** | Inside a block, each layer receives the feature maps of *all* earlier layers. This encourages features to be reused. | Every student in the class gets copies of all the earlier students' notes. | P3 |
| **EfficientNet (V2-L)** | A family of CNNs scaled up evenly in depth, width and resolution. V2-L is the large version, about 118 million parameters. | A well-proportioned building rather than one that is just taller. | P2 |
| **Vision Transformer (ViT), Swin Transformer** | Image models built from transformer layers instead of convolutions. The image is cut into patches, which are treated like words. Swin computes attention inside shifting windows to keep the cost down. | Reading an image as a sentence of patches. | P2 (baseline S-T) P3 |
| **Feature fusion** | Combining features from several layers or models. *Concatenation* stacks them, so the sizes add up. *Element-wise addition* sums them; the sizes must match and stay the same. | Stapling two reports together vs merging two opinions into one. | P1 |
| **Grad-CAM** | A heat map of the image regions that most influenced a prediction, computed from the gradients flowing into the last convolution layer. | Asking the network "where were you looking?". Useful, but not proof that its reasoning is right. | P1 P3 |
| **Segmentation / U-Net** | Labelling every pixel (for example lung or not lung). U-Net is the standard network for medical segmentation. | Colouring inside the lines before analysing. | P2 |

---

## 4. Measuring results

```
                         PREDICTED
                    disease      healthy
ACTUAL  disease  │    TP     │     FN     │   recall (sensitivity) = TP / (TP + FN)
        healthy  │    FP     │     TN     │   specificity          = TN / (TN + FP)
                       │
          precision = TP / (TP + FP)          accuracy = (TP + TN) / everything
```

| Term | Meaning | Intuition | Used in |
|---|---|---|---|
| **Confusion matrix** | A table counting, for each true class, how often each class was predicted. The diagonal holds the correct answers. **Check which axis is "true"**: it differs between papers. | A tally of every kind of mistake. It shows what one accuracy number hides. | P1 P2 |
| **TP / FP / FN / TN** | True positive: sick and flagged. False positive: healthy but flagged. False negative: sick but missed. True negative: healthy and cleared. | In screening, the false negatives (missed disease) are usually the costly ones. | P1 P2 |
| **Accuracy** | The fraction of all predictions that are correct. | Misleading when the classes are imbalanced. | P1 P2 |
| **Precision** | Of the cases flagged as disease, the fraction that really have it. | "When the alarm rings, how often is there a fire?" | P1 P2 |
| **Recall / sensitivity** | Of the cases that have the disease, the fraction that were flagged. | "Of all the fires, how many did the alarm catch?" | P1 P2 |
| **Specificity** | Of the healthy cases, the fraction that were cleared. | "How rarely does it cry wolf?" | P2 |
| **F1 score** | The harmonic mean of precision and recall. It is high only if both are high. | A grade that punishes being good at one and bad at the other. | P1 P2 |
| **Balanced accuracy** | The average of the per-class recalls, so every class counts equally whatever its size. | Each class gets one equal vote. | used here to re-read P1 and P2 |
| **MCC** | Matthews correlation coefficient: one score from −1 to 1 that uses all four cells of the matrix. 0 means no better than chance. Stays honest under imbalance. | The fairest single number when one class dominates. | P2 |
| **ROC curve / AUC** | ROC plots the true-positive rate against the false-positive rate as the decision threshold moves. AUC is the area under that curve: 1.0 is perfect, 0.5 is a coin flip. | How well the model ranks sick cases above healthy ones, over every threshold. | P1 P2 |
| **p-value, Wilcoxon signed-rank test** | The Wilcoxon test checks whether paired results (model A vs model B on the same items) differ by more than chance would explain. p < 0.05 is the usual "significant" cut-off. | "Could this win be luck?" A small p says probably not. It says nothing about whether the win is large or useful. | P1 P2 |
| **Baseline / state of the art (SOTA)** | A baseline is a reference model to beat. SOTA is the best published result. | The record to beat. Only fair if everyone ran the same race: same data, same split. | all |
| **Ablation study** | Removing or swapping one part at a time to measure what it contributes. | Taking ingredients out of a recipe one at a time. | P1 P2 P3 |

---

## 5. Writing text with networks

```
X-ray ─►[ CNN encoder ]─► feature vector v
                               │  (v is available at every step)
          startseq ─►[ LSTM ]─► "the"
             "the" ─►[ LSTM ]─► "lungs"        each step sees: v + all the words so far
           "lungs" ─►[ LSTM ]─► "are"          and outputs: a probability for every word
             "are" ─►[ LSTM ]─► "clear"        in the vocabulary
           "clear" ─►[ LSTM ]─► endseq
```

| Term | Meaning | Intuition | Used in |
|---|---|---|---|
| **Token / tokenisation** | Splitting text into units (here, words) and giving each one an integer ID. | Turning a sentence into a list of dictionary page numbers. | P3 |
| **Vocabulary / unknown token** | The fixed list of words the model can use (P3 keeps the 1,004 most frequent). Rarer words are replaced by `<unk>`. | A phrasebook; anything outside it becomes "something". | P3 |
| **Start / end tokens** | Special words that mark where a report begins and ends. P3's figures show `startseq`. | "Over" and "out" on a radio. | P3 |
| **Word embedding** | A learned vector for each word, arranged so that words with similar meanings sit close together. | Coordinates on a map of meaning: "effusion" lands near "fluid". | P3 |
| **Cosine similarity** | How closely two vectors point the same way: 1 = same direction, 0 = unrelated, −1 = opposite. Their lengths don't matter. | Comparing the direction of two arrows, not their length. | P3 (reward r<sub>1</sub>) |
| **Recurrent neural network (RNN)** | A network that reads a sequence one item at a time, carrying a memory forward. | Reading word by word while keeping the gist in mind. | P3 |
| **LSTM** | An RNN with gates that decide what to remember, what to forget and what to output, so it can hold information over long sequences. | A notebook with an eraser and a highlighter. | P3 |
| **Hidden state** | The vector an RNN passes from one step to the next: its running summary so far. | Short-term memory. | P3 |
| **Encoder–decoder** | One network turns the input into a vector (the encoder); another turns that vector into an output sequence (the decoder). | A listener who takes notes, and a writer who works from the notes. | P3 |
| **Attention / multi-head attention** | Lets the model weight the most relevant parts of its input for each output it produces. Multi-head means several attention patterns run in parallel. | A highlighter that moves as each word is written. | P3 |
| **Transformer / self-attention** | A network in which every token looks at every other token at once (self-attention), instead of reading one step at a time like an LSTM. Most recent report generators are transformers (R2Gen, METransformer, KiUT). | A meeting where everyone hears everyone at once, instead of passing notes down a line. | P3 |
| **Teacher forcing** | During supervised training, the decoder is fed the *true* previous word, not its own guess. | Practising with the answer key. Fast, but not the same as writing alone, which is one reason RL fine-tuning helps (P3). | P3 |
| **Greedy decoding / beam search** | Greedy decoding takes the single most likely word at each step. Beam search keeps the *B* best partial sentences and extends all of them. | Greedy always takes the best-looking fork; beam search sends *B* explorers down different paths. | P3 |
| **BLEU-n** | The share of the generated text's 1- to n-word chunks (n-grams) that also appear in the reference text, with a penalty for being too short. Range 0–1. BLEU-4 is the strictest common version. | Counting word chunks that match the model answer. | P3 |
| **METEOR** | Matches words between generated and reference text, also accepting word stems and synonyms, and balances precision and recall. | Like BLEU, but it gives credit for "enlarged" vs "enlargement". | P3 |
| **ROUGE-L** | Based on the longest common subsequence: the same words in the same order, gaps allowed. | How much of the reference "storyline" your text follows, in order. | P3 |
| **CIDEr** | Like BLEU, but rare, informative n-grams count more than common ones (TF-IDF weighting). | Rewards the specific finding, not the boilerplate "the lungs are clear". | P3 |
| **Clinical-efficacy metrics** | Scores that check medical correctness, for example extracting findings (with a labeller such as CheXpert) from the generated and reference reports and comparing them. | Grading the diagnosis, not the wording. P3 doesn't report these. | P3 |

---

## 6. Reinforcement learning

```mermaid
flowchart LR
    A["Agent<br/>chooses actions"] -- "action" --> E["Environment<br/>reacts"]
    E -- "new state" --> A
    E -- "reward" --> A
```

| Term | Meaning | Intuition | Used in |
|---|---|---|---|
| **Reinforcement learning (RL)** | Learning by trial and error: an agent takes actions, receives rewards, and changes its behaviour to get more reward. | Learning a game by playing it, with only the score as feedback. | P3 |
| **Agent / environment** | The agent decides; the environment is everything it acts on. In P3, the agent writes words, and the environment is the image plus the report so far. | The player and the board. | P3 |
| **State** | What the agent knows at a given moment. In P3: the image and the words generated so far. | The current position on the board. | P3 |
| **Action** | A choice the agent makes. In P3: the next word. | A move. | P3 |
| **Reward** | A number that scores the outcome. In P3: how well the finished report matches the image and the reference report. | Points at the end of the game. | P3 |
| **Return** | The total reward from now until the end. In P3 the reward arrives when the report is finished, so the return is that final score. | The final score, not the score of one move. | P3 |
| **Policy** | The agent's strategy: a probability for each action given the state. | The player's style of play. | P3 |
| **Value function** | The expected return from a state if the agent keeps following its policy. | A chess engine's evaluation bar: who is winning from here? | P3 |
| **Actor–critic** | Two learners. The actor (the policy) chooses actions; the critic (the value function) judges how good the situation is, which gives the actor a less noisy learning signal. | A player, and a coach who says "that move turned out better than I expected". | P3 |
| **Advantage** | The reward actually obtained minus the value the critic expected. If it is positive, the action did better than expected, so make it more likely. | Beating the bookmaker's odds. | P3 |
| **On-policy vs off-policy** | On-policy methods learn only from actions taken by the current policy. Off-policy methods can learn from actions taken by another policy, such as an older copy. | Learning from today's games vs also learning from recordings of your older games. | P3 |
| **Curriculum learning** | Training on easy versions of the task first, then on harder ones. | Finishing other people's sentences before writing whole paragraphs. | P3 |
| **Exploration vs exploitation** | Trying new actions to find better ones vs repeating the actions known to work. | A new restaurant vs your favourite one. | P3 |
| **Reward hacking** | The agent raises its reward in ways that miss the real goal, for example by producing boilerplate that scores high BLEU. | Teaching to the test. It matters when the reward *is* the evaluation metric. | P3 |

---

## 7. Optimization without gradients

| Term | Meaning | Intuition | Used in |
|---|---|---|---|
| **Extreme Learning Machine (ELM)** | A network with one hidden layer whose input weights and biases are random and never trained. Only the output weights are computed, in a single step, by least squares. | Shine the features through many randomly angled lenses, then solve exactly for the best weighted vote of the lens readings. | P2 |
| **Least squares** | Choosing parameters that minimise the sum of squared errors. | Fitting a straight line through scattered points. | P2 |
| **Moore–Penrose pseudoinverse (H†)** | A generalised matrix inverse. C = H†T is the least-squares solution of H·C ≈ T, even when H is not square (`numpy.linalg.pinv`). | "The best possible fit" in one line of linear algebra. | P2 |
| **Metaheuristic** | A general-purpose search strategy, often inspired by nature, that finds good solutions without gradients by trying many candidates. | Searching for the lowest valley with a team of hikers instead of a map. | P2 |
| **Population-based search** | Keeping many candidate solutions at once and improving them together. | A search party rather than a lone explorer. | P2 |
| **Genetic algorithm (GA)** | A population-based search that combines candidates (crossover) and changes them at random (mutation), keeping the fittest. P2 uses a GA-tuned ELM as a baseline. | Breeding better solutions over generations. | P2 |
| **Imperialist Competitive Algorithm (ICA)** | A population-based search in which the best candidates become "imperialists" and the rest become "colonies" that move towards them. Empires compete, and weak ones collapse until only one is left. | Countries absorbing smaller ones until one empire rules; its ruler is the answer. P2's explainer has the details. | P2 |
| **Cost / fitness function** | The number the search tries to minimise (cost) or maximise (fitness). In P2 it is the ELM's training error. | The score each candidate receives. | P2 |
