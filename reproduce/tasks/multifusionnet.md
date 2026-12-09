# Spec: MultiFusionNet reproduction notebook

**Output file:** `reproduce/multifusionnet.py`, in jupytext "percent" format (`# %%` code cells, `# %% [markdown]` text cells). It is converted to `reproduce/notebooks/multifusionnet.ipynb` and must run top to bottom on Kaggle (GPU), on Colab (GPU), and locally with `SMOKE=1` (CPU, synthetic data). One self-contained file, with no imports from this repo.

**Source of truth:** `papers/1-multifusionnet/EXPLAINED.md` §5 (architecture), §6 (data, training), §7 (numbers) and §9 (the bugs in the released code, all of which must be fixed here).

**Style (the supervisor's pattern, modernised):**
- Keras functional API, with UPPER_CASE constants at the top (as in `MultifusionNet.py`: batch_size = 32, 224×224, epochs = 100).
- Frozen ImageNet backbones, taps taken with `get_layer(name).output`, `MaxPooling2D`, `concatenate`.
- Keras 3 and backend-agnostic: use `keras.ops` and never `tf.*`.
- One-line comments, and only where they explain *why*.

## Cells, in order

1. **Markdown:** what is reproduced (Table 3, 3-class and 2-class, plus the DarkCovid-Net external test) and the known deviations: the merged Cov-Pneum set is not public, so it is rebuilt from two Kaggle sets without COVIDx, and cached mode has no augmentation. Also give the expected runtime.
2. **Setup:**
   - `os.environ.setdefault("KERAS_BACKEND", "tensorflow")` before `import keras`.
   - Imports: os, re, math, json, subprocess, pathlib, numpy, pandas, PIL.Image, keras, sklearn.metrics, sklearn.model_selection.GroupShuffleSplit, scipy.stats.binomtest.
   - `SMOKE = os.environ.get("SMOKE") == "1"`.
   - `keras.utils.set_random_seed(0)`.
   - If a GPU is visible and the run is not SMOKE: `keras.mixed_precision.set_global_policy("mixed_float16")`.
3. **CONFIG:** IMG = 224 · BATCH = 32 · EPOCHS = 100 · LR = 1e-3 · DROPOUT = 0.3 · DENSE = 256 · SEEDS = [0, 1, 2] · VARIANTS = ["TL-R50V2", "TL-IncV3", "M1", "M2", "M3", "M4"] · SPLIT_FRAC = (12157, 3219, 5896), normalised to fractions · NORMAL_TARGET = 11152 · MODE = "cached" ("faithful" is optional) · WORK = Path("/tmp/chexrepro/mfn") · RESULTS = Path("/kaggle/working/results") if Path("/kaggle/working") exists, else Path("results"). SMOKE overrides: EPOCHS = 1, SEEDS = [0], weights None, synthetic data.
4. **Library cells (models), with these exact names:**
   - `RESNET_TAPS = [("conv3_block3_2_conv", 4), ("conv4_block6_3_conv", 1), ("conv3_block4_3_conv", 2), ("conv2_block3_3_conv", 4)]`, as (layer, max-pool factor) pairs. Shapes at 224: 28×28×128, 7×7×1024, 14×14×512, 28×28×256.
   - `inception_taps(base)`: returns the outputs of the `keras.layers.Conv2D` layers in `base.layers` with `filters == 384`, `kernel_size` in `{(1, 1), (3, 3)}` and a 5×5 output, in layer order. Assert there are exactly 4. Add a comment: Table 1 lists 384/448/384/448 channels, but the paper's parameter count implies 4 × 384, and we follow the count.
   - `build_backbones(weights)`: one shared `inp = keras.Input((IMG, IMG, 3))`; `ResNet50V2(include_top=False, weights=weights, input_tensor=inp)` and `InceptionV3(include_top=False, weights=weights, input_tensor=inp)`. Set every layer's `trainable = False`. Return `inp, base_r, base_i`.
   - `fdsfm_resnet(base_r)`: max-pool each tap by its factor (factor 1 = no pooling), then `concatenate([FM1, FM2, FM3, FM4, base_r.output])`, giving 7×7×3968.
   - `fdsfm_inception(base_i)`: `concatenate([*inception_taps(base_i), base_i.output])`, giving 5×5×3584.
   - `tap_model(weights)`: `keras.Model(inp, [fdsfm_resnet(...), fdsfm_inception(...)])`, used only for caching.
   - `branch(x)`: `BatchNormalization()` → `Conv2D(2048, 1, activation="relu")` → `GlobalAveragePooling2D()`.
   - `head(z, n_classes)`: `Dropout(DROPOUT)` → `Dense(DENSE, "relu")` → `Dense(n_classes, "softmax", dtype="float32")`. Dropout really is applied here; in the released code it never ran.
   - `build_variant(name, n_classes)`: inputs `r = keras.Input((7, 7, 3968))` and `i = keras.Input((5, 5, 3584))`. Every variant model takes `[r, i]`, even when it ignores one. Final maps are `last_r = Lambda(lambda t: t[..., -2048:])(r)`, and likewise `last_i`.
     - M4 = `head(Add()([branch(r), branch(i)]))`
     - M1 = `head(branch(r))`
     - M2 = `head(branch(i))`
     - M3 = `head(Add()([GAP(last_r), GAP(last_i)]))`. Add a comment: assumption, final maps only, because the paper does not detail M3.
     - TL-R50V2 = `head(GAP(last_r))`
     - TL-IncV3 = `head(GAP(last_i))`
     - An unknown name raises `ValueError`.
   - `build_full_m4(n_classes, weights)`: images → backbones → both FDSFMs → branches → Add → head, as one model. Faithful mode and the parameter check use it.
5. **The run marker:** a markdown cell whose first line is exactly `# ## Run`. Tests execute only the code above this cell.
6. **Data:**
   - `dataset_root(slug)`: if `Path("/kaggle/input") / slug.split("/")[1]` exists, return it; otherwise `import kagglehub; return Path(kagglehub.dataset_download(slug))`. Add a markdown note on Colab authentication with a Kaggle API token.
   - **Radiography** (`tawsifurrahman/covid19-radiography-database`): `*.png` files whose parent directory is `images` and whose grandparent is `COVID` (covid), `Normal` (normal) or `Viral Pneumonia` (pneumonia). Skip `Lung_Opacity` and anything under `masks`. Patient key = the file stem (this set has no patient IDs).
   - **Kermany** (`paultimothymooney/chest-xray-pneumonia`): `*.jpeg` files under directories named `NORMAL` / `PNEUMONIA`. Skip `__MACOSX`. The set holds a duplicated nested copy (`chest_xray/chest_xray/...`), so de-duplicate by file name, keeping the first. Patient key = `re.search(r"(person\d+)", name)`, otherwise `re.search(r"(IM-\d+)", name)`, otherwise the stem.
   - Build a DataFrame with columns path, label, source, patient. Keep all covid and pneumonia images; sample normal down to NORMAL_TARGET (seed 0) when more exist. Print the counts beside the paper's 4,296 / 5,824 / 11,152.
   - **Split** by patient with `GroupShuffleSplit` twice (test first, then validation from the rest), seed 0. Assert that no patient appears in two splits. Print class counts per split.
   - The 2-class task is the same split restricted to covid + normal.
   - **External set:** `git clone --depth 1 https://github.com/muhammedtalo/COVID-19 WORK/darkcovid` if absent. In the `X-Ray Image DataSet` folders, `Covid-19` is covid, `No_findings` is normal and `Pneumonia` is pneumonia. On failure, print why and skip.
   - **SMOKE:** write synthetic 224×224 PNGs (12 per class, a class-dependent bright square), with 2 fake patients per image group, plus a synthetic external set of 6 per class.
7. **Image loading:** PIL open → `convert("RGB")` → `resize((IMG, IMG), Image.BILINEAR)` → float32 → `keras.applications.resnet_v2.preprocess_input`, which scales to (−1, 1); InceptionV3's preprocessing is the same mode. Use a `keras.utils.PyDataset` for images (workers=4).
8. **Cached mode:**
   - Run `tap_model` in batches and write with `np.lib.format.open_memmap` to `WORK/r_<split>.npy` (float16, N×7×7×3968) and `WORK/i_<split>.npy` (float16, N×5×5×3584). Skip a file when it already exists with the right shape, and print the GB written.
   - For training, load the train and validation arrays into RAM (`np.asarray`), and feed batches through a `PyDataset` that shuffles every epoch and casts to float32.
9. **Training:**
   - For each task (3-class, 2-class) × variant × seed: `keras.utils.set_random_seed(seed)`, compile with `Adam(LR)` and categorical cross-entropy, then fit for EPOCHS.
   - Keep the weights with the best validation accuracy, via `ModelCheckpoint(save_weights_only=True, save_best_only=True, monitor="val_accuracy")`. Reload them and predict on test once.
10. **Faithful mode** (only when MODE == "faithful"): `build_full_m4` with ImageNet weights, 3-class, seed 0, images with `RandomZoom(0.1)` and `RandomShear(0.1)` when `keras.layers` has it (otherwise print that shear is skipped). Train for EPOCHS and evaluate on test.
11. **Metrics:**
    - From `sklearn.metrics`: accuracy, balanced accuracy, macro-F1, per-class precision / recall / F1, MCC, and one-vs-rest ROC-AUC computed with each class's own probability column (the released code used the wrong column).
    - A confusion matrix printed with "true \ predicted" titles.
    - Per-source accuracy on the test set.
    - External-set metrics (3-class and 2-class) for M4.
    - McNemar exact test, seed 0, test set: M4 against each other variant, using `binomtest` on the discordant pairs.
12. **Results:** a table of mean ± sd over seeds beside the paper's Table 3 (3-class / 2-class):

    | Variant | Paper (3-class / 2-class) |
    |---|---|
    | TL-R50V2 | 91.74 / 94.78 |
    | TL-IncV3 | 93.87 / 95.74 |
    | M1 | 94.01 / 97.82 |
    | M2 | 94.18 / 97.47 |
    | M3 | 95.95 / 98.05 |
    | M4 | 97.21 / 99.60 |
    | M4, DarkCovid-Net | 95.96 / 98.25 |

    Save it to `RESULTS/multifusionnet_results.csv`, with per-run JSON alongside.
13. **Parameter check:** `m = build_full_m4(3, weights=None)`. Print and assert `m.count_params() == 61_393_699` and the trainable count (sum of `keras.ops.size` over `m.trainable_weights`) `== 16_011_011`.

## Edge cases
- Kaggle notebooks have no internet unless it is switched on. Print a clear message whenever kagglehub, the git clone or the ImageNet weights fail.
- Grayscale or RGBA images: `convert("RGB")`.
- An empty class after filtering raises a clear error.

## Acceptance
- `tests/test_multifusionnet.py` (CPU, `KERAS_BACKEND=torch`, weights=None) checks:
  1. the parameter counts above;
  2. the tap-model output shapes (7, 7, 3968) and (5, 5, 3584);
  3. that every variant builds, and that predicting on random inputs of batch 2 gives shape (2, n) with rows summing to 1.
- `SMOKE=1 python reproduce/multifusionnet.py` finishes on CPU in under 5 minutes and writes the results CSV.
