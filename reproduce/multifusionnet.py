# %% [markdown]
# # MultiFusionNet, reproduced
#
# Rebuilds **MultiFusionNet** (Agarwal, Arya & Meena, *Soft Computing* 2024) from `papers/1-multifusionnet/EXPLAINED.md`
# and checks the paper's Table 3: six variants, 3-class (COVID-19 / normal / pneumonia) and 2-class (COVID-19 / normal),
# plus the external DarkCovid-Net test.
#
# **Fixed from the released code** (explainer §9):
# - the Inception branch is built;
# - each ResNet tap is taken once;
# - dropout is applied;
# - inputs are scaled to (−1, 1);
# - ROC uses each class's own column.
#
# **Deviations from the paper:**
# - The paper's merged Cov-Pneum set was never published. It is rebuilt here from the COVID-19 Radiography Database and
#   Kermany's pneumonia set, without COVIDx, so there are fewer COVID-19 images (3,616 against 4,296).
# - The Radiography set copied 1,341 normal and 1,345 viral-pneumonia images from Kermany's set under new names. With
#   `DEDUP = True` those copies are dropped (the Radiography metadata names each image's source), so one picture cannot
#   sit in both train and test. The paper does not say whether it removed them.
# - In the default `MODE = "cached"`, the frozen backbones run once and only the heads train, so the paper's shear and
#   zoom augmentation is dropped. `MODE = "faithful"` trains M4 end to end with augmentation.
# - Splits keep each patient in one split where the file name identifies the patient. The best epoch is chosen on
#   validation, and training stops after `PATIENCE` epochs without a better one. The paper describes none of these.
# - DarkCovid-Net's COVID-19 images come from Cohen's GitHub collection, which is probably also among the Radiography
#   set's sources, so the "external" COVID-19 accuracy may be optimistic.
#
# **Runtime (estimate, not measured; Kaggle T4 or P100):** about 15 min to cache the features, then about 1–2 h per seed
# for all six variants and both tasks. Each run prints its minutes. `SEEDS = [0]` is a first pass; use `[0, 1, 2]` for
# the final table.
#
# **Backend:** Keras runs on PyTorch here (preinstalled on Kaggle and Colab), so the notebook behaves as it did in the
# local tests. To use TensorFlow instead, set `KERAS_BACKEND=tensorflow` before the first cell.
#
# **Kaggle:**
# 1. Add Input → "COVID-19 Radiography Database" (tawsifurrahman) and "Chest X-Ray Images (Pneumonia)" (paultimothymooney).
# 2. Settings → Accelerator: GPU, and Internet on (needed for the ImageNet weights and DarkCovid-Net).
#
# **Colab:** use a GPU runtime. The data comes through `kagglehub`: run `kagglehub.login()` once, or set `KAGGLE_USERNAME`
# and `KAGGLE_KEY` in Colab secrets.

# %%
import os

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")  # if TensorFlow gets imported, it must not grab the whole GPU
import json
import math
import re
import subprocess
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest
from sklearn import metrics as skm
from sklearn.model_selection import GroupShuffleSplit

SMOKE = os.environ.get("SMOKE") == "1"  # tiny synthetic run on CPU, to check the code end to end
keras.utils.set_random_seed(0)


def has_gpu():
    if keras.backend.backend() == "tensorflow":
        import tensorflow as tf

        return bool(tf.config.list_physical_devices("GPU"))
    if keras.backend.backend() == "torch":
        import torch

        return torch.cuda.is_available()
    return False


if has_gpu() and not SMOKE:
    keras.mixed_precision.set_global_policy("mixed_float16")

# %%
IMG = 224
BATCH = 32
EPOCHS = 100
LR = 1e-3
DROPOUT = 0.3
DENSE = 256
SEEDS = [0]  # [0, 1, 2] for the final table (3× the time)
VARIANTS = ["TL-R50V2", "TL-IncV3", "M1", "M2", "M3", "M4"]
SPLIT = np.array([12157, 3219, 5896]) / 21272  # the paper's train / validation / test sizes
NORMAL_TARGET = 11152  # the paper's number of normal images
MODE = os.environ.get("MFN_MODE", "cached")  # "faithful" = M4 end to end with shear/zoom augmentation
DEDUP = True  # drop the Radiography set's renamed copies of Kermany images
PATIENCE = 20  # stop after 20 epochs without a better validation accuracy; None = all EPOCHS, as in the paper
WEIGHTS = "imagenet"
CLASSES = ["covid", "normal", "pneumonia"]  # 2-class = the first two
TASKS = [("3-class", CLASSES), ("2-class", CLASSES[:2])]
WORK = Path("/tmp/chexrepro/mfn")
RESULTS = Path("/kaggle/working/results") if Path("/kaggle/working").exists() else Path("results")
PAPER = {  # Table 3 accuracy (%), 3-class / 2-class
    "TL-R50V2": (91.74, 94.78), "TL-IncV3": (93.87, 95.74), "M1": (94.01, 97.82),
    "M2": (94.18, 97.47), "M3": (95.95, 98.05), "M4": (97.21, 99.60), "M4 external": (95.96, 98.25),
}
if SMOKE:
    EPOCHS, WEIGHTS = 1, None
    WORK = Path("/tmp/chexrepro/mfn_smoke")
    RESULTS = WORK / "results"
WORK.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## The model
# - **FDSFM:** each backbone's four taps are pooled to one grid size and concatenated with its final map.
# - **Branches:** BN → 1×1 conv → GAP on each FDSFM output, and the two branch vectors are added.
# - **Head:** dropout → Dense 256 → softmax.
#
# The variants reuse the same cached taps.

# %%
RESNET_TAPS = [("conv3_block3_2_conv", 4), ("conv4_block6_3_conv", 1),  # (layer, max-pool factor): FM1–FM4
               ("conv3_block4_3_conv", 2), ("conv2_block3_3_conv", 4)]


def inception_taps(base):
    # Table 1 lists 384/448/384/448 channels, but the paper's parameter count implies 4 × 384; we follow the count
    taps = [l.output for l in base.layers
            if isinstance(l, keras.layers.Conv2D) and l.filters == 384
            and tuple(l.kernel_size) in {(1, 1), (3, 3)} and tuple(l.output.shape[1:3]) == (5, 5)]
    assert len(taps) == 4, f"expected 4 Inception taps, found {len(taps)}"
    return taps


def build_backbones(weights):
    inp = keras.Input((IMG, IMG, 3))
    base_r = keras.applications.ResNet50V2(include_top=False, weights=weights, input_tensor=inp)
    base_i = keras.applications.InceptionV3(include_top=False, weights=weights, input_tensor=inp)
    base_r.trainable = False
    base_i.trainable = False
    return inp, base_r, base_i


def fdsfm_resnet(base_r):
    maps = []
    for name, factor in RESNET_TAPS:
        x = base_r.get_layer(name).output
        maps.append(keras.layers.MaxPooling2D(factor)(x) if factor > 1 else x)
    return keras.layers.Concatenate()([*maps, base_r.output])  # 7×7×3968


def fdsfm_inception(base_i):
    return keras.layers.Concatenate()([*inception_taps(base_i), base_i.output])  # 5×5×3584


def tap_model(weights):
    inp, base_r, base_i = build_backbones(weights)
    return keras.Model(inp, [fdsfm_resnet(base_r), fdsfm_inception(base_i)], name="taps")


def branch(x):
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Conv2D(2048, 1, activation="relu")(x)
    return keras.layers.GlobalAveragePooling2D()(x)


def head(z, n_classes):
    z = keras.layers.Dropout(DROPOUT)(z)  # applied here; in the released code it never ran
    z = keras.layers.Dense(DENSE, activation="relu")(z)
    return keras.layers.Dense(n_classes, activation="softmax", dtype="float32")(z)


def build_variant(name, n_classes):
    r = keras.Input((7, 7, 3968))
    i = keras.Input((5, 5, 3584))
    gap = keras.layers.GlobalAveragePooling2D
    last_r = keras.layers.Lambda(lambda t: t[..., -2048:])(r)  # the backbone's own final map
    last_i = keras.layers.Lambda(lambda t: t[..., -2048:])(i)
    if name == "M4":
        z = keras.layers.Add()([branch(r), branch(i)])
    elif name == "M1":
        z = branch(r)
    elif name == "M2":
        z = branch(i)
    elif name == "M3":  # assumption: final maps only, as the paper does not detail M3
        z = keras.layers.Add()([gap()(last_r), gap()(last_i)])
    elif name == "TL-R50V2":
        z = gap()(last_r)
    elif name == "TL-IncV3":
        z = gap()(last_i)
    else:
        raise ValueError(f"unknown variant {name}")
    return keras.Model([r, i], head(z, n_classes), name=name)


def build_full_m4(n_classes, weights, augment=()):
    taps = tap_model(weights)
    inp = keras.Input((IMG, IMG, 3))
    x = inp
    for layer in augment:
        x = layer(x)
    r, i = taps(x)
    return keras.Model(inp, head(keras.layers.Add()([branch(r), branch(i)]), n_classes), name="MultiFusionNet")


def trainable_count(model):
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


# %% [markdown]
# ## Run

# %%
m = build_full_m4(3, weights=None)  # same architecture as with ImageNet weights, nothing to download
print(f"parameters {m.count_params():,} (paper 61,393,699) · trainable {trainable_count(m):,} (paper 16,011,011)")
assert m.count_params() == 61_393_699 and trainable_count(m) == 16_011_011
del m

# %% [markdown]
# ## Data
# The data is Cov-Pneum, rebuilt. A **patient** key keeps one person's images in a single split. Kermany's file names
# carry one (`person123_…`, `IM-0115-…`); the Radiography set has none, so each image counts as its own patient there.

# %%
RADIOGRAPHY = {"COVID": "covid", "Normal": "normal", "Viral Pneumonia": "pneumonia"}
DARK = {"Covid-19": "covid", "No_findings": "normal", "Pneumonia": "pneumonia"}


def dataset_root(slug):
    name, kaggle = slug.split("/")[1], Path("/kaggle/input")
    hit = next(kaggle.glob(f"**/{name}"), None) if kaggle.exists() else None
    if hit is not None:
        return hit
    import kagglehub  # Colab or local: downloads once into ~/.cache/kagglehub (Colab may need kagglehub.login() first)

    return Path(kagglehub.dataset_download(slug))


def kermany_copies(root):
    """Radiography file stems whose metadata URL is Kermany's set (lower case, no extension)."""
    stems = set()
    for x in root.rglob("*.metadata.xlsx"):
        try:
            meta = pd.read_excel(x)
        except Exception as e:
            print(f"could not read {x.name}: {e}")
            continue
        url = next((c for c in meta.columns if "url" in str(c).lower()), None)
        if url is not None:
            hit = meta[url].astype(str).str.contains("chest-xray-pneumonia", case=False)
            stems |= set(meta.iloc[:, 0][hit].astype(str).str.lower().str.replace(r"\.(png|jpe?g)$", "", regex=True))
    return stems


def radiography_rows(root):
    drop, rows, dropped = (kermany_copies(root) if DEDUP else set()), [], 0
    for p in sorted(root.rglob("*.png")):
        cls_dir = p.parent.parent if p.parent.name == "images" else p.parent  # newer releases add images/ and masks/
        if "masks" in p.parts or cls_dir.name not in RADIOGRAPHY:
            continue
        if p.stem.lower() in drop:
            dropped += 1
            continue
        rows.append((str(p), RADIOGRAPHY[cls_dir.name], "radiography", "rad:" + p.stem))
    if DEDUP:
        print(f"dropped {dropped} Radiography copies of Kermany images (expected about 2,686)")
        if dropped == 0:
            print("WARNING: no copies found in the metadata; duplicates may cross splits and inflate accuracy")
    return rows


def kermany_rows(root):
    rows, seen = [], set()
    for p in sorted(root.rglob("*.jpeg")):
        key = (p.parent.name, p.name)  # the Kaggle copy holds a duplicated nested chest_xray/ folder
        if "__MACOSX" in p.parts or p.parent.name not in ("NORMAL", "PNEUMONIA") or key in seen:
            continue
        seen.add(key)
        m = re.match(r"(person\d+)", p.name) or re.match(r"(.*IM-\d+)", p.name)
        label = "normal" if p.parent.name == "NORMAL" else "pneumonia"
        rows.append((str(p), label, "kermany", "ker:" + (m.group(1) if m else p.stem)))
    return rows


def darkcovid_rows():
    repo = WORK / "darkcovid"
    if not repo.exists():
        try:
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/muhammedtalo/COVID-19", str(repo)],
                           check=True, capture_output=True, timeout=900)
        except Exception as e:  # Kaggle notebooks have no internet unless it is switched on
            print("DarkCovid-Net not available, external test skipped:", e)
            return []
    return [(str(p), DARK[p.parent.name], "darkcovid", "dark:" + p.stem) for p in sorted(repo.rglob("*"))
            if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.parent.name in DARK]


def synthetic_rows(folder, per_class):
    folder.mkdir(parents=True, exist_ok=True)
    rng, rows = np.random.default_rng(0), []
    for k, cls in enumerate(CLASSES):
        for j in range(per_class):
            img = rng.integers(0, 60, (IMG, IMG), dtype=np.uint8)
            img[30 + 50 * k: 80 + 50 * k, 40:180] = 220  # the class decides where the bright band sits
            path = folder / f"{cls}_{j}.png"
            Image.fromarray(img).save(path)
            rows.append((str(path), cls, folder.name, f"{folder.name}:{cls}{j // 2}"))  # 2 images per patient
    return rows


if SMOKE:
    rows, ext_rows = synthetic_rows(WORK / "synthetic", 20), synthetic_rows(WORK / "synthetic_ext", 6)
else:
    rows = (radiography_rows(dataset_root("tawsifurrahman/covid19-radiography-database"))
            + kermany_rows(dataset_root("paultimothymooney/chest-xray-pneumonia")))
    ext_rows = darkcovid_rows()

cols = ["path", "label", "source", "patient"]
df = pd.DataFrame(rows, columns=cols)
for cls in CLASSES:
    if not (df.label == cls).any():
        raise RuntimeError(f"no '{cls}' images found: check the attached datasets")
normal = df[df.label == "normal"]
if len(normal) > NORMAL_TARGET:
    df = pd.concat([df[df.label != "normal"], normal.sample(NORMAL_TARGET, random_state=0)])
df = df.reset_index(drop=True)
ext = pd.DataFrame(ext_rows, columns=cols)
print(df.groupby(["label", "source"]).size().unstack(fill_value=0))
print("paper: covid 4,296 · pneumonia 5,824 · normal 11,152 (COVIDx is not included here)")


def group_split(frame, seed=0):
    test_frac, val_frac = SPLIT[2], SPLIT[1] / (SPLIT[0] + SPLIT[1])
    rest, test = next(GroupShuffleSplit(1, test_size=test_frac, random_state=seed).split(frame, groups=frame.patient))
    tr, va = next(GroupShuffleSplit(1, test_size=val_frac, random_state=seed)
                  .split(rest, groups=frame.patient.values[rest]))
    split = np.empty(len(frame), dtype=object)
    split[test], split[rest[tr]], split[rest[va]] = "test", "train", "val"
    return split


df["split"] = group_split(df)
patients = {s: set(df.patient[df.split == s]) for s in ("train", "val", "test")}
assert not (patients["train"] & patients["val"] or patients["train"] & patients["test"]
            or patients["val"] & patients["test"]), "a patient is in two splits"
print(pd.crosstab(df.split, df.label))
print(f"external set: {len(ext)} images")

# %% [markdown]
# ## Images and the feature cache
# Both backbones are frozen, so their tap outputs never change. They are computed once, stored as float16 on disk
# (about 0.57 MB per image), and every head trains on them. That is sir's "frozen CNN, cached features" pattern.

# %%
def load_image(path):
    return np.asarray(Image.open(path).convert("RGB").resize((IMG, IMG), Image.BILINEAR), dtype=np.float32)


class Images(keras.utils.PyDataset):
    """Batches of preprocessed images, with one-hot labels when given."""

    def __init__(self, paths, y=None, shuffle=False, seed=0):
        super().__init__(workers=4, use_multiprocessing=False)
        self.paths, self.y, self.shuffle = np.asarray(paths), y, shuffle
        self.order, self.rng = np.arange(len(self.paths)), np.random.default_rng(seed)

    def __len__(self):
        return math.ceil(len(self.paths) / BATCH)

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)

    def __getitem__(self, b):
        sel = self.order[b * BATCH:(b + 1) * BATCH]
        x = keras.applications.resnet_v2.preprocess_input(np.stack([load_image(p) for p in self.paths[sel]]))
        return x if self.y is None else (x, self.y[sel])  # resnet_v2 and inception_v3 share the (-1, 1) scaling


class Cached(keras.utils.PyDataset):
    """Batches of cached taps, read from the memory-mapped arrays (the OS page cache keeps them in RAM)."""

    def __init__(self, r, i, idx, y, shuffle=False, seed=0):
        super().__init__(workers=2, use_multiprocessing=False)
        self.r, self.i, self.idx, self.y, self.shuffle = r, i, idx, y, shuffle
        self.order, self.rng = np.arange(len(idx)), np.random.default_rng(seed)
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.idx) / BATCH)

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)

    def __getitem__(self, b):
        sel = np.sort(self.order[b * BATCH:(b + 1) * BATCH])  # sorted reads are faster on memmaps
        rows = self.idx[sel]
        return (self.r[rows], self.i[rows]), self.y[sel]  # float16; the model casts to its own dtype


def cache_taps(frame, tag, taps):
    n, shapes = len(frame), ((7, 7, 3968), (5, 5, 3584))
    paths, key = (WORK / f"r_{tag}.npy", WORK / f"i_{tag}.npy"), WORK / f"{tag}_paths.txt"
    listing = "\n".join(frame.path)
    if all(p.exists() for p in paths) and key.exists() and key.read_text() == listing:  # same images, same order
        return [np.load(p, mmap_mode="r") for p in paths]
    arrays = [np.lib.format.open_memmap(p, "w+", np.float16, (n, *s)) for p, s in zip(paths, shapes)]
    for s in range(0, n, 1024):
        out_r, out_i = taps.predict(Images(frame.path.values[s:s + 1024]), verbose=0)
        arrays[0][s:s + len(out_r)], arrays[1][s:s + len(out_i)] = out_r, out_i
    for a in arrays:
        a.flush()
    key.write_text(listing)  # written last, so an interrupted run is redone
    print(f"cached {tag}: {n} images, {sum(a.nbytes for a in arrays) / 1e9:.1f} GB")
    return [np.load(p, mmap_mode="r") for p in paths]


# %% [markdown]
# ## Metrics

# %%
def scores(y_true, prob, k):
    pred = prob.argmax(1)
    out = {"accuracy": skm.accuracy_score(y_true, pred),
           "balanced_accuracy": skm.balanced_accuracy_score(y_true, pred),
           "macro_f1": skm.f1_score(y_true, pred, labels=range(k), average="macro", zero_division=0),
           "mcc": skm.matthews_corrcoef(y_true, pred)}
    try:  # one-vs-rest AUC from each class's own probability column
        out["auc"] = (skm.roc_auc_score(y_true, prob[:, 1]) if k == 2
                      else skm.roc_auc_score(y_true, prob, multi_class="ovr", labels=list(range(k))))
    except ValueError:  # a class is missing from this split (only in the tiny smoke data)
        out["auc"] = float("nan")
    return out


def per_class(y_true, pred, names):
    p, r, f, n = skm.precision_recall_fscore_support(y_true, pred, labels=range(len(names)), zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "n": n}, index=names).round(3)


def confusion_text(y_true, pred, names):
    cm = skm.confusion_matrix(y_true, pred, labels=range(len(names)))
    return pd.DataFrame(cm, index=[f"true {n}" for n in names], columns=[f"pred {n}" for n in names]).to_string()


def mcnemar_p(y, pred_a, pred_b):
    a_only = int(((pred_a == y) & (pred_b != y)).sum())
    b_only = int(((pred_a != y) & (pred_b == y)).sum())
    return 1.0 if a_only + b_only == 0 else binomtest(a_only, a_only + b_only, 0.5).pvalue


# %% [markdown]
# ## Train every variant (cached mode)

# %%
def task_sets(names, r_all, i_all, r_ext, i_ext):
    lab = {n: j for j, n in enumerate(names)}
    keep = df.label.isin(names).values
    y_all = df.label.map(lab).fillna(0).astype(int).values
    sets, truth = {}, {}
    for s in ("train", "val", "test"):
        idx = np.where(keep & (df.split == s).values)[0]
        sets[s], truth[s] = (r_all, i_all, idx, keras.utils.to_categorical(y_all[idx], len(names))), y_all[idx]
    if r_ext is not None:
        idx = np.where(ext.label.isin(names).values)[0]
        y = ext.label.iloc[idx].map(lab).values.astype(int)
        sets["ext"], truth["ext"] = (r_ext, i_ext, idx, keras.utils.to_categorical(y, len(names))), y
    return sets, truth


def train_eval(variant, k, seed, sets):
    keras.utils.set_random_seed(seed)
    model = build_variant(variant, k)
    model.compile(keras.optimizers.Adam(LR), "categorical_crossentropy", metrics=["accuracy"])
    ckpt = WORK / f"ckpt_{variant}_{k}_{seed}.weights.h5"
    callbacks = [keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True,
                                                 save_weights_only=True)]
    if PATIENCE:
        callbacks.append(keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=PATIENCE))
    model.fit(Cached(*sets["train"], shuffle=True, seed=seed), validation_data=Cached(*sets["val"]), epochs=EPOCHS,
              verbose=0, callbacks=callbacks)
    model.load_weights(ckpt)  # the epoch with the best validation accuracy
    return {s: model.predict(Cached(*sets[s]), verbose=0) for s in sets if s != "train"}


runs, preds = [], {}
if MODE == "cached":
    taps = tap_model(WEIGHTS)
    r_all, i_all = cache_taps(df, "cov", taps)
    r_ext, i_ext = cache_taps(ext, "ext", taps) if len(ext) else (None, None)
    for task, names in TASKS:
        sets, truth = task_sets(names, r_all, i_all, r_ext, i_ext)
        for variant in VARIANTS:
            for seed in SEEDS:
                t0 = time.time()
                prob = train_eval(variant, len(names), seed, sets)
                row = {"task": task, "variant": variant, "seed": seed, "minutes": (time.time() - t0) / 60,
                       **scores(truth["test"], prob["test"], len(names))}
                if "ext" in prob:
                    row["external_accuracy"] = skm.accuracy_score(truth["ext"], prob["ext"].argmax(1))
                runs.append(row)
                preds[(task, variant, seed)] = {s: p.argmax(1) for s, p in prob.items()}
                print(f"{task} {variant} seed {seed}: test accuracy {row['accuracy']:.4f} ({row['minutes']:.1f} min)")
                with open(RESULTS / "multifusionnet_runs.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")

# %% [markdown]
# ## Ours against the paper (Table 3)

# %%
if runs:
    res = pd.DataFrame(runs)
    table = res.groupby(["task", "variant"]).agg(
        accuracy=("accuracy", "mean"), sd=("accuracy", "std"), balanced=("balanced_accuracy", "mean"),
        macro_f1=("macro_f1", "mean"), mcc=("mcc", "mean"), auc=("auc", "mean")).reset_index()
    table["paper"] = [PAPER[v][0 if t == "3-class" else 1] / 100 for t, v in zip(table.task, table.variant)]
    if "external_accuracy" in res:
        ext_acc = res[res.variant == "M4"].groupby("task").external_accuracy.mean()
        for t, acc in ext_acc.items():
            table.loc[len(table)] = {"task": t, "variant": "M4 external", "accuracy": acc,
                                     "paper": PAPER["M4 external"][0 if t == "3-class" else 1] / 100}
    print(table.round(4).to_string(index=False))
    table.to_csv(RESULTS / "multifusionnet_results.csv", index=False)

    for task, names in TASKS:  # seed-0 detail for the proposed model
        if (task, "M4", SEEDS[0]) not in preds:
            continue
        p = preds[(task, "M4", SEEDS[0])]
        y = df.label.map({n: j for j, n in enumerate(names)})[df.label.isin(names) & (df.split == "test")]
        y = y.values.astype(int)
        print(f"\n{task} · M4 · seed {SEEDS[0]} · test")
        print(confusion_text(y, p["test"], names))
        print(per_class(y, p["test"], names))
        src = df.source[df.label.isin(names) & (df.split == "test")].values
        print("accuracy by source:", {s: round(float((p["test"][src == s] == y[src == s]).mean()), 4)
                                      for s in np.unique(src)})
        for v in VARIANTS:
            if v != "M4" and (task, v, SEEDS[0]) in preds:
                pv = mcnemar_p(y, p["test"], preds[(task, v, SEEDS[0])]["test"])
                print(f"McNemar M4 vs {v}: p = {pv:.3g}")

# %% [markdown]
# ## Faithful mode (optional): M4 end to end with augmentation
# Set `MFN_MODE=faithful`, or `MODE = "faithful"` in the config cell. This is slower, because both backbones run on every
# image in every epoch.

# %%
if MODE == "faithful":
    augment = [keras.layers.RandomZoom(0.1)]
    if hasattr(keras.layers, "RandomShear"):
        augment.append(keras.layers.RandomShear(x_factor=0.1, y_factor=0.1))
    else:
        print("this Keras has no RandomShear: shear skipped")
    names, k = CLASSES, len(CLASSES)
    lab = {n: j for j, n in enumerate(names)}
    sets = {s: df[df.split == s] for s in ("train", "val", "test")}
    onehot = {s: keras.utils.to_categorical(f.label.map(lab).values, k) for s, f in sets.items()}
    keras.utils.set_random_seed(SEEDS[0])
    model = build_full_m4(k, WEIGHTS, augment)
    model.compile(keras.optimizers.Adam(LR), "categorical_crossentropy", metrics=["accuracy"])
    ckpt = WORK / "ckpt_faithful.weights.h5"
    model.fit(Images(sets["train"].path.values, onehot["train"], shuffle=True, seed=SEEDS[0]),
              validation_data=Images(sets["val"].path.values, onehot["val"]), epochs=EPOCHS, verbose=2,
              callbacks=[keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy",
                                                         save_best_only=True, save_weights_only=True)])
    model.load_weights(ckpt)
    prob = model.predict(Images(sets["test"].path.values), verbose=0)
    y = sets["test"].label.map(lab).values.astype(int)
    row = {"task": "3-class", "variant": "M4 faithful", "seed": SEEDS[0], **scores(y, prob, k)}
    print(row, "\n", confusion_text(y, prob.argmax(1), names))
    with open(RESULTS / "multifusionnet_runs.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
