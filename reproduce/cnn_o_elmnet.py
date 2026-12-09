# %% [markdown]
# # CNN-O-ELMNet, reproduced
#
# Rebuilds **CNN-O-ELMNet** (Agarwal, Arya & Meena) from `papers/2-cnn-o-elmnet/EXPLAINED.md`. The pipeline:
# 1. frozen EfficientNetV2-L features;
# 2. an **extreme learning machine** (ELM) on those features;
# 3. the **imperialist competitive algorithm** (ICA), which tunes the ELM's random input weights.
#
# It checks Tables II and III on two chest X-ray tasks: tuberculosis (TB) vs normal, and pneumothorax vs normal (run only
# when its data is attached). LIDC-IDRI (CT) and BrixIA need separate access and are not included.
#
# On the same split and features it compares:
# - **S-ELM:** random weights;
# - **O-ELM:** ICA-tuned weights, the paper's method;
# - **TL-ENet:** a transfer-learning head;
# - two modern baselines, **logistic regression** and **ridge ELM**;
# - an optional **RAD-DINO** feature check (a chest-X-ray encoder in place of the ImageNet CNN).
#
# **Deviations from the paper:**
# - **TB data.** The public Kaggle copy has 700 TB and 3,500 normal images; the other 2,800 TB images the paper used need
#   an NIAID data agreement. Balanced classes would leave 980 training images, fewer than the ELM's 1,200 hidden units, so
#   the ELM would fit the training set exactly and the ICA cost (training error) would be about 0 for every candidate.
#   So all images are used by default (`TB_BALANCE = False`), and balanced accuracy, F1 and MCC carry the comparison.
# - **ICA setting.** The paper's "20 countries, 250 imperialists" cannot be literal, because imperialists are some of the
#   countries. It is read as 250 countries and 20 imperialists (200 countries for pneumothorax).
# - **Splits and tuning.** The 70/10/20 split is stratified and fixed (seed 0). Settings are chosen on validation. The
#   seeds vary the random weights, the ICA and the TL head.
#
# **Runtime (estimate, not measured; Kaggle T4 or P100):** 5–10 min of features per task. The ICA dominates: up to 11,750
# ELM fits for TB and 9,200 for pneumothorax, each a pseudoinverse. The notebook times one fit and prints the projected ICA
# time before it starts. `SEEDS = [0]` is a first pass.
#
# **Kaggle:**
# 1. Add Input → "Tuberculosis (TB) Chest X-ray Database" (tawsifurrahman) and, optionally, "Pneumothorax chest xray
#    images and masks" (vbookshelf).
# 2. Settings → Accelerator: GPU, and Internet on (needed for the ImageNet and RAD-DINO weights).
#
# **Colab:** use a GPU runtime. The data comes through `kagglehub`: run `kagglehub.login()` once, or set
# `KAGGLE_USERNAME` and `KAGGLE_KEY` in Colab secrets.

# %%
import os

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")  # if TensorFlow gets imported, it must not grab the whole GPU
import math
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

SMOKE = os.environ.get("SMOKE") == "1"  # tiny synthetic run on CPU, to check the code end to end
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # for the ELM/ICA maths
keras.utils.set_random_seed(0)
if DEVICE == "cuda" and not SMOKE:
    keras.mixed_precision.set_global_policy("mixed_float16")

# %%
TASKS = ["tb", "pneumothorax"]  # a task whose data is missing is skipped
IMG_SIZE = 480
BATCH = 16
SPLIT = (0.70, 0.10, 0.20)
SEEDS = [0]  # [0, 1, 2] for the final table
HIDDEN = 1200
# the paper says "20 countries, 250 imperialists", impossible as written; read as swapped
ICA_COUNTRIES = {"tb": 250, "pneumothorax": 200}
ICA_IMPERIALISTS = 20
ICA_ITERS = 50
ICA_BETA = 2.0  # a colony moves up to 2× its distance to the imperialist
ICA_THETA = math.pi / 4  # largest deviation from the straight line to the imperialist
ICA_XI = 0.1  # weight of the colonies' mean cost in an empire's total cost
TL_EPOCHS = 50
TB_BALANCE = False  # True = equal classes as in the paper (see the deviations above)
TB_SLUG = "tawsifurrahman/tuberculosis-tb-chest-xray-dataset"
PNEUMO_SLUG = "vbookshelf/pneumothorax-chest-xray-images-and-masks"
RADDINO = True
WEIGHTS = "imagenet"
WORK = Path("/tmp/chexrepro/elm")
RESULTS = Path("/kaggle/working/results") if Path("/kaggle/working").exists() else Path("results")
PAPER = {  # Tables II and III; TB O-ELM accuracy is 97.85 in Table II and 98.20 in Table III
    ("tb", "O-ELM"): "sens 97.42 · prec 98.34 · F1 97.78 · acc 97.85 · MCC 0.96",
    ("tb", "S-ELM"): "acc 95.93",
    ("tb", "TL-ENet"): "acc 94.86",
    ("pneumothorax", "O-ELM"): "sens 95.86 · prec 86.34 · F1 90.85 · acc 84.69 · MCC 0.44",
    ("pneumothorax", "S-ELM"): "acc 73.76",
    ("pneumothorax", "TL-ENet"): "acc 82.09",
}
if SMOKE:
    IMG_SIZE, HIDDEN, ICA_IMPERIALISTS, ICA_ITERS, TL_EPOCHS, RADDINO, WEIGHTS = 64, 20, 3, 3, 2, False, None
    ICA_COUNTRIES = {"tb": 12, "pneumothorax": 12}
    WORK = Path("/tmp/chexrepro/elm_smoke")
    RESULTS = WORK / "results"
WORK.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## ELM and ICA
# **ELM.** One hidden layer whose input weights W, b are random and fixed. Only the output weights C are fitted, in closed
# form: H = sigmoid(XW + b), then C = pinv(H) T.
#
# **ICA.** It searches over (W, b) to lower the training error, as in the paper's Eq. 4:
# - **Countries** are candidate weight vectors. The best become **imperialists**; the rest are their **colonies**.
# - Each colony moves toward its imperialist, with a random sideways deviation.
# - A colony that beats its imperialist takes its place.
# - The weakest empire keeps losing colonies to the others until it collapses.

# %%
def pack(W, b):
    return torch.cat([W.reshape(-1), b])


def unpack(v, n, p):
    return v[:n * p].reshape(n, p), v[n * p:]


def elm_hidden(X, W, b):
    return torch.sigmoid(X @ W + b)


def elm_fit(X, T, W, b):
    H = elm_hidden(X, W, b)
    C = torch.linalg.pinv(H) @ T
    return C, ((H @ C - T) ** 2).mean().item()


def elm_predict(X, W, b, C):
    return elm_hidden(X, W, b) @ C


def ridge_elm_fit(X, T, W, b, lam):
    H = elm_hidden(X, W, b)
    return torch.linalg.solve(H.T @ H + lam * torch.eye(H.shape[1], device=H.device), H.T @ T)


def ica_optimize(cost_fn, dim, n_countries, n_imperialists, iters, beta, theta, xi, init_scale, seed, device, log=None):
    """Minimise cost_fn over vectors of length dim. Returns (best vector, its cost, best cost after each iteration)."""
    if n_imperialists >= n_countries:
        raise ValueError(f"need more countries ({n_countries}) than imperialists ({n_imperialists})")
    g = torch.Generator(device="cpu").manual_seed(seed)  # every draw on the CPU: a seed gives the same run on any device

    def uniform(*shape):
        return torch.rand(*shape, generator=g, dtype=torch.float64)

    def shares(c):  # power from normalised cost: lower cost, more power; equal shares when all costs are equal
        c = (c - c.max()).abs()
        return c / c.sum() if c.sum() > 0 else torch.full_like(c, 1 / len(c))

    pos = ((torch.rand(n_countries, dim, generator=g) * 2 - 1) * init_scale).to(device)
    cost = torch.tensor([float(cost_fn(v)) for v in pos], dtype=torch.float64)
    best_v, best_c = pos[int(cost.argmin())].clone(), float(cost.min())
    history = [best_c]

    order = cost.argsort()
    power = shares(cost[order[:n_imperialists]])
    n_col = n_countries - n_imperialists
    counts = (power * n_col).floor().long()
    for k in power.argsort(descending=True)[: n_col - int(counts.sum())]:  # the remainder goes to the strongest
        counts[k] += 1
    colonies = order[n_imperialists:][torch.randperm(n_col, generator=g)].tolist()
    empires, start = [], 0  # each empire is [imperialist index, [colony indices]]
    for imp, k in zip(order[:n_imperialists].tolist(), counts.tolist()):
        empires.append([imp, colonies[start:start + k]])
        start += k

    for it in range(iters):
        for imp, cols in empires:  # assimilation
            for c in cols:
                d = pos[imp] - pos[c]
                D = d.norm()
                if D == 0:
                    continue
                u = d / D
                r = torch.randn(dim, generator=g).to(device)
                r -= (r @ u) * u  # a random direction at right angles to u
                if r.norm() > 0:
                    r /= r.norm()
                phi = float((uniform(1) * 2 - 1) * theta)
                pos[c] += float(uniform(1) * beta) * D * (math.cos(phi) * u + math.sin(phi) * r)
                cost[c] = float(cost_fn(pos[c]))
                if cost[c] < best_c:
                    best_v, best_c = pos[c].clone(), float(cost[c])
        for e in empires:  # a colony that beats its imperialist takes its place
            if e[1]:
                j = int(cost[e[1]].argmin())
                if cost[e[1][j]] < cost[e[0]]:
                    e[0], e[1][j] = e[1][j], e[0]
        if len(empires) > 1:  # competition: the weakest empire loses its weakest colony
            total = torch.tensor([float(cost[imp]) + (xi * float(cost[cols].mean()) if cols else 0.0)
                                  for imp, cols in empires], dtype=torch.float64)
            weak, p = int(total.argmax()), shares(total)
            loser = empires[weak]
            if loser[1]:
                taken = loser[1].pop(int(cost[loser[1]].argmax()))
            else:
                taken, loser[0] = loser[0], None
            others = [k for k in range(len(empires)) if k != weak]
            winner = empires[others[int((p[others] - uniform(len(others))).argmax())]]
            winner[1].append(taken)
            for e in empires:  # an empire left without colonies collapses into the winner
                if e is not winner and not e[1] and e[0] is not None:
                    winner[1].append(e[0])
            empires = [e for e in empires if e is winner or e[1]]
        history.append(best_c)
        if log:
            log(it, best_c)
        if len(empires) == 1:
            break
    return best_v, best_c, history


def metrics_binary(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tp, fn = int(((y_true == 1) & (y_pred == 1)).sum()), int(((y_true == 1) & (y_pred == 0)).sum())
    fp, tn = int(((y_true == 0) & (y_pred == 1)).sum()), int(((y_true == 0) & (y_pred == 0)).sum())

    def div(a, b):
        return a / b if b else 0.0

    sens, spec, prec = div(tp, tp + fn), div(tn, tn + fp), div(tp, tp + fp)
    return dict(sensitivity=sens, specificity=spec, precision=prec, f1=div(2 * prec * sens, prec + sens),
                accuracy=div(tp + tn, tp + tn + fp + fn), balanced_accuracy=(sens + spec) / 2,
                mcc=div(tp * tn - fp * fn, math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))),
                tp=tp, fn=fn, fp=fp, tn=tn)


def confusion_text(y_true, y_pred, names):
    m = metrics_binary(y_true, y_pred)
    table = pd.DataFrame([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], index=list(names), columns=list(names))
    return "true \\ predicted\n" + table.to_string()


# %% [markdown]
# ## Run

# %% [markdown]
# ## Data
# The pneumothorax set is a PNG copy of the SIIM-ACR challenge data (check its terms before use). The paper used a
# 512×512 conversion; this copy's image size may differ, and every image is resized to 480×480 here anyway.

# %%
def dataset_root(slug):
    name, kaggle = slug.split("/")[1], Path("/kaggle/input")
    hit = next(kaggle.glob(f"**/{name}"), None) if kaggle.exists() else None
    if hit is not None:
        return hit
    try:  # Colab or local: downloads once into ~/.cache/kagglehub
        import kagglehub

        return Path(kagglehub.dataset_download(slug))
    except Exception as e:
        print(f"{slug} is not available ({e}). On Kaggle: Add Input. On Colab: kagglehub.login() first.")
        return None


def tb_rows(root):
    rows = [(str(p), int(p.parent.name.lower() == "tuberculosis")) for p in sorted(root.rglob("*.png"))
            if "__MACOSX" not in p.parts and p.parent.name.lower() in ("normal", "tuberculosis")]
    frame = pd.DataFrame(rows, columns=["path", "label"])
    print("TB images by label (1 = TB):", frame.label.value_counts().to_dict(), "· paper: 3,500 + 3,500")
    if TB_BALANCE:
        n = frame.label.value_counts().min()
        frame = pd.concat([g.sample(n, random_state=0) for _, g in frame.groupby("label")])
    return frame.reset_index(drop=True)


def pneumo_rows(root):
    frames = []
    for csv in sorted(root.rglob("*.csv")):
        t = pd.read_csv(csv)
        file_col = next((c for c in t.columns if t[c].astype(str).str.lower().str.endswith(".png").all()), None)
        label_col = next((c for c in t.columns if "pneumo" in str(c).lower() and set(t[c].unique()) <= {0, 1}), None)
        if file_col is not None and label_col is not None:
            frames.append(t[[file_col, label_col]].set_axis(["file", "label"], axis=1))
    if not frames:
        print("no CSV with a .png column and a 0/1 pneumothorax column: pneumothorax skipped")
        return None
    t = pd.concat(frames).drop_duplicates("file")
    files = {p.name: str(p) for p in root.rglob("*.png") if "mask" not in p.parent.name.lower()}  # masks share names
    t["path"] = t.file.map(files)
    if t.path.isna().any():
        print(f"{int(t.path.isna().sum())} listed pneumothorax images were not found and are left out")
    frame = t.dropna(subset=["path"])[["path", "label"]].reset_index(drop=True)
    print("pneumothorax images by label (1 = pneumothorax):", frame.label.value_counts().to_dict())
    return frame


def synthetic_rows(folder, n=30):
    folder.mkdir(parents=True, exist_ok=True)
    rng, rows = np.random.default_rng(0), []
    yy, xx = np.mgrid[:IMG_SIZE, :IMG_SIZE]
    disc = (yy - IMG_SIZE / 2) ** 2 + (xx - IMG_SIZE / 2) ** 2 < (IMG_SIZE / 4) ** 2
    for label in (0, 1):
        for j in range(n):
            img = rng.integers(0, 80, (IMG_SIZE, IMG_SIZE), dtype=np.uint8)
            img[disc & bool(label)] = 230  # class 1 has a bright disc
            path = folder / f"{label}_{j}.png"
            Image.fromarray(img).save(path)
            rows.append((str(path), label))
    return pd.DataFrame(rows, columns=["path", "label"])


def split_idx(labels):
    idx = np.arange(len(labels))
    rest, test = train_test_split(idx, test_size=SPLIT[2], stratify=labels, random_state=0)
    train, val = train_test_split(rest, test_size=SPLIT[1] / (SPLIT[0] + SPLIT[1]), stratify=labels[rest],
                                  random_state=0)
    parts = [set(train), set(val), set(test)]
    assert sum(map(len, parts)) == len(idx) and set().union(*parts) == set(idx), "splits overlap or miss images"
    return train, val, test


data = {}
for task in TASKS:
    if SMOKE:
        data[task] = synthetic_rows(WORK / f"synthetic_{task}")
        continue
    root = dataset_root(TB_SLUG if task == "tb" else PNEUMO_SLUG)
    frame = None if root is None else (tb_rows(root) if task == "tb" else pneumo_rows(root))
    if frame is None or frame.label.nunique() < 2:
        print(f"{task}: no usable data, skipped")
        continue
    data[task] = frame
    if 0.7 * len(frame) <= HIDDEN:
        print(f"WARNING {task}: about {int(0.7 * len(frame))} training images for {HIDDEN} hidden units; "
              "the ELM will fit the training set exactly and the ICA cost carries no signal")

# %% [markdown]
# ## Features: frozen EfficientNetV2-L
# Average-pooled 1,280-d features at 480×480, as in the paper. The model's built-in preprocessing maps pixels to (−1, 1).
# Features are computed once per task and cached on disk.

# %%
def load_image(path):
    return np.asarray(Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32)


class Images(keras.utils.PyDataset):
    def __init__(self, paths):
        super().__init__(workers=4, use_multiprocessing=False)
        self.paths = np.asarray(paths)

    def __len__(self):
        return math.ceil(len(self.paths) / BATCH)

    def __getitem__(self, b):
        return np.stack([load_image(p) for p in self.paths[b * BATCH:(b + 1) * BATCH]])


def cached(task, name, frame, compute):
    out, key = WORK / f"{task}_{name}_{IMG_SIZE}.npy", WORK / f"{task}_{name}_{IMG_SIZE}_paths.txt"
    listing = "\n".join(frame.path)
    if out.exists() and key.exists() and key.read_text() == listing:  # same images, same order
        return np.load(out)
    feats = np.asarray(compute(frame.path.values), dtype=np.float32)
    np.save(out, feats)
    key.write_text(listing)  # written last, so an interrupted run is redone
    print(f"{task} {name} features: {feats.shape}")
    return feats


effnet = keras.applications.EfficientNetV2L(include_top=False, pooling="avg", weights=WEIGHTS,
                                            input_shape=(IMG_SIZE, IMG_SIZE, 3))
features = {task: cached(task, "effv2l", frame, lambda paths: effnet.predict(Images(paths), verbose=0))
            for task, frame in data.items()}

# %% [markdown]
# ## The methods
# For each task and seed, every method is fitted on train, its settings are chosen on validation, and it is tested once.
# Pneumothorax training features are balanced with SMOTE, as in the paper; validation and test features never are.

# %%
def to_t(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=DEVICE)


def onehot(y):
    return torch.nn.functional.one_hot(torch.as_tensor(np.asarray(y), dtype=torch.long), 2).float().to(DEVICE)


def labels_of(scores):
    return scores.argmax(1).cpu().numpy()


def random_wb(n, s, seed):
    g = torch.Generator().manual_seed(seed)
    W = (torch.rand(n, HIDDEN, generator=g) * 2 - 1) * s
    b = (torch.rand(HIDDEN, generator=g) * 2 - 1) * s
    return W.to(DEVICE), b.to(DEVICE)


def prepare(F, y, split, task, seed):
    train, val, test = split
    mu, sd = F[train].mean(0), F[train].std(0) + 1e-6  # training statistics only
    Z = (F - mu) / sd
    Ztr, ytr = Z[train], y[train]
    if task == "pneumothorax":
        from imblearn.over_sampling import SMOTE

        Ztr, ytr = SMOTE(random_state=seed).fit_resample(Ztr, ytr)
    return Ztr, ytr, Z[val], y[val], Z[test], y[test]


def s_elm(Ztr, ytr, Zva, yva, seed):
    """Random-weight ELM; the weight scale comes from validation. Returns W, b, C and the scale."""
    Xtr, Xva, T = to_t(Ztr), to_t(Zva), onehot(ytr)
    n, best = Xtr.shape[1], None
    for s in (0.5 / math.sqrt(n), 1 / math.sqrt(n), 2 / math.sqrt(n)):
        W, b = random_wb(n, s, seed)
        C, _ = elm_fit(Xtr, T, W, b)
        acc = (labels_of(elm_predict(Xva, W, b, C)) == yva).mean()
        if best is None or acc > best[0]:
            best = (acc, W, b, C, s)
    return best[1:]


def ridge_elm(Ztr, ytr, Zva, yva, Zte, W, b):
    Xtr, Xva, Xte, T = to_t(Ztr), to_t(Zva), to_t(Zte), onehot(ytr)
    fits = {lam: ridge_elm_fit(Xtr, T, W, b, lam) for lam in (1e-3, 1e-2, 1e-1, 1.0)}
    lam = max(fits, key=lambda l: (labels_of(elm_predict(Xva, W, b, fits[l])) == yva).mean())
    return labels_of(elm_predict(Xte, W, b, fits[lam]))


def logistic(Ztr, ytr, Zva, yva, Zte):
    fits = [LogisticRegression(C=c, max_iter=2000).fit(Ztr, ytr) for c in (0.01, 0.1, 1, 10)]
    return max(fits, key=lambda m: m.score(Zva, yva)).predict(Zte)


def tl_head(Ztr, ytr, Zva, yva, Zte, tag, seed):
    keras.utils.set_random_seed(seed)
    model = keras.Sequential([keras.Input((Ztr.shape[1],)), keras.layers.Dense(256, activation="relu"),
                              keras.layers.Dropout(0.3), keras.layers.Dense(2, activation="softmax", dtype="float32")])
    model.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    ckpt = WORK / f"tl_{tag}_{seed}.weights.h5"
    model.fit(Ztr, ytr, validation_data=(Zva, yva), epochs=TL_EPOCHS, batch_size=32, verbose=0,
              callbacks=[keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True,
                                                         save_weights_only=True)])
    model.load_weights(ckpt)  # the epoch with the best validation accuracy
    return model.predict(Zte, verbose=0).argmax(1)


def o_elm(Ztr, ytr, Zte, scale, task, seed):
    Xtr, Xte, T = to_t(Ztr), to_t(Zte), onehot(ytr)
    n = Xtr.shape[1]

    def cost(v):  # training MSE, the paper's Eq. 4
        return elm_fit(Xtr, T, *unpack(v, n, HIDDEN))[1]

    probe = pack(*random_wb(n, scale, seed))
    cost(probe)  # the first call includes GPU set-up
    t0 = time.time()
    cost(probe)
    n_fits = ICA_COUNTRIES[task] + ICA_ITERS * (ICA_COUNTRIES[task] - ICA_IMPERIALISTS)
    print(f"{task} seed {seed}: one ELM fit takes {time.time() - t0:.2f} s; the ICA needs up to {n_fits} fits "
          f"(about {n_fits * (time.time() - t0) / 60:.0f} min)")
    v, _, history = ica_optimize(cost, n * HIDDEN + HIDDEN, ICA_COUNTRIES[task], ICA_IMPERIALISTS, ICA_ITERS, ICA_BETA,
                                 ICA_THETA, ICA_XI, scale, seed, DEVICE,
                                 log=lambda it, c: print(f"  ICA iteration {it + 1}: best training MSE {c:.5f}")
                                 if (it + 1) % 10 == 0 else None)
    W, b = unpack(v, n, HIDDEN)
    C, _ = elm_fit(Xtr, T, W, b)
    return labels_of(elm_predict(Xte, W, b, C)), history


rows, histories, detail = [], {}, {}
for task, frame in data.items():
    y = frame.label.values.astype(int)
    split = split_idx(y)
    for seed in SEEDS:
        t0 = time.time()
        Ztr, ytr, Zva, yva, Zte, yte = prepare(features[task], y, split, task, seed)
        W, b, C, scale = s_elm(Ztr, ytr, Zva, yva, seed)
        pred = {"S-ELM": labels_of(elm_predict(to_t(Zte), W, b, C)),
                "ridge ELM": ridge_elm(Ztr, ytr, Zva, yva, Zte, W, b)}
        pred["O-ELM"], histories[(task, seed)] = o_elm(Ztr, ytr, Zte, scale, task, seed)
        pred["TL-ENet"] = tl_head(Ztr, ytr, Zva, yva, Zte, task, seed)
        pred["logistic regression"] = logistic(Ztr, ytr, Zva, yva, Zte)
        for method, p in pred.items():
            rows.append({"task": task, "method": method, "seed": seed, **metrics_binary(yte, p)})
        if seed == SEEDS[0]:
            detail[task] = (yte, pred["O-ELM"])
        print(f"{task} seed {seed} done in {(time.time() - t0) / 60:.1f} min")

# %% [markdown]
# ## RAD-DINO check (optional)
# The same split, standardisation, logistic regression and S-ELM, on the CLS token of RAD-DINO (microsoft/rad-dino, a
# ViT-B trained on chest X-rays) in place of the ImageNet CNN. This tests the encoder upgrade planned for the third
# paper. Check the model card's licence before use beyond research.

# %%
def raddino_features(paths):
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
    model = AutoModel.from_pretrained("microsoft/rad-dino").to(DEVICE).eval()
    out = []
    with torch.inference_mode(), torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
        for s in range(0, len(paths), 32):
            x = proc(images=[Image.open(p).convert("RGB") for p in paths[s:s + 32]], return_tensors="pt").to(DEVICE)
            out.append(model(**x).last_hidden_state[:, 0].float().cpu().numpy())
    return np.concatenate(out)


if RADDINO:
    for task, frame in data.items():
        try:
            F = cached(task, "raddino", frame, raddino_features)
        except Exception as e:  # no internet, or transformers missing
            print(f"RAD-DINO check skipped for {task}: {e}")
            continue
        y = frame.label.values.astype(int)
        split = split_idx(y)
        for seed in SEEDS:
            Ztr, ytr, Zva, yva, Zte, yte = prepare(F, y, split, task, seed)
            W, b, C, _ = s_elm(Ztr, ytr, Zva, yva, seed)
            for method, p in {"RAD-DINO + LR": logistic(Ztr, ytr, Zva, yva, Zte),
                              "RAD-DINO + S-ELM": labels_of(elm_predict(to_t(Zte), W, b, C))}.items():
                rows.append({"task": task, "method": method, "seed": seed, **metrics_binary(yte, p)})

# %% [markdown]
# ## Ours against the paper
# Mean ± sd over seeds, in % (MCC as a fraction). With one seed there is no sd.

# %%
METRICS = ["sensitivity", "specificity", "precision", "f1", "accuracy", "balanced_accuracy", "mcc"]
NAMES = {"tb": ("normal", "TB"), "pneumothorax": ("normal", "pneumothorax")}
if rows:
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "cnn_o_elmnet_runs.csv", index=False)
    for task in res.task.unique():
        t = res[res.task == task].groupby("method", sort=False)[METRICS]
        mean, sd = t.mean(), t.std()
        table = pd.DataFrame(index=mean.index)
        for m in METRICS:
            k = 1 if m == "mcc" else 100
            table[m] = [f"{k * a:.2f}" + ("" if np.isnan(s) else f" ± {k * s:.2f}") for a, s in zip(mean[m], sd[m])]
        table["paper"] = [PAPER.get((task, m), "") for m in table.index]
        print(f"\n{task}\n{table.to_string()}")
        table.to_csv(RESULTS / f"cnn_o_elmnet_{task}.csv")
        if task in detail:
            print(f"\nO-ELM, seed {SEEDS[0]}, test set\n{confusion_text(*detail[task], NAMES[task])}")

# %% [markdown]
# ## Did the ICA lower the training error?
# Best training MSE after each ICA iteration (iteration 0 = the best random start). A flat line means the ICA found
# nothing better than its random starts.

# %%
if histories:
    from matplotlib.figure import Figure

    SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1–3, one per seed, in fixed order
    tasks = list(dict.fromkeys(task for task, _ in histories))
    fig = Figure(figsize=(4.2 * len(tasks), 3.2), facecolor="#ffffff")
    axes = np.atleast_1d(fig.subplots(1, len(tasks)))
    for ax, task in zip(axes, tasks):
        for i, seed in enumerate(SEEDS):
            if (task, seed) in histories:
                ax.plot(histories[(task, seed)], drawstyle="steps-post", lw=2, color=SERIES[i % 3],
                        label=f"seed {seed}")
        ax.set_title(task, color="#191919", loc="left")
        ax.set_xlabel("ICA iteration", color="#666666")
        ax.set_ylabel("best training MSE", color="#666666")
        ax.tick_params(colors="#666666")
        ax.grid(color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        if len(SEEDS) > 1:
            ax.legend(frameon=False, labelcolor="#666666")
    fig.tight_layout()
    fig.savefig(RESULTS / "cnn_o_elmnet_ica_history.png", dpi=150)
    try:
        display(fig)  # in a notebook
    except NameError:
        print("saved", RESULTS / "cnn_o_elmnet_ica_history.png")
