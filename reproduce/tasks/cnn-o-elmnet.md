# Spec: CNN-O-ELMNet reproduction notebook (ELM + ICA)

**Output file:** `reproduce/cnn_o_elmnet.py`, in jupytext "percent" format. It is converted to `reproduce/notebooks/cnn_o_elmnet.ipynb` and must run top to bottom on Kaggle (GPU), on Colab (GPU), and locally with `SMOKE=1` (CPU, synthetic data). One self-contained file, with no imports from this repo.

**Source of truth:** `papers/2-cnn-o-elmnet/EXPLAINED.md` §4.1 (ELM), §4.2 (ICA), §5 (pipeline), §6 (data and hyperparameters), §7 (numbers) and §8 (caveats).

**Style:** UPPER_CASE constants at the top, and plain functions. The ELM/ICA maths uses torch (GPU when available) because each cost evaluation needs a pseudoinverse of an N × 1,200 matrix. One-line comments, and only where they explain *why*.

## Cells, in order

1. **Markdown:** what is reproduced (Table II / III, the TB task, plus pneumothorax if its data is attached), what is not (LIDC-IDRI CT and BrixIA need separate access), the deviations, and the expected runtime.
2. **Setup:**
   - `os.environ.setdefault("KERAS_BACKEND", "tensorflow")`.
   - Imports: os, math, json, pathlib, numpy, pandas, torch, keras, PIL.Image, sklearn (train_test_split, LogisticRegression).
   - `SMOKE = os.environ.get("SMOKE") == "1"`.
   - `DEVICE = "cuda" if torch.cuda.is_available() else "cpu"`.
3. **CONFIG:** TASKS = ["tb", "pneumothorax"] (a task whose data is missing is skipped with a message) · IMG_SIZE = 480 · BATCH = 16 · SPLIT = (0.70, 0.10, 0.20) · SEEDS = [0, 1, 2] · HIDDEN = 1200 · ICA_COUNTRIES = {"tb": 250, "pneumothorax": 200} · ICA_IMPERIALISTS = 20 · ICA_ITERS = 50 · ICA_BETA = 2.0 · ICA_THETA = math.pi / 4 · ICA_XI = 0.1 · PNEUMO_SLUG = "vbookshelf/pneumothorax-chest-xray-images-and-masks" · RADDINO = True · WORK = Path("/tmp/chexrepro/elm") · RESULTS (as in the MultiFusionNet spec). Comment that the paper calls these "20 countries, 250 imperialists", which can't be literal, so we read them as swapped. SMOKE overrides: IMG_SIZE = 64, HIDDEN = 20, countries 12, imperialists 3, iters 3, SEEDS = [0], RADDINO = False, weights None, synthetic data.
4. **Library cells, with these exact names and behaviour** (all torch, float32, on `DEVICE`):
   - `pack(W, b) -> v` and `unpack(v, n, p) -> (W, b)`: a vector of length n·p + p, holding W (n × p, row-major) followed by b.
   - `elm_hidden(X, W, b) = torch.sigmoid(X @ W + b)`.
   - `elm_fit(X, T, W, b) -> (C, mse)`: `C = torch.linalg.pinv(H) @ T` and `mse = ((H @ C - T) ** 2).mean().item()`. T is one-hot float.
   - `elm_predict(X, W, b, C) -> elm_hidden(X, W, b) @ C`.
   - `ridge_elm_fit(X, T, W, b, lam) -> C = torch.linalg.solve(H.T @ H + lam * I, H.T @ T)`, a modern variant.
   - `ica_optimize(cost_fn, dim, n_countries, n_imperialists, iters, beta, theta, xi, init_scale, seed, device, log=None) -> (best_v, best_cost, history)`. Raise ValueError if n_imperialists >= n_countries. Use `g = torch.Generator(device="cpu").manual_seed(seed)` for all randomness, drawing on the CPU and then moving to the device, so runs are deterministic.
     1. **Initialise:** countries `U(-init_scale, init_scale)`, shape (n_countries, dim); costs = cost_fn(row) for each row.
     2. **Form empires:**
        - The n_imperialists lowest-cost countries are imperialists.
        - Normalised cost `C_k = c_k - max_j c_j` (over the imperialists). Power `p_k = |C_k| / Σ_j |C_j|`, or equal shares when the sum is 0.
        - Number of colonies `= floor(p_k * n_col)`, where n_col = n_countries − n_imperialists. Hand out the remainder one at a time to the empires in order of decreasing power.
        - Colonies are assigned by a random permutation. Store empires as `[imp_idx, [colony_idx, ...]]` over one shared tensor of countries.
     3. **For each iteration:**
        - **Assimilate:** for each colony x with imperialist y, let `d = y - x` and `D = ||d||`; skip when D == 0.
          - Set `u = d / D` and draw `r = N(0, I)`. Make r orthogonal to u: `r -= (r·u) u`, then normalise r when its norm > 0.
          - Draw `φ ~ U(-theta, theta)` and `step ~ U(0, beta) * D`.
          - Update `x += step * (cos φ * u + sin φ * r)` and recompute its cost.
        - **Swap:** if a colony now costs less than its imperialist, swap their roles.
        - **Empire total cost:** `TC_k = cost(imp_k) + xi * mean(cost(colonies_k))`, or just `cost(imp_k)` when the empire has no colonies.
        - **Compete** (when there are at least 2 empires):
          - `NTC_k = TC_k - max_j TC_j`; `P_k = |NTC_k| / Σ_j |NTC_j|`, or equal shares when the sum is 0.
          - The weakest empire is argmax TC. Take its highest-cost colony, or its imperialist if it has no colonies.
          - The winner is `argmax(P - U(0, 1))` over all empires except the weakest. The taken country becomes a colony of the winner.
        - **Collapse:** an empire left with no colonies and no imperialist is removed. An empire with zero colonies hands its imperialist to the winner as a colony, and is removed.
        - **Record** the best cost (the minimum over the imperialists), call `log(it, best)` if given, and stop early when one empire is left.
     4. **Return:** the best imperialist vector (on the device), its cost, and `history`, the best cost per iteration with the initial best first. It must never increase.
   - `metrics_binary(y_true, y_pred) -> dict(sensitivity, specificity, precision, f1, accuracy, mcc, tp, fn, fp, tn)`, computed from plain counts with positive = 1. Zero division gives 0.0. `mcc = (tp*tn - fp*fn) / sqrt((tp+fp)(tp+fn)(tn+fp)(tn+fn))`, or 0 when the denominator is 0.
   - `confusion_text(y_true, y_pred, names)`: a 2×2 table titled "true \ predicted" (the paper's matrices had no axis titles).
5. **The run marker:** a markdown cell whose first line is exactly `# ## Run`. Tests execute only the code above this cell.
6. **Data:**
   - `dataset_root(slug)` works as in the MultiFusionNet spec: `/kaggle/input/<name>` first, then kagglehub.
   - **TB** (`tawsifurrahman/tuberculosis-tb-chest-xray-dataset`): `*.png` files under folders named `Normal` (label 0) and `Tuberculosis` (label 1), matched case-insensitively, skipping `__MACOSX`. Keep it balanced as in the paper: n = min of the two counts, sampled with seed 0. Print the counts beside the paper's 3,500 + 3,500.
   - **Pneumothorax:**
     - If `dataset_root(PNEUMO_SLUG)` works, find a CSV in which one column's values end in `.png` and one 0/1 column's name contains "pneumo". Resolve image paths with rglob by file name. Labels are 1 = pneumothorax.
     - If not, print how to attach the dataset (Kaggle "Add Input") and skip the task.
     - Note in markdown that this is a PNG mirror of SIIM-ACR, that the user must check its terms, and that the paper used the 512×512 conversion.
   - **SMOKE:** synthetic 64×64 PNGs, 30 per class (class 1 has a bright disc).
   - **Split:** stratified `train_test_split`, twice, with seed 0, fixed for all seeds. Assert that the index sets are disjoint and cover everything.
7. **Features:**
   - Model: `keras.applications.EfficientNetV2L(include_top=False, pooling="avg", weights="imagenet" (None under SMOKE), input_shape=(IMG_SIZE, IMG_SIZE, 3))`. Its built-in preprocessing maps [0, 255] to (−1, 1), matching the paper.
   - Images: PIL → RGB → bilinear resize → float32 in [0, 255]. Predict in batches.
   - Cache to `WORK/<task>_effv2l_<IMG_SIZE>.npy` and skip when it exists. Print the shape (N, 1280).
   - Then standardise with the training mean and std (eps 1e-6).
8. **Methods** (per task and seed: fit on train, choose hyperparameters on validation, report test once):
   - **S-ELM:** W, b ~ U(−s, s), with s chosen from {0.5, 1, 2} / sqrt(n) by validation accuracy; C by pinv.
   - **O-ELM (the paper):** `ica_optimize` with `cost_fn = lambda v: elm_fit(Xtr, Ttr, *unpack(v, n, HIDDEN))[1]` (training MSE, as in Eq. 4), `init_scale = s`, and the CONFIG ICA settings. Then C comes from `elm_fit`. Keep `history` for a plot.
   - **TL head:** a keras `Sequential` of Dense(256, relu) → Dropout(0.3) → Dense(2, softmax) on the standardised features. Adam 1e-3, 50 epochs, batch 32, keeping the weights with the best validation accuracy.
   - **Modern:** `LogisticRegression` with C chosen on validation from {0.01, 0.1, 1, 10} (max_iter 2000), and a ridge ELM with λ chosen on validation from {1e-3, 1e-2, 1e-1, 1}.
   - **Pneumothorax only:** apply imblearn's `SMOTE(random_state=seed)` to the training features only, as the paper did; never to validation or test.
9. **RAD-DINO check** (when RADDINO is set): `transformers.AutoModel.from_pretrained("microsoft/rad-dino")` and `AutoImageProcessor`, taking the CLS token (`last_hidden_state[:, 0]`). Run the same split, standardisation, LogisticRegression and S-ELM, giving rows "RAD-DINO + LR" and "RAD-DINO + S-ELM". Wrap it in try/except and print why it was skipped (no internet, for example).
10. **Results:**
    - Per task × method: mean ± sd over seeds of sensitivity, specificity, precision, F1, accuracy and MCC, beside the paper's numbers.

      | Task | Method | Paper |
      |---|---|---|
      | TB | O-ELM | sens 97.42 · prec 98.34 · F1 97.78 · acc 97.85 (Table II) / 98.20 (Table III) · MCC 0.96 |
      | TB | S-ELM | acc 95.93 |
      | TB | TL-ENet | acc 94.86 |
      | Pneumothorax | O-ELM | sens 95.86 · prec 86.34 · F1 90.85 · acc 84.69 · MCC 0.44 |
      | Pneumothorax | S-ELM | acc 73.76 |
      | Pneumothorax | TL-ENet | acc 82.09 |

    - Confusion tables for O-ELM, seed 0.
    - The ICA best-cost history plotted with matplotlib, saved as PNG.
    - Save `RESULTS/cnn_o_elmnet_<task>.csv`.

## Edge cases
No internet on Kaggle; a missing dataset; RGBA or grayscale PNGs; an empire with no colonies; all costs equal; iters = 0, which returns the best initial country.

## Acceptance
- `tests/test_cnn_o_elmnet.py` (CPU) checks:
  1. `elm_fit` on 200×10 random X with labels from a random linear teacher (p = 50) reaches training accuracy ≥ 0.95;
  2. the returned mse equals `((elm_predict - T) ** 2).mean()`;
  3. `pack` / `unpack` round-trip exactly;
  4. `ica_optimize` on `cost(v) = ||v||²` (dim 20, 30 countries, 5 imperialists, 30 iterations, init_scale 1): history never increases, and the final best is below half the initial best;
  5. the same seed gives an identical history;
  6. `metrics_binary` with tp = 8, fn = 2, fp = 1, tn = 9 gives sensitivity 0.8, precision 8/9, accuracy 0.85 and mcc ≈ 0.70353;
  7. n_imperialists ≥ n_countries raises ValueError.
- `SMOKE=1 python reproduce/cnn_o_elmnet.py` finishes on CPU in under 3 minutes and writes the results CSV.
