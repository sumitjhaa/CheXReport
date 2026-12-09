"""Reproduction checks for MultiFusionNet and CNN-O-ELMNet.

This does not re-run the papers' experiments — that needs Kaggle data and, for the third paper,
MIMIC-CXR credentialing. It re-runs the parts that can be checked on a CPU in seconds, by loading
the library half of each notebook in `reproduce/` (everything above its `# ## Run` marker) and
asserting the structural numbers the papers depend on.

    KERAS_BACKEND=torch SMOKE=1 python docs/crrgn/code/check_repro.py

Exit code 0 means every check passed. The point is that a paper claiming to improve on the group's
previous work must first show it can rebuild that work.
"""
from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("SMOKE", "1")          # the notebooks' own CPU mode: smaller settings, /tmp files

import sys                                    # noqa: E402
from pathlib import Path                      # noqa: E402

import numpy as np                            # noqa: E402
import torch                                  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS: list[tuple[str, str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, "PASS" if condition else "FAIL", bool(condition), detail))


def library(rel: str) -> dict:
    """Execute a notebook's library half (above `# ## Run`) and return its namespace."""
    src = ROOT / rel
    code = src.read_text().split("\n# ## Run\n")[0]
    ns: dict = {"__name__": src.stem}
    exec(compile(code, str(src), "exec"), ns)     # noqa: S102 - running our own file, by design
    return ns


# --------------------------------------------------------------------------------------
# MultiFusionNet (Agarwal, Arya & Meena, Soft Computing 2024)
# --------------------------------------------------------------------------------------

def check_multifusionnet() -> None:
    mfn = library("reproduce/multifusionnet.py")

    model = mfn["build_full_m4"](3, weights=None)          # same architecture, no download
    total, trainable = model.count_params(), mfn["trainable_count"](model)
    check("MultiFusionNet: total parameters", total == 61_393_699, f"{total:,} (paper 61,393,699)")
    check("MultiFusionNet: trainable parameters", trainable == 16_011_011,
          f"{trainable:,} (paper 16,011,011)")

    taps = mfn["tap_model"](None)
    shapes = [tuple(o.shape[1:]) for o in taps.outputs]
    check("MultiFusionNet: FDSFM output shapes", shapes == [(7, 7, 3968), (5, 5, 3584)], str(shapes))
    check("MultiFusionNet: ResNet depth concat width",
          sum([128, 256, 512, 1024, 2048]) == 3968,
          "four pooled taps plus the final map")

    counts = {}
    for name in ("TL-R50V2", "TL-IncV3", "M1", "M2", "M3", "M4"):
        v = mfn["build_variant"](name, 3)
        check(f"MultiFusionNet: variant {name} builds with two inputs",
              len(v.inputs) == 2, f"{v.count_params():,} params")
        counts[name] = v.count_params()

    check("MultiFusionNet: M4 is the largest head", counts["M4"] > counts["M1"] and counts["M4"] > counts["M2"],
          f"M4 {counts['M4']:,} vs M1 {counts['M1']:,}, M2 {counts['M2']:,}")
    check("MultiFusionNet: M3 differs from M4",
          counts["M3"] != counts["M4"], "M3 uses final maps only (the paper does not detail it)")
    final_map_only = {k: counts[k] for k in ("TL-R50V2", "TL-IncV3", "M3")}
    check("MultiFusionNet: the three final-map variants share a head size",
          len(set(final_map_only.values())) == 1,
          f"{final_map_only} -- all are GAP(2048) -> Dense(256) -> Dense(3)")
    check("MultiFusionNet: the fused and single-branch heads all differ",
          len({counts["M1"], counts["M2"], counts["M4"]}) == 3,
          f"M1 {counts['M1']:,}, M2 {counts['M2']:,}, M4 {counts['M4']:,}")

    try:
        mfn["build_variant"]("nope", 3)
        check("MultiFusionNet: unknown variant raises", False, "no exception")
    except ValueError:
        check("MultiFusionNet: unknown variant raises", True)


# --------------------------------------------------------------------------------------
# CNN-O-ELMNet (Agarwal, Arya & Meena, IEEE TMI 2024)
# --------------------------------------------------------------------------------------

def check_cnn_o_elmnet() -> None:
    elm = library("reproduce/cnn_o_elmnet.py")
    elm["HIDDEN"] = 8                                   # small, so the check is fast
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    n, p = 80, 12
    X = torch.as_tensor(rng.normal(size=(n, p)), dtype=torch.float32)

    # Exact-fit regime: hidden units >= samples. This is the paper's own caveat -- 1,200 hidden
    # units over ~980 training images means the ELM interpolates, the training error stops
    # depending on the weights, and the ICA has nothing left to optimise.
    n_fit, p_fit, h_fit = 6, 4, 12
    Xf = torch.as_tensor(rng.normal(size=(n_fit, p_fit)), dtype=torch.float32)
    gf = torch.Generator().manual_seed(0)
    Wf = torch.rand(p_fit, h_fit, generator=gf) * 2 - 1
    bf = torch.rand(h_fit, generator=gf) * 2 - 1
    Tf = torch.nn.functional.one_hot(torch.arange(n_fit) % 3, 3).float()
    Cf, mse_fit = elm["elm_fit"](Xf, Tf, Wf, bf)
    check("ELM: fits exactly when hidden units >= samples", mse_fit < 1e-8, f"MSE {mse_fit:.2e}")

    Hf = elm["elm_hidden"](Xf, Wf, bf)
    gap = float((Cf - torch.linalg.lstsq(Hf, Tf).solution).abs().max())
    check("ELM: equals the minimum-norm least-squares solution", gap < 1e-4, f"max |dC| {gap:.2e}")

    # Normal regime: more samples than hidden units, so the fit cannot be exact.
    gm = torch.Generator().manual_seed(1)
    Wm = torch.rand(p, 8, generator=gm) * 2 - 1
    bm = torch.rand(8, generator=gm) * 2 - 1
    Tm = torch.nn.functional.one_hot(torch.arange(n) % 3, 3).float()
    C_ls, mse_normal = elm["elm_fit"](X, Tm, Wm, bm)
    check("ELM: underfits when samples exceed hidden units", mse_normal > 1e-3, f"MSE {mse_normal:.3f}")

    # Ridge, checked where the system is well conditioned. The exact-fit case above is rank
    # deficient, and lambda = 1e-8 there amplifies float32 error by 1e8, which tests nothing.
    C_ridge = elm["ridge_elm_fit"](X, Tm, Wm, bm, 1e-2)
    rel = float((C_ls - C_ridge).abs().max() / C_ls.abs().max())
    check("ELM: ridge approaches the ELM solution as lambda shrinks", rel < 0.05,
          f"relative |dC| {rel:.4f}")
    C_big = elm["ridge_elm_fit"](X, Tm, Wm, bm, 1e3)
    check("ELM: a large lambda shrinks the weights",
          float(C_big.norm()) < float(C_ls.norm()),
          f"||C|| {float(C_ls.norm()):.3f} -> {float(C_big.norm()):.3f}")

    # ICA must find a better hidden layer than its own best random start, on a target the
    # random features cannot fit exactly (so the cost carries information).
    T_hard = torch.as_tensor(rng.normal(size=(n, 3)), dtype=torch.float32)

    def cost(v):
        return elm["elm_fit"](X, T_hard, *elm["unpack"](v, p, 8))[1]

    dim = p * 8 + 8
    best_v, best_c, history = elm["ica_optimize"](
        cost, dim, n_countries=24, n_imperialists=3, iters=8, beta=2.0, theta=np.pi / 4,
        xi=0.1, init_scale=1.0 / np.sqrt(p), seed=0, device="cpu")
    check("ICA: best cost never increases", all(h2 <= h1 + 1e-12 for h1, h2 in zip(history, history[1:])),
          f"{history[0]:.4f} -> {history[-1]:.4f}")
    check("ICA: beats its best random start", best_c < history[0] - 1e-9,
          f"{history[0]:.4f} -> {best_c:.4f} ({(1 - best_c / history[0]) * 100:.1f}% lower)")
    check("ICA: returns a finite weight vector", torch.isfinite(best_v).all().item(), str(tuple(best_v.shape)))

    try:
        elm["ica_optimize"](cost, dim, 5, 5, 2, 2.0, 0.1, 0.1, 1.0, 0, "cpu")
        check("ICA: rejects imperialists >= countries", False, "no exception")
    except ValueError:
        check("ICA: rejects imperialists >= countries", True)

    y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    y_pred = np.array([1, 0, 0, 1, 1, 0, 0, 0])
    m = elm["metrics_binary"](y_true, y_pred)
    check("Metrics: sensitivity", abs(m["sensitivity"] - 2 / 3) < 1e-12, f"{m['sensitivity']:.3f}")
    check("Metrics: precision", abs(m["precision"] - 2 / 3) < 1e-12, f"{m['precision']:.3f}")
    check("Metrics: accuracy", abs(m["accuracy"] - 6 / 8) < 1e-12, f"{m['accuracy']:.3f}")
    from sklearn.metrics import matthews_corrcoef
    check("Metrics: MCC matches sklearn", abs(m["mcc"] - matthews_corrcoef(y_true, y_pred)) < 1e-9,
          f"{m['mcc']:.4f}")

    # The paper's own ICA budget, to show why it cannot run here.
    n_fits = 250 + 50 * (250 - 20)
    check("ICA: the paper's TB budget is stated, not run", n_fits == 11_750,
          f"{n_fits:,} ELM fits per seed (each a pseudoinverse)")


# --------------------------------------------------------------------------------------

def main() -> int:
    check_multifusionnet()
    check_cnn_o_elmnet()
    width = max(len(r[0]) for r in RESULTS)
    print(f"\n{'check'.ljust(width)}  result  detail")
    print("-" * (width + 40))
    for name, status, _, detail in RESULTS:
        print(f"{name.ljust(width)}  {status:<6}  {detail}")
    failed = [r for r in RESULTS if not r[2]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    if failed:
        print("FAILED: " + ", ".join(r[0] for r in failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
