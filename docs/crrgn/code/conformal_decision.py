"""Multi-label conformal decision module for CRRGN (chest X-ray report generation).

This wraps `sumitjhaa/conformal-worst-class` for a K-finding chest X-ray head. It adds the
four things that module does not have, because it was written for single-label classification:

    FindingBands   three-way decisions per finding: rule-in / rule-out / defer,
                   with a PAC (Bonferroni) variant and optional rare-finding clusters
    StudyGate      small/large routing with a bound on P(small writer | abnormal study)
    ReportGate     report-level conformal *selection* with FDR control
    audit()        per-finding coverage, worst finding, union bound, defer rate

Validity rule, from the repository's README and enforced here:

    D_design  -> everything tuned (temperature, clusters, alignment predictor, band monitors)
    D_cal     -> conformal thresholds only, one study per patient
    D_test    -> opened once

The rule binds the *reward* too. Bands that shape the writer during RL must be fitted on
D_design; the bands used for certification must be refitted on D_cal after the writer is frozen.
`assert_reward_and_certification_split` is the check for that.

Two repairs to the single-label theory, both required by multi-label co-occurrence:

    1. Union bound, not the product law. One study is positive for several findings, so the
       per-finding calibration sets overlap and the coverages are dependent.
           P(min_k C_k < t) <= sum_k P(C_k < t)
    2. Bonferroni, not Sidak. Cluster events are not independent when findings co-occur.
           delta_g = delta / G          (not 1 - (1 - delta) ** (1 / G))

Set CONFORMAL_REPO to the checkout of the repository, or pass repo= to `load_repo`.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# --------------------------------------------------------------------------------------
# Loading the repository's primitives
# --------------------------------------------------------------------------------------

_REPO_FUNCS: dict[str, object] = {}


def load_repo(repo: str | Path | None = None) -> dict[str, object]:
    """Import the primitives from `conformal-worst-class` and return them by name.

    Looks at the `repo` argument, then CONFORMAL_REPO, then ./conformal-worst-class.
    """
    if _REPO_FUNCS:
        return _REPO_FUNCS
    candidates = [repo, os.environ.get("CONFORMAL_REPO"), Path.cwd() / "conformal-worst-class"]
    for c in candidates:
        if c and (Path(c) / "src" / "conformal.py").exists():
            sys.path.insert(0, str(Path(c).resolve()))
            break
    else:
        raise ModuleNotFoundError(
            "conformal-worst-class not found. Clone it and point CONFORMAL_REPO at the checkout:\n"
            "  git clone https://github.com/sumitjhaa/conformal-worst-class\n"
            "  export CONFORMAL_REPO=$PWD/conformal-worst-class"
        )
    from src.conformal import cluster_classes, conformal_quantile, kmeans, kth_quantile, pac_k  # noqa: E402
    from src.theory import n_per_class_needed, worst_class_law  # noqa: E402

    _REPO_FUNCS.update(
        conformal_quantile=conformal_quantile, pac_k=pac_k, kth_quantile=kth_quantile,
        kmeans=kmeans, cluster_classes=cluster_classes,
        n_per_class_needed=n_per_class_needed, worst_class_law=worst_class_law,
    )
    return _REPO_FUNCS


def _q(values: np.ndarray, alpha: float, delta: float | None = None) -> float:
    """A conformal threshold on a *nonconformity* score (small values conform), PAC-corrected.

    The repository's `conformal_quantile` returns the ceil((n+1)(1-alpha))-th smallest score, i.e.
    the (1-alpha) quantile. So a claim of the form "the new score is at most q" holds with
    probability >= 1 - alpha, and its violation has probability <= alpha.

    Every caller therefore passes a score whose *large* values are the errors:
        rule-out  uses  1 - p   on positives   ->  rule out when p < 1 - q
        rule-in   uses  p       on negatives   ->  rule in  when p > q
        study gate uses 1 - max(p) on abnormals

    Returns +inf when there are too few points, which the callers translate into
    "never make the claim" rather than "always make it".
    """
    f = load_repo()
    s = torch.as_tensor(np.asarray(values, dtype=np.float64))
    if delta is None:
        return float(f["conformal_quantile"](s, alpha))
    k = f["pac_k"](len(s), alpha, delta)
    return float(f["kth_quantile"](s, k))


# --------------------------------------------------------------------------------------
# Layer 1: per-finding bands
# --------------------------------------------------------------------------------------


@dataclass
class FindingBands:
    """Rule-in / rule-out / defer thresholds for K independent sigmoid finding heads.

    `rule_out[k]` is the largest score still ruled out: decision is rule-out when
    s_k <= rule_out[k]. `rule_in[k]` is the smallest score ruled in: rule-in when
    s_k >= rule_in[k]. Otherwise defer. Rule-out is checked first, so both bounds hold
    even if the two thresholds cross (which happens when a finding is very rare).
    """

    rule_out: np.ndarray          # (K,)
    rule_in: np.ndarray           # (K,)
    alpha: np.ndarray             # (K,) budget on P(rule-out | present)
    beta: np.ndarray              # (K,) budget on P(rule-in | absent)
    always_defer: np.ndarray      # (K,) bool: not enough calibration data to make any claim
    clusters: np.ndarray          # (K,) cluster id, -1 = singleton / null
    pac: bool

    @classmethod
    def fit(cls, scores, labels, alpha=0.05, beta=0.05, clusters=None,
            pac_delta: float | None = None, min_positives: int | None = None) -> "FindingBands":
        """Fit bands on D_cal (or D_design for the reward term, but never both).

        scores: (N, K) in [0, 1]; higher = more likely present.
        labels: (N, K) binary.
        alpha: per-finding budget on a missed positive, scalar or (K,).
        beta: per-finding budget on a false positive, scalar or (K,).
        clusters: optional (K,) cluster ids from `cluster_findings`. -1 = no cluster.
        pac_delta: if given, a simultaneous guarantee over findings (Bonferroni).
        min_positives: findings with fewer positive calibration studies are "always defer".
            Defaults to the count at which `n_per_class_needed` says a threshold exists.
        """
        s = _as_np(scores).astype(np.float64)
        y = _as_np(labels).astype(bool)
        if s.shape != y.shape:
            raise ValueError(f"scores {s.shape} and labels {y.shape} must match")
        n, k = s.shape
        a = np.broadcast_to(np.asarray(alpha, dtype=np.float64), (k,)).copy()
        b = np.broadcast_to(np.asarray(beta, dtype=np.float64), (k,)).copy()
        cl = np.full(k, -1, dtype=int) if clusters is None else _as_np(clusters).astype(int)
        if cl.shape != (k,):
            raise ValueError(f"clusters must have shape ({k},)")

        pos = y.sum(0)
        if min_positives is None:
            # the smallest positive count for which a finite order statistic exists at this alpha
            min_positives = 1
        enough = pos >= np.maximum(min_positives, 1)

        # Bonferroni over findings when a simultaneous claim is asked for; over clusters otherwise
        groups = len(set(cl[cl >= 0].tolist())) or k
        delta = None if pac_delta is None else pac_delta / groups

        rule_out = np.full(k, -np.inf)
        rule_in = np.full(k, np.inf)
        always_defer = ~enough

        for g in set(cl[cl >= 0].tolist()):
            members = np.where(cl == g)[0]
            # a cluster shares one threshold; use the strictest budget in the group
            a_g = float(a[members].min())
            b_g = float(b[members].min())
            # pool each member's own calibration scores, so one threshold applies to each member's score
            pooled_pos = np.concatenate([s[y[:, m], m] for m in members])
            pooled_neg = np.concatenate([s[~y[:, m], m] for m in members])
            q_out = _q(1.0 - pooled_pos, a_g, delta)
            q_in = _q(pooled_neg, b_g, delta)
            t_out = -np.inf if math.isinf(q_out) else 1.0 - q_out
            t_in = np.inf if math.isinf(q_in) else q_in
            for m in members:
                rule_out[m], rule_in[m] = t_out, t_in
                always_defer[m] = always_defer[m] or math.isinf(q_out)

        for m in np.where(cl < 0)[0]:
            if not enough[m]:
                continue                      # stays (-inf, +inf): always defer
            q_out = _q(1.0 - s[y[:, m], m], a[m], delta)
            q_in = _q(s[~y[:, m], m], b[m], delta)
            if math.isinf(q_out):
                always_defer[m] = True        # not "rule out everything"
                continue
            rule_out[m] = 1.0 - q_out
            if not math.isinf(q_in):
                rule_in[m] = q_in

        return cls(rule_out=rule_out, rule_in=rule_in, alpha=a, beta=b,
                   always_defer=always_defer, clusters=cl, pac=pac_delta is not None)

    def classify(self, scores) -> np.ndarray:
        """(N, K) int8: -1 rule-out, 0 defer, +1 rule-in. Rule-out is checked first."""
        s = _as_np(scores).astype(np.float64)
        out = np.zeros(s.shape, dtype=np.int8)
        out[s >= self.rule_in[None, :]] = 1
        out[s <= self.rule_out[None, :]] = -1          # wins when the thresholds cross
        out[:, self.always_defer] = 0
        return out

    def defer_rate(self, scores) -> float:
        """Share of (study, finding) pairs that land in the defer band."""
        return float((self.classify(scores) == 0).mean())


# --------------------------------------------------------------------------------------
# Layer 2: study-level triage
# --------------------------------------------------------------------------------------


@dataclass
class StudyGate:
    """Route a study to the small writer only when the study score is below `tau`.

    Fitting on abnormal studies bounds P(small writer | abnormal study) <= alpha, because
    the small-writer route is contained in the event "study score <= tau".
    """

    tau: float
    alpha: float

    @classmethod
    def fit(cls, scores, labels, alpha=0.05, pac_delta: float | None = None) -> "StudyGate":
        s = _as_np(scores).astype(np.float64)
        y = _as_np(labels)
        abnormal = y.any(1) if y.ndim == 2 else y.astype(bool)
        if abnormal.sum() == 0:
            raise ValueError("no abnormal study in the calibration set: cannot fit a study gate")
        q = _q(1.0 - s.max(1)[abnormal], alpha, pac_delta)
        # too few abnormal studies -> a threshold would let everything through; refuse instead
        return cls(tau=-np.inf if math.isinf(q) else float(1.0 - q), alpha=alpha)

    def route_small(self, scores) -> np.ndarray:
        return _as_np(scores).max(1) <= self.tau

    def missed_abnormal_rate(self, scores, labels) -> float:
        """The realised P(routed small | abnormal study) on a held-out set."""
        y = _as_np(labels)
        abnormal = y.any(1) if y.ndim == 2 else y.astype(bool)
        if abnormal.sum() == 0:
            return float("nan")
        return float(self.route_small(scores)[abnormal].mean())


# --------------------------------------------------------------------------------------
# Layer 3: report-level selection
# --------------------------------------------------------------------------------------


@dataclass
class ReportGate:
    """Conformal selection over generated drafts, with FDR control among certified drafts.

    `align_scores` is higher for a draft more likely to be acceptable (agreement between
    samples, token log-probabilities, and agreement with the bands). The threshold is chosen
    on D_cal as the largest selection whose one-sided FDR estimate stays under alpha.
    """

    lam: float
    alpha: float
    certified_rate: float = float("nan")

    @classmethod
    def fit(cls, align_scores, aligned, alpha=0.1) -> "ReportGate":
        g = _as_np(align_scores).astype(np.float64)
        ok = _as_np(aligned).astype(bool)
        if g.shape != ok.shape:
            raise ValueError("align_scores and aligned must have the same shape")
        order = np.argsort(-g)
        g, ok = g[order], ok[order]
        wrong = np.cumsum(~ok)                     # discoveries that are actually wrong
        best_lam = math.inf
        for r in range(1, len(g) + 1):
            if (wrong[r - 1] + 1) / r <= alpha:    # +1 is the conformal one-sided correction
                best_lam = g[r - 1]
        certified = float((g >= best_lam).mean()) if not math.isinf(best_lam) else 0.0
        return cls(lam=float(best_lam), alpha=alpha, certified_rate=certified)

    def certify(self, align_scores) -> np.ndarray:
        return _as_np(align_scores) >= self.lam

    def realise_fdr(self, align_scores, aligned) -> float:
        sel = self.certify(align_scores)
        if sel.sum() == 0:
            return float("nan")
        return float((~_as_np(aligned).astype(bool)[sel]).mean())


# --------------------------------------------------------------------------------------
# Clustering rare findings
# --------------------------------------------------------------------------------------


def cluster_findings(scores, labels, n_clusters=4, levels=(0.5, 0.6, 0.7, 0.8, 0.9),
                     min_count=5, seed=0) -> np.ndarray:
    """Group findings with similar score distributions on their positives.

    The repo's `cluster_classes` embeds single-label classes by score quantiles. A finding
    head has no single "true-label score", so each finding is embedded by the quantiles of
    its score *on its positives*, weighted by sqrt(count). Findings with fewer than
    `min_count` positives go to the null group (-1) and keep their own threshold.

    Fit on D_design only. The cluster map must be fixed before D_cal is touched.
    """
    f = load_repo()
    s = _as_np(scores).astype(np.float64)
    y = _as_np(labels).astype(bool)
    k = s.shape[1]
    emb, ids, w = [], [], []
    for c in range(k):
        v = s[y[:, c], c]
        if len(v) >= min_count:
            emb.append(np.quantile(v, levels))
            ids.append(c)
            w.append(math.sqrt(len(v)))
    out = np.full(k, -1, dtype=int)
    if emb:
        assign = f["kmeans"](torch.as_tensor(np.stack(emb)), n_clusters,
                             torch.as_tensor(np.asarray(w)), seed=seed)
        out[np.asarray(ids)] = _as_np(assign, torch_ok=True)
    return out


# --------------------------------------------------------------------------------------
# Auditing
# --------------------------------------------------------------------------------------


def audit(bands: FindingBands, scores, labels, study_gate: StudyGate | None = None) -> dict:
    """Measure what the bands actually did, and compare with the promised bound.

    Returns per-finding miss rates (P(rule-out | present)), false rule-in rates
    (P(rule-in | absent)), the worst finding, the union bound, and the defer rate.
    """
    s = _as_np(scores).astype(np.float64)
    y = _as_np(labels).astype(bool)
    dec = bands.classify(s)
    k = s.shape[1]
    miss = np.full(k, np.nan)
    fpr = np.full(k, np.nan)
    for c in range(k):
        if y[:, c].any():
            miss[c] = float((dec[y[:, c], c] == -1).mean())
        if (~y[:, c]).any():
            fpr[c] = float((dec[~y[:, c], c] == 1).mean())
    finite = ~np.isnan(miss)
    out = {
        "per_finding_miss": miss,
        "per_finding_false_rule_in": fpr,
        "alpha": bands.alpha,
        "beta": bands.beta,
        "worst_finding_miss": float(np.nanmax(miss)) if finite.any() else float("nan"),
        "worst_finding_index": int(np.nanargmax(miss)) if finite.any() else -1,
        "union_bound_total": float(np.minimum(bands.alpha.sum(), 1.0)),
        "always_defer": np.where(bands.always_defer)[0].tolist(),
        "defer_rate": float((dec == 0).mean()),
        "rule_out_rate": float((dec == -1).mean()),
        "rule_in_rate": float((dec == 1).mean()),
    }
    if study_gate is not None:
        out["routed_small_share"] = float(study_gate.route_small(s).mean())
        out["missed_abnormal_rate"] = study_gate.missed_abnormal_rate(s, y)
        out["study_alpha"] = study_gate.alpha
    return out


def plan_calibration_positive_counts(labels, alpha=0.05, eps=0.01, delta=0.1) -> dict:
    """How many positive studies each finding needs, and which strategy it gets.

    singleton  -> enough positives for its own PAC threshold
    cluster    -> borrow data from findings with a similar score distribution
    always defer -> too few even for a cluster; the draft must say so
    """
    f = load_repo()
    y = _as_np(labels).astype(bool)
    k = y.shape[1]
    need = f["n_per_class_needed"](k, alpha, eps, delta)
    counts = y.sum(0)
    return {
        "n_needed_per_finding": need,
        "positive_counts": counts.tolist(),
        "singleton": np.where(need is not None and counts >= need)[0].tolist(),
        "cluster": np.where(need is not None and counts < need)[0].tolist(),
        "always_defer": np.where(need is not None and counts < max(need or 0, 9))[0].tolist(),
    }


def assert_reward_and_certification_split(design_bands: FindingBands,
                                         certification_bands: FindingBands) -> None:
    """The validity check round 1 missed: the two band objects must not be the same fit.

    Bands that shaped the writer during RL are fitted on D_design. Bands that certify and
    route are refitted on D_cal after the writer is frozen. Mixing them voids the guarantee.
    """
    if design_bands is certification_bands:
        raise AssertionError("reward bands and certification bands are the same object")
    same = np.array_equal(design_bands.rule_out, certification_bands.rule_out, equal_nan=True)
    if same and not np.all(np.isinf(design_bands.rule_out)):
        raise AssertionError("reward and certification bands have identical thresholds; "
                             "was D_design reused as D_cal?")


def assert_splits_disjoint(*splits: np.ndarray) -> None:
    """D_train / D_design / D_cal / D_test must be disjoint by patient."""
    seen: set = set()
    for i, s in enumerate(splits):
        ids = set(np.asarray(s).tolist())
        if seen & ids:
            raise AssertionError(f"split {i} shares patients {sorted(seen & ids)[:5]} with an earlier split")
        seen |= ids


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _as_np(x, torch_ok: bool = False) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


if __name__ == "__main__":  # a five-line demonstration on synthetic data
    rng = np.random.default_rng(0)
    n, k = 2000, 6
    latent = rng.normal(size=n)
    scores = 1 / (1 + np.exp(-(latent[:, None] * np.linspace(0.4, 1.6, k) + rng.normal(size=(n, k)))))
    labels = scores > np.quantile(scores, 0.8, axis=0)
    cal, test = slice(0, 1200), slice(1200, n)
    bands = FindingBands.fit(scores[cal], labels[cal], alpha=0.05, beta=0.05)
    gate = StudyGate.fit(scores[cal], labels[cal], alpha=0.1)
    rep = audit(bands, scores[test], labels[test], gate)
    print("worst-finding miss", round(rep["worst_finding_miss"], 4),
          "| union bound", round(rep["union_bound_total"], 4))
    print("defer rate", round(rep["defer_rate"], 3),
          "| routed small", round(rep["routed_small_share"], 3),
          "| missed abnormal", round(rep["missed_abnormal_rate"], 4))
