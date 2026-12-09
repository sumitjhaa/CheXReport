"""CRRGN core: the decision reward, group advantages, next-step reward and action-level conformal layer.

Every function implements an equation or proposition of the paper in research/paper (cited in its
docstring), so the paper's claims can be tested without data or a GPU: see test_crrgn_core.py.
NumPy and the standard library only, so the file also works as a Kaggle utility script or on Colab.
"""
from __future__ import annotations

import json
import math
import re

import numpy as np

ACTIONS = ("urgent_communication", "repeat_radiograph", "additional_views", "ct_chest",
           "other_imaging", "tests_or_correlation", "compare_with_prior", "referral")   # A1..A8
WEIGHTS = np.array([3, 2, 2, 2, 2, 1, 1, 1], dtype=float)                             # Table II
KAPPA = 0.75
URGENCY = ("now", "24h", "routine")

# ------------------------------------------------------------------ decision loss and reward


def decision_loss(p, q, w=WEIGHTS, kappa=KAPPA):
    """Eq. 1. (q - p)+ is a missed action, (p - q)+ an invented one. Shapes (..., 8) -> (...)."""
    if not 0.5 <= kappa < 1:
        raise ValueError("kappa must lie in [1/2, 1), or the loss can exceed 1")
    p, q = np.asarray(p, float), np.asarray(q, float)
    miss, invent = np.clip(q - p, 0, None), np.clip(p - q, 0, None)
    return (w * (kappa * miss + (1 - kappa) * invent)).sum(-1) / (kappa * w.sum())


def r_dec(p, q, **kw):
    """Eq. 2: R_dec = 1 - L(l(strip y_hat), l(strip y))."""
    return 1.0 - decision_loss(p, q, **kw)


def actionability_gap(p_gen, p_ref, z, **kw) -> float:
    """Eq. 3: mean loss of the evaluation reader on generated reports minus on reference reports."""
    return float(decision_loss(p_gen, z, **kw).mean() - decision_loss(p_ref, z, **kw).mean())


def urgent_recall(p_gen, z, thr=0.5) -> float:
    """P(l_E(strip y_hat)_A1 >= thr | z_A1 = 1)."""
    pos = np.asarray(z)[:, 0] == 1
    return float((np.asarray(p_gen)[pos, 0] >= thr).mean()) if pos.any() else float("nan")


# ------------------------------------------------------------------ group RL for the writer


def gdpo_advantages(R, eps=1e-6):
    """Eq. 4: normalise each reward term within the group, then sum. R: (G, K) -> (G,).
    A term on which every draft scores the same contributes exactly 0."""
    R = np.asarray(R, float)
    return ((R - R.mean(0)) / (R.std(0) + eps)).sum(1)


def grpo_advantages(R, eps=1e-6):
    """Plain GRPO for comparison: sum the terms first, then normalise once."""
    r = np.asarray(R, float).sum(1)
    return (r - r.mean()) / (r.std() + eps)


def draft_fails(p, q, thr=0.5):
    """Sec. 4.4: a draft fails if it misses an action the reference implies (q_a >= 1/2 > p_a)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    return ((q >= thr) & (p < thr)).any(-1)


def prefix_length(n_tokens: int, progress: float, lam_start=0.9, lam_end=0.3) -> int:
    """Sec. 4.4: m = ceil(lambda |y|), with lambda falling linearly over training (progress in [0, 1])."""
    lam = lam_start + (lam_end - lam_start) * min(max(progress, 0.0), 1.0)
    return math.ceil(lam * n_tokens)


# ------------------------------------------------------------------ next-step adapter rewards


def f_beta_weighted(pred, true, w=WEIGHTS, beta2=3.0) -> float:
    """Eq. 5, with beta^2 = 3 so a miss costs three times a false alarm. pred, true: bool (8,)."""
    pred, true = np.asarray(pred, bool), np.asarray(true, bool)
    tp, fn, fp = w[pred & true].sum(), w[~pred & true].sum(), w[pred & ~true].sum()
    den = (1 + beta2) * tp + beta2 * fn + fp
    return 1.0 if den == 0 else float((1 + beta2) * tp / den)


FORBIDDEN = re.compile(
    r"\b(antibiotic|diuretic|furosemide|lasix|heparin|anticoagula\w*|steroid|prednison\w*|insulin|"
    r"prescri\w*|administer\w*|dose|dosage|\d+\s?mg|start (on|treatment)|treat (with|by)|thoracostomy|"
    r"chest tube (insertion|placement)|drain(age)? (it|the effusion))\b", re.I)


def is_forbidden(text: str) -> bool:
    """The forbidden gate: any medication or treatment wording (a lexicon; widen it from D_design errors)."""
    return bool(FORBIDDEN.search(text))


def parse_next_steps(text: str):
    """The schema gate (Fig. 2). Returns (ok, actions bool (8,), steps). ok is False on any schema error."""
    try:
        steps = json.loads(text)["next_steps"]
        acts = np.zeros(len(ACTIONS), bool)
        for s in steps:
            acts[ACTIONS.index(s["action"])] = True
            if "urgency" in s and s["urgency"] not in URGENCY:
                raise ValueError(s["urgency"])
            if not all(isinstance(i, int) for i in s.get("evidence", [])):
                raise ValueError("evidence must be sentence indices")
        return True, acts, steps
    except (ValueError, KeyError, TypeError, AttributeError):   # json errors are ValueErrors
        return False, np.zeros(len(ACTIONS), bool), []


def gated(terms, schema_ok: bool, forbidden: bool, minima):
    """Table V: a sample that fails either gate gets the minimum of every term."""
    return np.asarray(minima, float) if (not schema_ok or forbidden) else np.asarray(terms, float)


# ------------------------------------------------------------------ stripping and rule labels

_RECOMMEND = re.compile(
    r"\b(recommend\w*|suggest\w*|advis\w*|consider\w*|should be (obtained|performed|considered)|"
    r"could be (obtained|performed|considered)|would be (helpful|useful)|is (needed|warranted)|"
    r"follow[- ]?up (is|recommended|advised|with)|further (evaluation|assessment) with)\b", re.I)
_COMMUNICATE = re.compile(
    r"\b(discussed with|notified|paged|communicated|telephoned|called to|informed|"
    r"critical (result|finding)s?)\b", re.I)
_ACTION_CUES = (   # A1..A8; only applied to recommendation or communication sentences
    _COMMUNICATE,
    re.compile(r"\b(repeat|follow[- ]?up|short[- ]interval|serial)\b.{0,40}\b(radiograph|x-?ray|film|cxr)s?\b", re.I),
    re.compile(r"\b(lateral|decubitus|expiratory|oblique|lordotic|pa and lateral)\b.{0,30}\bviews?\b", re.I),
    re.compile(r"\b(ct|cta|computed tomography)\b", re.I),
    re.compile(r"\b(ultrasound|sonograph\w*|echocardiogra\w*|mri|pet)\b", re.I),
    re.compile(r"\b(clinical(ly)? correlat\w*|correlate clinically|laborator\w*)\b", re.I),
    re.compile(r"\b(prior|previous|outside|old) (studies|films|images|imaging|exams?)\b", re.I),
    re.compile(r"\b(referr\w*|refer to|consult\w*)\b", re.I),
)
_ABBREV = re.compile(r"\b(Dr|Mr|Ms|Mrs|approx|vs|e\.g|i\.e)\.", re.I)


def sentences(report: str) -> list[str]:
    """Split on . ; ! ? and newlines, without splitting 'Dr.' or decimals like '1.5'."""
    t = _ABBREV.sub(lambda m: m.group(0)[:-1] + "<DOT>", report)
    parts = re.split(r"(?<=[.;!?])\s+|\n+", t)
    return [s.replace("<DOT>", ".").strip() for s in parts if s.strip()]


def is_recommendation(sentence: str) -> bool:
    return bool(_RECOMMEND.search(sentence) or _COMMUNICATE.search(sentence))


def strip(report: str) -> str:
    """Sec. 3.3: drop recommendation and communication sentences, keep the description."""
    return " ".join(s for s in sentences(report) if not is_recommendation(s))


def rule_labels(report: str) -> np.ndarray:
    """A rule-based z(y): a cross-check for the LLM extractor, not the main label source (Sec. 3.2)."""
    z = np.zeros(len(ACTIONS), bool)
    for s in sentences(report):
        if is_recommendation(s):
            z |= np.array([bool(c.search(s)) for c in _ACTION_CUES])
    return z


# ------------------------------------------------------------------ action-level conformal layer


def k_marginal(n: int, alpha: float) -> int:
    """Eq. 6, first line: k = floor((n + 1) alpha)."""
    return math.floor((n + 1) * alpha + 1e-12)   # tolerance: (19 + 1) * 0.05 is 0.99999... in floats


def k_simultaneous(n: int, alpha: float, delta: float, n_classes: int = len(ACTIONS)) -> int:
    """Eq. 6, second line: the largest k with BinomCDF(k - 1; n, alpha) <= delta / n_classes."""
    target, cdf, k = delta / n_classes, 0.0, 0
    la, lb, lgn = math.log(alpha), math.log1p(-alpha), math.lgamma(n + 1)
    while k < n:
        cdf += math.exp(lgn - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * la + (n - k) * lb)
        if cdf > target:            # cdf is now P(Bin <= k), the condition for k + 1
            break
        k += 1
    return k


def min_positives(alpha: float, delta: float | None = None, n_classes: int = len(ACTIONS)) -> int:
    """Smallest positive count per class for which a finite threshold exists (Sec. 4.8)."""
    n = 1
    while (k_marginal(n, alpha) if delta is None else k_simultaneous(n, alpha, delta, n_classes)) < 1:
        n += 1
    return n


def fit_thresholds(S, Z, alpha, delta: float | None = None) -> np.ndarray:
    """tau_a = k_a-th smallest score among class-a calibration positives (Prop. 2); -inf if k_a = 0.
    S, Z: (N, K) scores and labels. delta=None: marginal bound (2i); else simultaneous (2ii)."""
    S, Z = np.asarray(S, float), np.asarray(Z, bool)
    K = S.shape[1]
    alpha = np.broadcast_to(np.asarray(alpha, float), (K,))
    tau = np.full(K, -np.inf)
    for a in range(K):
        pos = np.sort(S[Z[:, a], a])
        k = k_marginal(len(pos), alpha[a]) if delta is None else k_simultaneous(len(pos), alpha[a], delta, K)
        if k >= 1:
            tau[a] = pos[k - 1]
    return tau


def action_sets(S, tau) -> np.ndarray:
    """C(x) = {a : s_a(x) >= tau_a}. A miss is s_a < tau_a: strict, so ties keep the bound (Prop. 2)."""
    return np.asarray(S, float) >= np.asarray(tau, float)


def miss_rates(C, Z) -> np.ndarray:
    """Realised P(a not in C | z_a = 1) per class (nan for a class with no positives)."""
    C, Z = np.asarray(C, bool), np.asarray(Z, bool)
    return np.array([(~C[Z[:, a], a]).mean() if Z[:, a].any() else np.nan for a in range(Z.shape[1])])


def fit_router(H, Z, alpha, alpha0):
    """Prop. 3: per-class thresholds on the image-side head, plus one on max_a h_a over studies with z != 0."""
    H, Z = np.asarray(H, float), np.asarray(Z, bool)
    return fit_thresholds(H, Z, alpha), fit_thresholds(H.max(1, keepdims=True), Z.any(1, keepdims=True), alpha0)[0]


def route_small(H, tau, tau0) -> np.ndarray:
    """Route only if every class is below its threshold and the study score is below tau0 (-inf: never)."""
    H = np.asarray(H, float)
    return (H < tau).all(1) & (H.max(1) < tau0)


def triage(C, c_max: int):
    """Sec. 4.8: urgent flag if A1 is in C(x); defer if |C(x)| > c_max."""
    C = np.asarray(C, bool)
    return C[:, 0], C.sum(1) > c_max
