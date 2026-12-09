"""Tests for the multi-label conformal decision module.

Each test asserts a property the paper claims, not a snapshot. Run from the project root:

    CONFORMAL_REPO=/path/to/conformal-worst-class python -m pytest docs/crrgn/code -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conformal_decision import (  # noqa: E402
    FindingBands, ReportGate, StudyGate, assert_reward_and_certification_split,
    assert_splits_disjoint, audit, cluster_findings, plan_calibration_positive_counts,
)

PREVALENCE = [0.50, 0.40, 0.30, 0.20, 0.10, 0.05]


def synthetic(n=6000, seed=0):
    """Scores are the true probabilities, labels are drawn from them: exchangeable and calibrated.

    A shared latent makes findings co-occur, which is what breaks the independent-Beta law.
    """
    rng = np.random.default_rng(seed)
    k = len(PREVALENCE)
    latent = rng.normal(size=(n, 1))
    logit = latent * 1.1 + rng.normal(size=(n, k)) * 1.3
    logit = logit + np.log(np.array(PREVALENCE) / (1 - np.array(PREVALENCE)))
    scores = 1.0 / (1.0 + np.exp(-logit))
    labels = rng.random(size=(n, k)) < scores
    return scores, labels


def split(n, at=3500):
    return slice(0, at), slice(at, n)


# ---------------------------------------------------------------------------- layer 1


def test_rule_out_bound_holds_per_finding():
    s, y = synthetic()
    cal, test = split(len(s))
    bands = FindingBands.fit(s[cal], y[cal], alpha=0.10, beta=0.10)
    report = audit(bands, s[test], y[test])
    for k, miss in enumerate(report["per_finding_miss"]):
        if np.isnan(miss) or bands.always_defer[k]:
            continue
        assert miss <= 0.10 + 0.03, f"finding {k} missed {miss:.3f} against a 0.10 budget"


def test_rule_in_bound_holds_per_finding():
    s, y = synthetic(seed=1)
    cal, test = split(len(s))
    bands = FindingBands.fit(s[cal], y[cal], alpha=0.10, beta=0.10)
    report = audit(bands, s[test], y[test])
    for k, fpr in enumerate(report["per_finding_false_rule_in"]):
        if np.isnan(fpr) or bands.always_defer[k]:
            continue
        assert fpr <= 0.10 + 0.03, f"finding {k} false rule-in {fpr:.3f} against a 0.10 budget"


def test_three_way_decisions_are_all_used():
    s, y = synthetic(seed=2)
    cal, test = split(len(s))
    bands = FindingBands.fit(s[cal], y[cal], alpha=0.10, beta=0.10)
    dec = bands.classify(s[test])
    assert set(np.unique(dec).tolist()) <= {-1, 0, 1}
    for v in (-1, 0, 1):
        assert (dec == v).any(), f"decision {v} never occurs"
    assert 0.0 < bands.defer_rate(s[test]) < 1.0


def test_rare_finding_never_rules_out():
    s, y = synthetic(seed=3)
    y = y.copy()
    y[:, -1] = False
    y[:4, -1] = True                      # 4 positives for the last finding
    bands = FindingBands.fit(s[:3500], y[:3500], alpha=0.05, beta=0.05)
    assert bands.always_defer[-1], "a finding with 4 positives must not get a threshold"
    assert bands.rule_out[-1] == -np.inf, "and it must never rule the finding out"
    assert not (bands.classify(s[3500:])[:, -1] == -1).any()


def test_pac_is_stricter_than_plain():
    s, y = synthetic(seed=4, n=8000)
    cal, _ = split(len(s), at=5000)
    plain = FindingBands.fit(s[cal], y[cal], alpha=0.05, beta=0.05)
    pac = FindingBands.fit(s[cal], y[cal], alpha=0.05, beta=0.05, pac_delta=0.1)
    finite = ~pac.always_defer & ~plain.always_defer
    assert finite.any()
    assert np.all(pac.rule_out[finite] <= plain.rule_out[finite] + 1e-9), \
        "a simultaneous guarantee must rule out fewer findings, never more"
    assert np.all(pac.rule_in[finite] >= plain.rule_in[finite] - 1e-9), \
        "and must rule in fewer findings, never more"


def test_clustered_findings_share_a_threshold():
    s, y = synthetic(seed=5, n=6000)
    cal, _ = split(len(s))
    cl = cluster_findings(s[cal], y[cal], n_clusters=2, min_count=20)
    assert len(set(c for c in cl.tolist() if c >= 0)) >= 2
    bands = FindingBands.fit(s[cal], y[cal], alpha=0.1, beta=0.1, clusters=cl)
    for g in set(c for c in cl.tolist() if c >= 0):
        members = np.where(cl == g)[0]
        assert np.allclose(bands.rule_out[members], bands.rule_out[members[0]]), \
            "a clustered finding must use its cluster's threshold"


def test_union_bound_covers_the_empirical_worst_finding():
    s, y = synthetic(seed=6)
    cal, test = split(len(s))
    bands = FindingBands.fit(s[cal], y[cal], alpha=0.02, beta=0.02)
    report = audit(bands, s[test], y[test])
    assert report["worst_finding_miss"] <= report["union_bound_total"] + 0.03


# ---------------------------------------------------------------------------- layer 2


def test_study_gate_bounds_missed_abnormals():
    s, y = synthetic(seed=7)
    cal, test = split(len(s))
    gate = StudyGate.fit(s[cal], y[cal], alpha=0.10)
    rate = gate.missed_abnormal_rate(s[test], y[test])
    assert rate <= 0.10 + 0.03, f"missed-abnormal rate {rate:.3f} against a 0.10 budget"
    assert 0.0 < gate.route_small(s[test]).mean() < 1.0, "the gate must save something"


def test_study_gate_refuses_with_too_few_abnormals():
    s, y = synthetic(seed=8, n=1000)
    y = y.copy()
    y[3:] = False
    y[:3, 0] = True                       # 3 abnormal studies in total
    gate = StudyGate.fit(s[:500], y[:500], alpha=0.01)
    assert gate.tau == -np.inf, "with 3 abnormal studies the only safe threshold is 'never route small'"
    assert not gate.route_small(s[500:]).any()


def test_study_gate_rejects_a_clean_calibration_set():
    s, y = synthetic(seed=9, n=500)
    with pytest.raises(ValueError):
        StudyGate.fit(s, np.zeros_like(y, dtype=bool), alpha=0.1)


# ---------------------------------------------------------------------------- layer 3


def test_report_gate_controls_fdr():
    rng = np.random.default_rng(0)
    def make(n):
        g = rng.random(n)
        p = 1 / (1 + np.exp(-6 * (g - 0.4)))
        return g, rng.random(n) < p
    g_cal, ok_cal = make(800)
    g_test, ok_test = make(800)
    gate = ReportGate.fit(g_cal, ok_cal, alpha=0.10)
    assert 0 < gate.certified_rate <= 1
    assert gate.realise_fdr(g_test, ok_test) <= 0.10 + 0.05


def test_report_gate_refuses_uninformative_scores():
    rng = np.random.default_rng(1)
    g, ok = rng.random(600), rng.random(600) < 0.5    # alignment is pure noise
    gate = ReportGate.fit(g, ok, alpha=0.05)
    assert math.isinf(gate.lam) and gate.certified_rate == 0.0


# ---------------------------------------------------------------------------- validity


def test_reward_bands_must_not_be_the_certification_bands():
    s, y = synthetic(seed=10)
    design, cal = slice(0, 1800), slice(1800, 3500)
    b_design = FindingBands.fit(s[design], y[design], alpha=0.1, beta=0.1)
    b_cal = FindingBands.fit(s[cal], y[cal], alpha=0.1, beta=0.1)
    assert_reward_and_certification_split(b_design, b_cal)       # distinct fits: fine
    with pytest.raises(AssertionError):
        assert_reward_and_certification_split(b_design, b_design)


def test_identical_thresholds_are_rejected():
    s, y = synthetic(seed=11)
    cal = slice(0, 3000)
    b = FindingBands.fit(s[cal], y[cal], alpha=0.1, beta=0.1)
    with pytest.raises(AssertionError):
        assert_reward_and_certification_split(b, b)              # same object
    same = FindingBands.fit(s[cal], y[cal], alpha=0.1, beta=0.1)
    with pytest.raises(AssertionError):
        assert_reward_and_certification_split(b, same)           # same thresholds


def test_splits_must_be_disjoint():
    assert_splits_disjoint(np.arange(0, 10), np.arange(10, 20))
    with pytest.raises(AssertionError):
        assert_splits_disjoint(np.arange(0, 10), np.arange(9, 20))


# ---------------------------------------------------------------------------- planning


def test_calibration_plan_flags_the_rare_finding():
    _, y = synthetic(seed=12)
    y = y.copy()
    y[:, -1] = False
    y[:4, -1] = True
    plan = plan_calibration_positive_counts(y, alpha=0.05, eps=0.02, delta=0.1)
    last = y.shape[1] - 1
    assert plan["n_needed_per_finding"] is not None
    assert last in plan["always_defer"] or last in plan["cluster"]
    assert plan["positive_counts"][last] == 4


def test_audit_reports_every_field():
    s, y = synthetic(seed=13)
    cal, test = split(len(s))
    bands = FindingBands.fit(s[cal], y[cal], alpha=0.1, beta=0.1)
    gate = StudyGate.fit(s[cal], y[cal], alpha=0.1)
    report = audit(bands, s[test], y[test], gate)
    for key in ("per_finding_miss", "worst_finding_miss", "union_bound_total", "defer_rate",
                "routed_small_share", "missed_abnormal_rate", "always_defer"):
        assert key in report
    assert 0.0 <= report["defer_rate"] <= 1.0
