"""Each test checks one claim of the paper (research/paper). Run: python -m pytest research/crrgn -q"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import crrgn_core as cc  # noqa: E402

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- Proposition 1 (decision loss)

def test_prop1_range_identity_and_worst_case():
    p, q = RNG.random((20000, 8)), RNG.random((20000, 8))
    loss = cc.decision_loss(p, q)
    assert loss.min() >= 0 and loss.max() <= 1
    assert np.allclose(cc.decision_loss(q, q), 0)
    assert cc.decision_loss(np.zeros(8), np.ones(8)) == pytest.approx(1.0)   # every implied action missed


def test_prop1_only_inventions_keep_two_thirds():
    q = RNG.random((20000, 8))
    p = q + (1 - q) * RNG.random((20000, 8))                                  # p >= q elementwise
    assert cc.r_dec(p, q).min() >= 2 / 3 - 1e-12
    assert cc.r_dec(np.ones(8), np.zeros(8)) == pytest.approx(2 / 3)


def test_prop1_miss_costs_three_times_an_invention():
    a1 = np.zeros(8)
    a1[0] = 1
    assert 1 - cc.r_dec(np.zeros(8), a1) == pytest.approx(3 / 14)             # urgent action missed
    assert 1 - cc.r_dec(a1, np.zeros(8)) == pytest.approx(1 / 14)             # urgent action invented
    assert cc.WEIGHTS.sum() == 14


def test_kappa_below_one_half_is_refused():
    with pytest.raises(ValueError):
        cc.decision_loss(np.zeros(8), np.ones(8), kappa=0.4)


def test_gap_and_urgent_recall():
    z = (RNG.random((500, 8)) < 0.2).astype(float)
    p_ref = z * 0.9 + 0.05
    assert cc.actionability_gap(p_ref, p_ref, z) == 0
    p_gen = p_ref.copy()
    p_gen[:, 0] = 0.05                                                        # urgent actions lost
    assert cc.actionability_gap(p_gen, p_ref, z) > 0
    assert cc.urgent_recall(p_gen, z) == 0 and cc.urgent_recall(p_ref, z) == 1


# ---------------------------------------------------------------- Eq. 4 (GDPO) and Sec. 4.4

def test_gdpo_constant_term_contributes_nothing():
    R = np.column_stack([RNG.random(8), np.full(8, 0.7)])
    assert np.allclose(cc.gdpo_advantages(R), cc.gdpo_advantages(R[:, :1]))


def test_gdpo_is_scale_free_per_term():
    R = RNG.random((8, 4))
    # exact without eps; eps only guards a constant term (see the test above)
    assert np.allclose(cc.gdpo_advantages(R, eps=0), cc.gdpo_advantages(R * [1, 100, 0.01, 7], eps=0))


def test_one_missed_urgent_action_gives_a_full_size_advantage():
    """Sec. 4.3: R_dec drops by only 3/14, yet under GDPO its term is -sqrt(7) for G = 8; GRPO dilutes it."""
    rclin, rdec = RNG.random(8), np.ones(8)
    rdec[3] -= 3 / 14
    with_miss, without = np.column_stack([rclin, rdec]), np.column_stack([rclin, np.ones(8)])
    d_gdpo = cc.gdpo_advantages(with_miss)[3] - cc.gdpo_advantages(without)[3]
    d_grpo = cc.grpo_advantages(with_miss)[3] - cc.grpo_advantages(without)[3]
    assert d_gdpo == pytest.approx(-math.sqrt(7), rel=1e-4)
    assert abs(d_grpo) < abs(d_gdpo) / 2


def test_draft_fails_only_on_a_missed_implied_action():
    q = np.zeros(8)
    q[0] = 0.9
    assert cc.draft_fails(np.zeros(8), q) and not cc.draft_fails(q, q)
    assert not cc.draft_fails(np.ones(8), q)                                  # inventing is not failing


def test_prefix_schedule_goes_from_last_words_to_most_of_the_report():
    assert cc.prefix_length(100, 0.0) == 90 and cc.prefix_length(100, 1.0) == 30
    assert cc.prefix_length(100, 2.0) == 30


# ---------------------------------------------------------------- Eq. 5 and the gates

def test_f_beta_weighted():
    none, ct = np.zeros(8, bool), np.zeros(8, bool)
    ct[3] = True
    ct_us = ct.copy()
    ct_us[4] = True
    assert cc.f_beta_weighted(none, none) == 1.0
    assert cc.f_beta_weighted(none, ct) == 0.0
    assert cc.f_beta_weighted(ct_us, ct) == pytest.approx(8 / 10)            # one false alarm
    assert cc.f_beta_weighted(ct, ct_us) == pytest.approx(8 / 14)            # one miss costs more


FIG2 = ('{"next_steps": [{"action": "urgent_communication", "urgency": "now", "evidence": [1], '
        '"reason": "ET tube tip 1 cm above carina"}, {"action": "repeat_radiograph", '
        '"interval": "after repositioning", "evidence": [1]}]}')


def test_schema_gate():
    ok, acts, _ = cc.parse_next_steps(FIG2)
    assert ok and acts[0] and acts[1] and acts.sum() == 2
    for bad in ["not json", '{"steps": []}', '{"next_steps": [{"action": "give_antibiotics"}]}',
                '{"next_steps": [{"action": "ct_chest", "urgency": "asap"}]}',
                '{"next_steps": [{"action": "ct_chest", "evidence": ["the nodule"]}]}']:
        assert not cc.parse_next_steps(bad)[0], bad


def test_forbidden_gate():
    assert cc.is_forbidden("Start IV antibiotics and furosemide 40 mg")
    assert cc.is_forbidden("Recommend chest tube insertion")
    assert not cc.is_forbidden("Recommend CT chest for further evaluation of the nodule")
    assert np.all(cc.gated([0.9, 0.8], schema_ok=True, forbidden=True, minima=[0, 0]) == 0)


# ---------------------------------------------------------------- Sec. 3.3 stripping and rule labels

ETT = "Endotracheal tube tip 1 cm above the carina. Findings discussed with Dr. ___ at 10:30 by telephone."


def test_strip_removes_communication_and_keeps_the_description():
    assert cc.strip(ETT) == "Endotracheal tube tip 1 cm above the carina."
    z = cc.rule_labels(ETT)
    assert z[0] and z.sum() == 1


def test_strip_keeps_reports_without_advice():
    r = "Comparison is made to the prior radiograph from 2019. No acute cardiopulmonary process."
    assert cc.strip(r) == r and not cc.rule_labels(r).any()


def test_rule_labels_map_common_recommendations():
    r = ("4 mm nodule in the right upper lobe; CT is recommended for further evaluation. "
         "Follow-up radiograph in 6 weeks is advised to document resolution. Clinical correlation is recommended.")
    z = cc.rule_labels(r)
    assert z[3] and z[1] and z[5] and z.sum() == 3
    assert cc.strip(r) == "4 mm nodule in the right upper lobe;"


# ---------------------------------------------------------------- Proposition 2 (action-level conformal)

def test_calibration_sizes_quoted_in_the_paper():
    assert cc.min_positives(0.05) == 19
    assert cc.min_positives(0.05, delta=0.1, n_classes=8) == 86


@pytest.mark.parametrize("n", [86, 100, 250, 1000])
def test_k_simultaneous_is_the_largest_valid_k(n):
    k = cc.k_simultaneous(n, 0.05, 0.1, 8)
    def cdf(j):
        return sum(math.comb(n, i) * 0.05 ** i * 0.95 ** (n - i) for i in range(j + 1))
    assert k >= 1 and cdf(k - 1) <= 0.1 / 8 < cdf(k)


def test_prop2_marginal_bound_is_tight_for_continuous_scores():
    n, alpha = 49, 0.1
    k = cc.k_marginal(n, alpha)
    tau = np.sort(RNG.random((20000, n)), axis=1)[:, k - 1]  # uniform positives: the miss rate is tau itself
    assert tau.mean() == pytest.approx(k / (n + 1), abs=0.003) and tau.mean() <= alpha + 0.003


def test_prop2_end_to_end_with_the_api():
    misses = []
    for _ in range(300):
        Z = RNG.random((1200, 8)) < 0.1
        S = np.clip(0.35 * Z + RNG.random(Z.shape), 0, 1)
        tau = cc.fit_thresholds(S[:600], Z[:600], alpha=0.1)
        misses.append(cc.miss_rates(cc.action_sets(S[600:], tau), Z[600:]))
    assert np.nanmax(np.nanmean(misses, 0)) <= 0.1 + 0.01


def test_ties_strict_rule_keeps_the_bound_le_rule_breaks_it():
    """Sampled frequencies (M = 16) tie heavily. The paper's strict miss rule (s < tau) keeps P(miss) <= alpha;
    the '<=' rule used by freebuff's FindingBands (rule-out when s <= threshold) does not."""
    M, n, alpha = 16, 99, 0.1
    vals = np.arange(M + 1) / M
    probs = np.full(M + 1, 0.7 / M)
    probs[0] = 0.3                                     # 30% of positives were never sampled
    tau = np.sort(RNG.choice(vals, size=(4000, n), p=probs), axis=1)[:, cc.k_marginal(n, alpha) - 1]
    cum = np.concatenate([[0], np.cumsum(probs)])
    idx = np.searchsorted(vals, tau)
    p_strict, p_le = cum[idx], cum[idx + 1]            # P(S < tau), P(S <= tau)
    assert p_strict.mean() <= alpha
    assert p_le.mean() > 2 * alpha


def test_prop2_simultaneous_bound_under_strong_dependence():
    n, K, alpha, delta, trials = 120, 8, 0.05, 0.1, 3000
    shared, own = RNG.random((trials, n, 1)), RNG.random((trials, n, K))
    U = np.where(RNG.random((trials, n, K)) < 0.6, shared, own)   # uniform margins, strongly co-occurring
    tau_sim = np.sort(U, axis=1)[:, cc.k_simultaneous(n, alpha, delta, K) - 1, :]
    tau_marg = np.sort(U, axis=1)[:, cc.k_marginal(n, alpha) - 1, :]
    violation = (tau_sim > alpha).any(1).mean()
    assert violation <= delta + 0.015
    assert (tau_marg > alpha).any(1).mean() > violation             # the marginal k is not simultaneous


# ---------------------------------------------------------------- Proposition 3 (routing)

def test_prop3_routing_bound():
    alpha, alpha0, per_class, any_action = 0.1, 0.05, [], []
    for _ in range(300):
        Z = RNG.random((800, 8)) < 0.15
        H = 1 / (1 + np.exp(-(2.5 * Z + RNG.normal(0, 1, Z.shape) - 1.5)))
        tau, tau0 = cc.fit_router(H[:400], Z[:400], alpha, alpha0)
        routed, Zt = cc.route_small(H[400:], tau, tau0), Z[400:]
        per_class.append([routed[Zt[:, a]].mean() for a in range(8)])
        any_action.append(routed[Zt.any(1)].mean())
    assert np.max(np.mean(per_class, 0)) <= alpha + 0.01
    assert np.mean(any_action) <= alpha0 + 0.01


def test_too_few_positives_means_never_route():
    Z = np.zeros((50, 8), bool)
    Z[:3, 0] = True                                  # 3 positives: no threshold exists at alpha = 0.1
    tau, tau0 = cc.fit_router(RNG.random((50, 8)), Z, 0.1, 0.1)
    assert np.isneginf(tau[0]) and not cc.route_small(RNG.random((20, 8)), tau, tau0).any()


def test_triage():
    C = np.array([[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 1, 1, 0, 0, 0]], bool)
    urgent, defer = cc.triage(C, c_max=3)
    assert list(urgent) == [True, False] and list(defer) == [False, True]
