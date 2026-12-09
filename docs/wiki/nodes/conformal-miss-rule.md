# Conformal miss rule: why "miss" must be strict (s < τ) when scores tie (2026-12-08)

**The rule in the paper (Prop. 2).** τ_a is the k-th smallest calibration-positive score, with k = ⌊(n+1)α⌋ (marginal) or the largest k with BinomCDF(k−1; n, α) ≤ δ/K (simultaneous). An action is kept when s_a ≥ τ_a, and a miss is s_a < τ_a.

**Why strict.** With continuous scores, `<` and `≤` agree. With tied scores they do not. Sampled frequencies tie heavily: with M = 16 adapter samples a score can take only 17 values. If 30% of positives score 0, then τ is 0, and the `≤` rule rules out all of them: a miss rate of about 0.3 at α = 0.1.

**Freebuff's `FindingBands` (`docs/crrgn/code/conformal_decision.py`) uses the `≤` rule** (rule-out when s ≤ s_(k)), so it inherits this flaw on sampled or discretised scores. The CRRGN code uses the strict rule.

**How checked (2026-12-08):**
- `research/crrgn/test_crrgn_core.py::test_ties_strict_rule_keeps_the_bound_le_rule_breaks_it` computes the exact miss probability under both rules over 4,000 calibration draws: strict ≤ α, `≤` above 2α.
- The 19 and 86 minimum positives (α = 0.05, δ = 0.1, K = 8) are asserted by `test_calibration_sizes_quoted_in_the_paper`.
- Prop. 2(ii) holds under strongly co-occurring classes in `test_prop2_simultaneous_bound_under_strong_dependence`, where the marginal k fails.

Related: [[decision-aware-thesis]], [[paper-draft]].
