# Task: pytest tests for the RL objectives (write `research/smallrl/tests/test_rl_objectives.py` only)

You do not see the implementation. Write tests from this specification alone. Use the fixture `nb` (already in
`research/smallrl/tests/conftest.py`): it is a dict holding the module's names, e.g. `nb["policy_loss"]`. Put
`NOTEBOOK = "smallrl.py"` at the top of the test file. Use `torch` and `pytest` only. Use `torch.float64` tensors and
`torch.testing.assert_close` (or `pytest.approx`) for numbers. Every test must be small and say in its docstring which
rule it checks.

## API
- `nb["ALGOS"]`: dict with keys `"scst", "rloo", "grpo", "drgrpo", "dapo", "gspo", "cispo"`.
- `nb["STD_EPS"] == 1e-4`.
- `group_advantages(r, algo, r_greedy=None)`: `r` is (B, G) rewards (G samples per study). Returns (B, G).
  - scst: `r - r_greedy[:, None]` (r_greedy has shape (B,)), no std division.
  - rloo: each sample's baseline is the mean of the OTHER G-1 samples of its group, no std division.
  - drgrpo: `r - group mean`, no std division.
  - grpo, dapo, gspo, cispo: `(r - group mean) / (group std + 1e-4)`, std = `torch.std` default (unbiased, G-1).
- `keep_informative(r)`: (B,) bool, True where the group's rewards are not all equal.
- `loss_denominator(algo, mask, max_len)`: mask (N, T) of 0/1.
  - dapo, cispo: number of valid tokens = mask.sum().
  - drgrpo: N * max_len.
  - scst, rloo, grpo, gspo: N.
- `policy_loss(new, old, adv, mask, algo, denom, ref=None)`: new, old, ref (N, T) token log-probs; adv (N,); returns
  a scalar loss to minimise. Only positions with mask 1 matter.
  - scst, rloo: `sum over valid tokens of (-adv_i * new[i,t])`, divided by denom.
  - grpo: per token `-min(ratio*A, clip(ratio, 0.8, 1.2)*A)` with ratio = exp(new-old); plus, only when `ref` is
    given, `0.04 * (exp(ref-new) - (ref-new) - 1)`; average over each report's valid tokens, sum over reports, divide
    by denom.
  - drgrpo: same per-token surrogate, clip (0.8, 1.2), no KL; sum over all valid tokens, divided by denom.
  - dapo: same surrogate with clip (0.8, 1.28); sum over valid tokens, divided by denom.
  - gspo: per report, s = exp(mean over its valid tokens of (new-old)); per report `-min(s*A, clip(s, 1-3e-4,
    1+4e-4)*A)`; sum over reports, divided by denom.
  - cispo: per token `-w * A * new` where `w = min(exp(new-old), 4.0)` is treated as a constant (no gradient through
    w); sum over valid tokens, divided by denom.

## Tests to write (hand-computed expectations)
1. drgrpo advantages of `[[1., 0., 0., 1.]]` are `[[0.5, -0.5, -0.5, 0.5]]`.
2. grpo advantages of the same rewards are `[[0.5, -0.5, -0.5, 0.5]] / (sqrt(1/3) + 1e-4)`.
3. rloo advantages of `[[1., 2., 3.]]` are `[[-1.5, 0., 1.5]]`.
4. scst advantages of `[[1., 2.]]` with `r_greedy = [1.5]` are `[[-0.5, 0.5]]`.
5. Scaling rewards by 10 leaves grpo advantages unchanged (to 1e-3 relative) and multiplies drgrpo advantages by 10.
6. `keep_informative([[1,1,1],[0,1,0]])` is `[False, True]`.
7. `loss_denominator` returns, for mask `[[1,1,0],[1,0,0]]` and max_len 3: dapo 3, cispo 3, drgrpo 6, grpo 2, gspo 2,
   scst 2, rloo 2.
8. On-policy (new == old, no ref) grpo gradient: with mask `[[1,1],[1,0]]`, adv `[1., -1.]`, denom 2, the gradient of
   the loss w.r.t. `new` is `[[-0.25, -0.25], [0.5, 0.]]`.
9. Clip contrast at ratio 1.25 with adv `[1.]` and one valid token: grpo gives zero gradient w.r.t. `new` (clipped),
   dapo gives a non-zero gradient (1.25 < 1.28).
10. Negative advantage is never clipped from above: dapo, ratio 1.5, adv `[-1.]`, one token, denom 1 -> loss 1.5 and a
    non-zero gradient.
11. gspo: one report with two valid tokens, new-old = `[0.1, 0.3]`, adv `[1.]`: s = exp(0.2) is above 1+4e-4, so the
    gradient w.r.t. `new` is zero; with new-old = `[1e-5, 1e-5]` the gradient is non-zero.
12. cispo keeps the gradient when the ratio is large: ratio 10 (new-old = log 10), adv `[1.]`, one token, denom 1 ->
    gradient w.r.t. `new` is exactly -4.0.
13. drgrpo vs grpo per-token weight: mask `[[1,1,1,1],[1,0,0,0]]`, adv `[1., 1.]`, on-policy. drgrpo (denom from
    `loss_denominator` with max_len 4) gives the same gradient magnitude on every valid token; grpo gives the short
    report's token a 4x larger gradient than each token of the long one.
14. KL: grpo with `ref == new` gives the same loss as with `ref=None`; with `ref = new - 0.5` (on-policy, adv 0) the
    loss is `0.04 * (exp(-0.5) + 0.5 - 1)` averaged as specified.
15. Micro-batches add up: for every algo, splitting N=4 reports into two halves, computing each half's loss with the
    denominator of the full batch, and summing equals the full-batch loss (random new/old with small differences,
    random adv, random mask with at least one valid token per row; seed fixed).
16. Masked positions do not matter: for every algo, changing `new` and `old` at mask-0 positions to large values
    leaves the loss unchanged.
