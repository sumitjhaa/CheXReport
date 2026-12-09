# The base RL algorithms: the five primary sources, and the two distinctions a reviewer will test

**How this is known.** Each identifier was opened at `arxiv.org/abs/<id>` on 2026-12-08 and the title
matched. What each algorithm *is* comes from its abstract and from the mechanics named there. Where a
number appears it is the abstract's own. **Nothing here is quoted through a survey.**

Rounds 1–4 of the CRRGN log cited these through descendants or through the phrase "round-1 note", which is
not a citation anyone can check. They are now **R24–R28** in `docs/crrgn/papers/PAPER-LOG.md`.

## The five

| ID | Paper | arXiv | What it establishes |
|---|---|---|---|
| R24 | **GRPO / DeepSeekMath** | 2402.03300 | group mean of G sampled rewards as the baseline, no critic, clipped ratio, optional k3-estimated KL; 51.7% on MATH |
| R25 | **RLOO** | 2402.14740 | a leave-one-out REINFORCE baseline over k samples is competitive with PPO at lower cost — the *unbiased* form of the group mean |
| R26 | **REINFORCE++** | 2501.03262 | **global** (batch-level) advantage normalisation; argues prompt-local normalisation is biased and overfits |
| R27 | **VinePPO** | 2410.01679 | Monte-Carlo value estimates by re-sampling from intermediate states; better credit assignment, k× the rollouts |
| R28 | **Kimi k1.5** | 2501.12599 | long-CoT RL with a **length penalty** and a context-length curriculum, critic-free, at scale |

## Two distinctions that decide whether CRRGN's method section survives

**1. GDPO is not what R26 criticises.** R26 object to normalising *samples* within a prompt (local);
GDPO normalises *reward terms* before summing them within a group. Different axis. Write the sentence that
says so, and ablate local vs global sample normalisation once (~20 lines) so the answer is measured rather
than argued. Symptom to check: the advantage mean over a batch should be ≈ 0.

**2. VinePPO is for the agent, not the writer.** Re-sampling continuations to get per-step values costs k×
rollouts. A 300-token report makes that unaffordable; a 3–6-step tool trajectory makes it cheap and gives
the only real answer to "which tool call was wrong". R27 therefore lands on the prescription agent's
training, and nowhere else. This is also the honest answer to why the writer uses sequence-level rewards.

## Where each one appears in the code

- R24 — the trainer's own GRPO (`loss_type` selects the Dr. GRPO / DAPO variant).
- R25 — the R2 ablation arm (group RL vs actor–critic) as a second algorithm, not the default.
- R26 — one flag plus the sentence above.
- R27 — a new `mc_value_from_state(env, state, k)` in the agent's trainer only.
- R28 — cited for the **length penalty**; the long-CoT recipe is deliberately *not* adopted, because Y10
  finds thinking does not help CXR reporting and Y9 finds post-training gains can be non-visual.

## The one-sentence version

Cite GRPO to R24, state that the group baseline is the RLOO estimate's cheap cousin (R25), distinguish
per-term from per-sample normalisation (R26), save VinePPO for the agent (R27), and take only the length
penalty from k1.5 (R28).
