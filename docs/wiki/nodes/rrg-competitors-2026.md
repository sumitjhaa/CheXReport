# Direct competitors, 2026: who does what CRRGN does, and what each one takes away

**How this is known.** Every one of the ten arXiv identifiers was opened at `arxiv.org/abs/<id>` on
2026-12-08 and its title matched before the note was written; the method summaries come from those
abstracts. **No number in this note came from a table** — the entries marked *abstract-only* have had
nothing extracted, and the one number quoted (Y1's 0.516) is the abstract's own.

Full entries with fields, caveats and use: `docs/crrgn/papers/PAPER-LOG.md` under **Round 5 → Y**. Code
consequences: `docs/crrgn/CRRGN-METHODS-AND-PLAN.md` §19.

## The ten, and the claim each one puts at risk

| ID | arXiv | Short name | What it does | What it takes away |
|---|---|---|---|---|
| Y1 | 2603.04022 | **DiTPO** | diagnostic-diversity sampling + per-token diagnostic weighting; MIMIC **F1 0.516 on 20% of RL samples** | the data-efficiency claim; CRRGN must cite it in the Q-rung |
| Y2 | 2604.13598 | **ESC-RL** | GEAR reward (TP grounding / FN recovery / FP suppression) + LLM-made preference data (SPL) | the novelty of a clinical reward; leaves CRRGN the firewall + GDPO |
| Y3 | 2603.16876 | **MARL-Rad** | region agents + global integrator, trained on-policy; improves laterality consistency | the "one writer" assumption; gives CRRGN a cheap metric instead |
| Y4 | 2512.16145 | **MRG-R1** | report-level clinical reward, semantic RL | the R3 rung's claim to be new |
| Y5 | 2504.18453 | **BoxMed-RL** | CoT supervision + spatially verifiable (box) RL; frozen model + adapter | R1b's novelty; makes grounding a reward, not a head |
| Y6 | 2611.29783 | **regional distillation** | GRPO fixes wording, not vision; selective regional visual distillation + SGRA | the *mechanism* of every RL gain CRRGN reports |
| Y7 | 2603.29492 | **ConRad** | GRPO with a log-scoring-rule reward → calibrated verbalized confidence, report- and sentence-level | "first to calibrate"; CRRGN keeps per-finding validity only |
| Y8 | 2609.06419 | **DualRead** | freeze the GRPO actor, read confidence from internal states; introduces **CCG-AUC** | nothing — it *supplies* two things CRRGN should adopt |
| Y9 | 2609.31450 | **controlled audit** | 3B audit: SFT +1.10 pp accuracy but visual-benefit −2.40 pp, image sensitivity −5.60 pp; canonical ≠ generated token path | the assumption that a better score means better seeing |
| Y10 | 2512.10691 | **RadVLM + GRPO** | SFT then GRPO for reports *and* grounding; thinking does not help | nothing — it is the feasibility precedent and the thinking-off citation |

## The three that changed the design

1. **Y6 + Y9 (representation control).** Both say the gain can be language. So region-level abnormality
   recognition is measured before and after RL on `D_test`, and image sensitivity / visual-benefit is
   reported. Mandatory, cheap, and it converts the strongest objection into a result.
2. **Y7 + Y8 (confidence claim).** Rewrite the §6 claim as *per-finding, per-study validity*, not *first to
   calibrate*; report ConRad-style sentence confidence inside the bands; add CCG-AUC, which needs only cached
   token swaps.
3. **Y1 + Y2 (reward and efficiency).** Adopt GEAR's three-way reward shape and diagnostic-diversity
   sampling; keep the firewall and GDPO normalisation as the residual contribution.

## What to read first if only one PDF is available

Y9. It is the smallest experiment with the largest consequence: one 3B model, one benchmark, and it shows
the metric CRRGN was going to use (accuracy after post-training) can rise while image-conditioned behaviour
falls.
