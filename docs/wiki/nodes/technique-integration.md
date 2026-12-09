# Technique integration: what CRRGN adopts, adapts, defers or rejects, and the test for each

**How this is known.** The decisions are mine, made on 2026-12-08 against the abstracts and methods in
`docs/crrgn/papers/PAPER-LOG.md` (round 5) and the design in `docs/crrgn/MEMO.md`. The code locations were read
from `docs/crrgn/code/conformal_decision.py` (function names below are real). **Nothing here has been trained
or run**: these are integration judgements, not measured results.

Full matrix with stage, LOC and checks: `docs/crrgn/CRRGN-METHODS-AND-PLAN.md` §19. Code lift/write/skip
comparison: §21.

## Adopt (13)

| Technique | From | Lands in |
|---|---|---|
| Diagnostic-diversity sampling | Y1 | the RL data loop: pick studies by 14-label coverage |
| GEAR three-way evidence reward | Y2 | `reward.py`: TP grounding / FN recovery / FP suppression replaces the single asymmetric term |
| Report-level clinical reward as the baseline | Y4 | the R3 comparison row |
| Laterality consistency metric | Y3 | evaluation: catches a left/right swap no current metric sees |
| Sentence-level verbalized confidence | Y7 | an output channel; fitted after the writer is frozen |
| **CCG-AUC** | Y8 | evaluation: do scores fall when a real-image swap flips a correct report? |
| **Freeze the actor before fitting anything** | Y8 | an assert next to `assert_reward_and_certification_split` |
| **Representation control** (region AUC pre/post RL) | Y6 | evaluation, mandatory, reported whether or not it moves |
| **Image sensitivity / visual benefit** | Y9 | evaluation, mandatory |
| **Generation-path scoring assert** | Y9 | reward and evaluation: the scored ids must be the generated ids |
| RLOO as the second algorithm | R25 | the R2 arm |
| VinePPO re-sampling | R27 | the prescription agent's trainer only |
| Ten classical baseline rows | Z1–Z10 | Table 1, with protocol labels |

## Adapt (4)

| Technique | From | Shape |
|---|---|---|
| Diagnostic-token weighting in the loss | Y1 | one arm of R6; CRRGN's Findings/Impression split is a better weight than F1 alone |
| Box-verifiable reward | Y5 | one arm of R1b; SFT grounding stays the main path |
| Joint report + grounding GRPO | Y10 | reuse R1b, measure grounding rather than reward it |
| Global vs local advantage normalisation | R26 | one ablation, one paragraph distinguishing it from GDPO |

## Defer (1)

**Regional distillation + SGRA** (Y6). Needs a teacher. Only worth it if the representation control shows RL
moves nothing — and then it is the cheapest fix, not a redesign.

## Reject (2)

- **SPL / LLM-synthesised preferences** (Y2): un-audited self-generated preference data is exactly the
  reward-hacking vector the design forbids.
- **Region-agent decomposition** (Y3): 500+ lines and a second training regime for a citation; take the
  metric, not the architecture.

## The three that are not optional

**#representation control, #image sensitivity, #generation-path assert.** Under 60 lines together. They
answer the two strongest 2026 objections — *your gain is language, not vision* (Y6, Y9) and *you scored a
path the model did not generate* (Y9) — and without them a reviewer supplies the objection and the paper has
no answer.

## What this does to the claims

- **Not** "first to calibrate" (Y7). **Is** per-finding and worst-finding validity, with a split discipline.
- **Not** "a novel clinical reward" (Y2, Y4). **Is** the firewall plus GDPO normalisation.
- **Not** "RL improves perception". **Is** a measured statement about where the gain came from.
- The conformal module's construction is untouched: `FindingBands.fit/classify`, `StudyGate.route_small`,
  `ReportGate.fit/certify/realise_fdr` and `assert_reward_and_certification_split` all stay as they are, and
  every round-5 addition is **evaluation-side** (a new `code/audit_metrics.py`, not a change to the module).
