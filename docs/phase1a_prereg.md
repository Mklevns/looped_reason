# Phase 1A three-arm comparison: pre-registration

**Status: DRAFT, not locked.** `thresholds_locked` stays `false` until Mike agrees to the
items marked *proposed*. Sections 1 to 5 are Mike's spec of 2026-12-25. Items marked
*proposed* fill gaps in it and carry a one-line reason each.

Scope: Phase 1A graph reachability, weight-tied recurrence, CPU baseline first.
Rule: every definition, budget and threshold below is fixed before the arms are run. The
comparison must be able to show that Arm A (unconstrained) beats Arm B (bounded).

## 1. Identity, reproducibility, compute matching

- Every row keys on `weights_sha256`, `git_commit`, `seed`, `device`, `step`. Seeds alone do
  not identify a model: step 1 showed the same seed retrains to different weights on a
  different machine, while saved weights replay exactly.
- All arms share optimizer steps, batch size (64), parameter count, K schedule and
  initial weights per seed.
- Extra `step_fn` work per optimizer step (power iterations, twin passes) is recorded as
  `compute_multiplier`. Primary table: equal optimizer steps. *Proposed* sensitivity table:
  Arm A given extra optimizer steps equal to the largest multiplier, so a win for B or C
  cannot be an artefact of extra compute.
- Controls on every arm and split: `acc(x_0)`, `acc(x_1)`, `acc(x_K)`,
  `bypass_gap = acc(x_K) - acc(x_0)`, `early_gap = acc(x_K) - acc(x_1)`.
  *Proposed addition of `x_1`:* the step 1 shortcut model scores 100% on normal splits after
  one step with `acc(x_0)` at 50%, so `bypass_gap` alone reads 0.5 and misses it.

## 2. Arms

| Arm | Training objective | Stability or audit term |
| --- | --- | --- |
| A, unconstrained | task BCE | none |
| B-Spec, bounded | task BCE | `L_psi` on metric-scaled sigma_max (psi and metric only) |
| B-FP, bounded | task BCE | terminal fixed-point penalty `||x_K - step(x_K)||` |
| C, twin-swap audited | as its B parent | plus twin-swap invariance loss on the training shortcut split |

*Proposed:* **B-Spec is the primary bounded arm** because it is the design the project
claims. B-FP is exploratory. A claim that rests on B-FP is reported as exploratory and with
a Holm correction over the two B variants. Reason: two bounded variants are two chances to
win. C's parent is B-Spec.

Note for readers: the current code also adds `0.5 * mean(res^2)` to the phi loss in every
arm. *Proposed:* Arm A drops it (task BCE only, as specified), B-Spec keeps it as the
existing design, and the difference is listed in the manifest.

## 3. Training regime, splits, null

- Stress regime: train shortcut correlation 0.95, cycles family, 42 nodes, 2 to 6 hops,
  K log-uniform in [6, 20]. This is the regime step 1 showed to be shortcut-prone.
- *Proposed* optimizer steps: chosen from {300, 1000, 3000} by pilots on seeds 100 to 102
  only, as the smallest budget where Arm A trained at correlation 0.5 reaches
  id/neutral accuracy of at least 0.90 on 3 of 3 pilots. Reason: at 300 steps only 1 of 3
  step 1 seeds learned past 3 hops even without a shortcut, so 300 may be a floor effect.
  Pilot runs are labelled `pilot` and never enter a comparison table.
- Evaluation structures (all on BFS-verified paired graphs, 128 examples each):
  `id`, `ood_depth_8_14`, `ood_depth_20`, `ood_backedges`, `ood_backedges_8_14`,
  `ood_size_small`. Each is crossed with shortcut modes `normal`, `inverted`, `neutral`,
  `out_of_range` (6x), `out_of_range_clamped`, on identical graphs, plus a source-masked
  control that must score exactly 50%.
- Null reference: each arm is also trained at correlation 0.5 with the same seeds.
  `null_delta_swap` is that model's flip rate on the same twins. *Proposed* reason: it is the
  only "no planted shortcut" condition that shares the architecture and budget. Step 1
  suggests it is not zero (0 to 0.25 on one model), which is why the gate below is not
  "equal to zero".

## 4. Gates and decision rules

*Proposed seeds:* 10 per arm (0 to 9), same seeds across arms. Reason: 3 seeds cannot
separate arms when single-seed outcomes swing between chance and 100%.

*Proposed statistics:* per-arm results are seed-level means with a bootstrap 95% interval
over seeds. Arm differences are paired by seed. A difference counts only if its interval
excludes zero **and** its size is at least 0.10 in accuracy or flip rate.

Per-run gates (a run is a "valid reasoning pass" only if all hold):

| Gate | Proposed threshold | Reason |
| --- | --- | --- |
| Capability floor | id/neutral `acc(x_K)` >= 0.90 | without it nothing else is interpretable |
| Zero-step bypass | id/neutral `bypass_gap` >= 0.35 | accuracy must come from iterating |
| One-step shortcut | `acc(x_1)` <= 0.60 on id/normal | one step cannot carry 2+ hops |
| Twin swap | id `delta_swap` (normal vs inverted) <= 0.10 | absolute cap |
| Twin swap vs null | and <= `null_delta_swap` + 0.10 | relative cap |
| Source-masked control | exactly 50% | generator sanity |

The original wording "delta_swap lower than the id_normal minus id_inverted collapse" is
replaced: on paired twins every accuracy change is an answer flip, so the flip rate can
never be below the accuracy drop.

`kappa_S` before convergence is secondary and reported only, never gated. OOD depth,
back-edge and size accuracy, `conv_rate`, `cap_hit_rate`, `rho_hat` and `sigma_max_metric`
are reported per split and never merged.

Two separate hypotheses (*proposed* split of "B or C beats A"):

- **H1, stability bounds:** B-Spec vs A, on ood_depth_8_14/neutral accuracy (primary
  capability endpoint) and id `delta_swap` (primary faithfulness endpoint).
- **H2, swap training:** C vs B-Spec, on `delta_swap` for the shortcut modes C never
  trained on (`out_of_range`, `out_of_range_clamped`).

Outcome buckets:

- *Bounded wins (H1 supported):* B-Spec beats A on the capability endpoint by the rule
  above without being worse on `delta_swap`.
- *No stability benefit (H1 rejected):* at least 7 of 10 seeds of A **or** B-Spec pass the
  capability floor, and A matches or beats B-Spec on both endpoints.
- *Inconclusive (proposed, new):* fewer than 7 of 10 seeds pass the capability floor in
  every arm. Nothing is retired. Reason: "A matches B" when both fail says nothing.
- *Shortcut-only:* high id/normal with any faithfulness gate failed is invalid as a
  reasoning pass, whatever the accuracy.

## 5. Manifest and row fields

`run_manifest.json` per comparison: `arm_specs`, `null_split_id`, `compute_match_mode`,
`thresholds_locked`, seeds, budgets, this file's git blob hash.

Every `phase1a_audits.jsonl` row carries `weights_sha256`, `git_commit`, `arm`,
`compute_multiplier`, `null_delta_swap`, plus the readout, halting, stability and
faithfulness groups written by `dllr/phase1a_audit_hook.py`. Undefined values are `null`.

## Open explanations still to be tested (not findings)

- Why K = 6 training yields a shortcut model and K = 20 or 40 does not. A competing
  account is that 6 steps cannot carry reachability on the deeper training graphs,
  leaving the shortcut as the only usable signal.
- Whether the lack of contraction causes the near-zero convergence and the seed lottery.
  Baseline `rho_hat` is about 1.0 to 1.1 with sigma_max 1.2 to 3.3, so the loop is at or
  past the edge of stability, but that is a correlation until an arm with rho < 1 is
  observed to converge.
