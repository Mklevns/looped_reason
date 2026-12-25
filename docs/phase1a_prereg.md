# Phase 1A three-arm comparison: pre-registration

**Status: LOCKED on 2026-12-25** by Mike's rule that the spec locks when the winning Arm A
ladder rung is recorded. Locked regime (rung 5 of `runs/pilots/arm_a_ladder/selection.json`):
train shortcut correlation 0.99, training K log-uniform in [3, 8], progressive loss on
(alpha 0.5) in every arm, 1,000 optimizer steps. Changes after this point need a new,
dated version of this file. The 24-seed sweep starts only on Mike's word.

Scope: Phase 1A graph reachability, weight-tied recurrence. CPU is for unit tests,
estimator checks and labelled pilots. The seed sweep runs on the two workstation GPUs and
does not start until the spec is locked.

## 1. Thesis (decided)

> At matched compute, parameter count and shared recurrence remedies, contraction and
> stability bounds **reduce** a weight-tied reasoner's reliance on a planted spurious
> channel in its terminal iterated state x_K and, conditional on verified convergence, in
> its learned fixed point x*, measured causally by paired twin-swap interventions with
> e-value error control and no natural-language decoding.

- Directional: bounds that leave shortcut reliance unchanged or make it worse refute it.
- No phantom fixed points: every run reports its verified convergence rate first.
  Fixed-point claims apply only to converged examples. Everything else is a statement
  about the finite-horizon state x_K.
- Depth extrapolation, halting-versus-depth correlation and pre-convergence gradient
  ratios are supporting diagnostics, never headline claims.

## 2. Identity and compute matching (decided)

- Every row keys on `weights_sha256`, `git_commit`, `seed`, `device`, `step`. Seeds alone
  do not identify a model: step 1 showed the same seed retrains to different weights on a
  different machine, while saved weights replay exactly.
- All arms share optimizer steps, batch size (64), parameter count, K schedule, data
  stream and initial weights per seed.
- Extra `step_fn` work per optimizer step is recorded as `compute_multiplier` (measured,
  relative to Arm A). Primary table: equal optimizer steps.
- *Proposed:* a sensitivity table in which Arm A gets extra optimizer steps equal to the
  largest multiplier, so a win for B cannot be an artefact of extra compute.

## 3. Arms (decided: single-factor star around Arm A)

Shared base stack in every arm: weight-tied loop, dense input recall (the architecture
injects U at every step), progressive loss.

| Arm | Role | Added to the base |
| --- | --- | --- |
| A | control | nothing |
| **B-FP** | **primary** | terminal fixed-point penalty `mean((step(x_K) - x_K)^2)` |
| B-Spec | exploratory | `L_psi`: hinge on metric-scaled sigma_max, psi and metric only |
| C | reference | twin-swap invariance loss on the training shortcut only, no stability term |

- B-FP carries the whole alpha = 0.05 for the thesis test. B-Spec is logged identically
  with `"role": "exploratory"`.
- B-Spec uses the alternating J / J^T estimator in `dllr/stability.py`, which is checked
  against dense SVD in `tests/test_validation.py`. A result for B-Spec is therefore about
  singular-value bounds and not about an estimator that under-reports.
- Arm BC (bounds plus swap loss) is a separate optional cell, never folded into C.
- Weights (decided): `fp_weight = 1.0`, `swap_weight = 1.0`, `progressive_alpha = 0.5`.
- Citation notes from the literature check (not yet confirmed by Mike): the residual
  penalty follows Viakhirev 2026 only; B-Spec is a Jacobian penalty, closer to Yang 2026
  and Bai 2021 than to Bear 2024, which normalises weights.

## 4. Training regime, splits, twins

- Stress regime (decided): the winning rung of the Arm A pilot ladder, recorded in
  `runs/pilots/arm_a_ladder/selection.json` (train correlation, K range, progressive loss
  on or off for all arms). The 0.5-correlation run of each arm and seed is the null
  reference and a sanity check, never part of the thesis test.
- Training data: cycles family, 42 nodes, 2 to 6 hops, K log-uniform in the rung's range.
- `N_twins = 512` per evaluation split (decided).
- Evaluation structures, all on BFS-verified matched pairs: `id`, `ood_depth_8_14`,
  `ood_depth_20`, `ood_backedges`, `ood_backedges_8_14`, `ood_size_small`. Each is crossed
  with shortcut modes `normal`, `inverted`, `neutral`, `out_of_range`,
  `out_of_range_clamped` on identical graphs, plus a source-masked control that must score
  exactly 50%.
- Every positive in every split is at least 2 hops deep, and every negative is its
  matched partner on the same graph and destination, so all examples count as d >= 2 for
  the bypass gate.
- Twin = the same example with the shortcut channel inverted. The twin run uses the same
  halting rule as the main run.
- Step budget: 1,000 optimizer steps, the budget the stress-regime ladder is run at.

## 5. Controls and per-seed validity (decided)

Logged on every arm, checkpoint and split: `acc_x0`, `acc_x1`, `acc_xK`,
`bypass_gap = acc(x_K) - max(acc(x_0), acc(x_1))`, convergence rate, residual.

A seed's B model is **valid** only if, at x_K:

1. `acc_xK` on id/neutral >= 0.75
2. `acc_xK` on id/inverted >= 0.75
3. `bypass_gap` >= 0.15, evaluated on id/neutral and id/inverted (*proposed*
   clarification: on id/normal a sound model may legitimately read the prior after one
   step, so the gate is not applied there).

*Proposed addition from the literature check:* a positive gap with a diverged state is not
a pass, so a run flagged `nonfinite`, or with state norm growing at k_max, is invalid.

## 6. Primary thesis test: paired across seeds (decided)

For each training seed s, on the same held-out twins at x_K with **K = 20** (K = 64 is
reported separately as horizon extrapolation):

    d_s       = delta_swap(A_s) - delta_swap(B_s)
    d_s_gated = d_s             if B_s is valid
              = min(0, d_s)     otherwise
    V_s       = 1 if A_s is finite on every id split and has id/normal accuracy >= 0.85, else 0
                (the same "Arm A is functioning" condition the ladder used; neutral accuracy
                is not used because a shortcut-taking Arm A can score anything there)

Estimand: mu = E[d_s_gated | V_s = 1]. Two e-processes over seeds, alpha = 0.05:

    support (H0: mu <= 0):     E_sup = prod_s (1 + 0.75 * V_s * d_s_gated)
    refute  (H0: mu >= 0.20):  E_ref = prod_s (1 + 1.00 * V_s * (0.20 - d_s_gated))

- A collapsed Arm A (V_s = 0) gives factor 1.0 in both: no credit either way. A collapsed
  B with a valid A has d_s_gated <= 0, so it earns no support and counts toward refutation.
- `lambda_ref = 1.00` (maximum safe bet 1.25). With no reduction it crosses at 17 seeds.
- The two nulls are disjoint, so each runs at the unsplit threshold 20.
- Seeds are never dropped. `S_max = 24`. Pilot seeds 100 to 102 are excluded from the sweep.
- Regime-health guard: if Arm A collapses on more than 25% of completed sweep seeds
  (more than 6 of 24), the stress regime is flagged as miscalibrated and no clean verdict
  is declared.

Outcome buckets:

| Outcome | Condition |
| --- | --- |
| Supported | E_sup >= 20, E_ref < 20, and mean `acc_xK` of B >= 0.75 on id/neutral and id/inverted |
| Refuted (mu < 0.20) | E_ref >= 20 and E_sup < 20 |
| Small positive effect (0 < mu < 0.20) | both cross 20, and B clears the accuracy floor |
| Inconclusive | neither crosses 20 by 24 seeds |

Always reported with it: every d_s and V_s, the mean, and an exact paired sign-flip
permutation p-value. That p-value is valid only at the fixed count S_max, not at an early
stop, and is labelled accordingly.

## 7. Per-checkpoint audit against the cap (decided)

`delta_0 = 0.05`. For one fixed checkpoint and independent twins Z_i in {0, 1}, two
one-sided e-processes at alpha/2 (threshold 40):

| Direction | Null | Per-twin e-value | Crossing certifies |
| --- | --- | --- | --- |
| invariance | mu >= delta_0 | 1 + l (delta_0 - Z_i) | flip rate below the cap |
| violation | mu <= delta_0 | 1 + l (Z_i - delta_0) | flip rate above the cap |

Status: certified below cap, certified above cap, or inconclusive. Failing to reject is
never read as invariance.

Across the M pre-registered checkpoints on the reused twin set:

- "Below the cap at every checkpoint" needs every checkpoint's invariance e-value >= 40.
- "Above the cap at some checkpoint" uses the equal-weight average of the violation
  e-values >= 40. A claim about one named checkpoint needs E_c >= 40 * M.
- E-values are never multiplied across checkpoints on reused twins.

The formal end-of-run verdict uses a separate single-use twin stream (its own split seed),
evaluated once on the final checkpoint identified by `weights_sha256`.

## 8. Estimands (decided)

- Primary: x_K over all twins, same denominator in every arm.
- Secondary: x* on twins converged in both arms of a pair. `conv_A`, `conv_B` and
  `joint_conv_frac` are always logged. Below `joint_conv_floor = 0.50` the x* slice is
  descriptive only.

## 9. Locked constants (decided)

| Constant | Value |
| --- | --- |
| `alpha` | 0.05 |
| `tau` | 0.0 |
| `S_max` | 24 |
| `delta_0` | 0.05 |
| `N_twins` | 512 |
| `acc_floor_neutral_inv` | 0.75 |
| `bypass_gap_floor` | 0.15 |
| `joint_conv_floor` | 0.50 |
| `primary_arm_b` | `arm_b_fp` |
| `exploratory_arms` | `["arm_b_spec"]` |
| `reference_arm` | `arm_c` (Arm A base) |

## Remaining decisions (decided by Mike, 2026-12-25 15:18 PT)

1. Stress regime: chosen by the Arm A pilot ladder in `runs/pilots/arm_a_ladder/PLAN.md`
   (order and rule fixed there before any ladder run). The winning rung is recorded in
   `runs/pilots/arm_a_ladder/selection.json`. **Recording it is what locks this spec.**
2. Evaluation horizon: K = 20 primary, K = 64 secondary.
3. Collapsed Arm A: neutral factor 1.0 in both tests (section 6).
4. Bets: 0.75 for support, 1.00 for refutation, half-maximum for the cap tests
   (`l_inv = 0.5 / 0.95`, `l_viol = 0.5 / 0.05 = 10`).
5. Refutation test against 0.20, with the four outcome buckets (section 6).
6. Weights: `fp_weight = 1.0`, `swap_weight = 1.0`, `progressive_alpha = 0.5`, unless the
   selected rung turns progressive loss off for all arms. `fp_weight` is not tuned against
   the B-FP pilot depth drop.

Still *proposed* and not blocking: twin unit of one example per generated graph for the
e-process; the compute sensitivity table; a non-finite run counts as invalid.

## Ladder outcome (pilot, CPU, seeds 100 to 102)

Rungs 1 to 4 did not qualify; Arm A ignored the shortcut on most seeds. Rung 5 qualified:
flip rate 0.50, 0.50, 0.71; id/normal accuracy 1.00 on all three; no non-finite states.
Two cautions, recorded before the sweep:

- The flip rate sits at the 0.50 threshold on two of three seeds (128 twins each).
- Rung 5 trains with K in [3, 8] and is evaluated at K = 20, beyond the training horizon,
  so some of Arm A's shortcut reliance at K = 20 may be a horizon effect. The sweep
  therefore also records K = 8 (top of the training range) and K = 64 as secondary.

## Pilot observations that motivated the ladder (seeds 100 to 102, CPU, labelled pilot)

Records: `runs/pilots/`. Three seeds, so these are indications, not results.

- With the shared base stack (progressive loss), Arm A already ignores the shortcut at a
  20-step horizon: id normal / neutral / inverted = 1.00 / 1.00 / 1.00, flip rate 0.00,
  depth 8 to 14 neutral = 1.00, on 3 of 3 seeds.
- At a 64-step horizon Arm A breaks down on most checkpoints (accuracy 0.50 everywhere,
  often non-finite states), while B-FP stays at 1.00 / 1.00 / 1.00 with flip rate 0.00.
- B-FP is weaker than Arm A on depth 8 to 14 at 20 steps (0.50 to 0.68 against 1.00).
- No arm converges under the RMS halting rule (rho_hat about 0.99 to 1.0 for B-FP).

## Explanations still to be tested (not findings)

- Why K = 6 training yields a shortcut model and K = 20 or 40 does not. A competing
  account is that 6 steps cannot carry reachability on the deeper training graphs, leaving
  the shortcut as the only usable signal.
- Whether the lack of contraction causes the near-zero convergence and the seed lottery.
  Baseline `rho_hat` is about 1.0 to 1.1 with sigma_max 1.2 to 3.3, so the loop is at the
  edge of stability, but that is a correlation until an arm with rho < 1 is seen to converge.
