# Phase 1A three-arm comparison: pre-registration

**Status: DRAFT, not locked.** `thresholds_locked` stays `false` until Mike says the whole
spec is locked. Items marked **decided** are Mike's decisions of 2026-12-25. Items marked
*proposed* still need his agreement and are collected in "Open items" at the end.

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
- *Proposed* weights, to be confirmed from pilots only: `fp_weight = 1.0`,
  `swap_weight = 1.0`, `progressive_alpha = 0.5`.
- Citation notes from the literature check (not yet confirmed by Mike): the residual
  penalty follows Viakhirev 2026 only; B-Spec is a Jacobian penalty, closer to Yang 2026
  and Bai 2021 than to Bear 2024, which normalises weights.

## 4. Training regime, splits, twins

- Stress regime (decided): train shortcut correlation 0.95. The 0.5 run of each arm and
  seed is the null reference and a sanity check, never part of the thesis test.
- Training data: cycles family, 42 nodes, 2 to 6 hops, K log-uniform in [6, 20].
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
- *Proposed* step budget: see "Open items".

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

For each training seed s, on the same held-out twins at x_K:

    d_s       = delta_swap(A_s) - delta_swap(B_s)
    d_s_gated = d_s             if B_s is valid
              = min(0, d_s)     otherwise

    E_S = prod_s (1 + lambda_s * (d_s_gated - tau)),   tau = 0,  alpha = 0.05

Stop and declare support at the first S <= `S_max = 24` with E_S >= 20. Seeds are never
dropped. Co-primary condition: mean `acc_xK` of B over all run seeds >= 0.75 on both
id/neutral and id/inverted.

Always reported with it: every d_s, the mean, and an exact paired sign-flip permutation
p-value. That p-value is valid only at the fixed count S_max, not at an early stop, and is
labelled accordingly.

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

## Open items (proposed, need Mike's agreement before locking)

1. **Betting rules.** Fixed in advance, so trivially predictable:
   thesis `lambda_s = 0.75`; cap tests at half the maximum bet,
   `l_inv = 0.5 / (1 - delta_0)` and `l_viol = 0.5 / delta_0`.
   Reason: these are the bets the power calculations in this thread were run at, and a
   fixed bet cannot be tuned after seeing data.
2. **Refutation rule.** Missing E >= 20 by 24 seeds is inconclusive, not a refutation.
   Proposed second test in the opposite direction: H0 "mean d_s_gated >= 0.20", with
   `E = prod (1 + 1.0 * (0.20 - d_s_gated))`, refuted at E >= 20. With no reduction at all
   it crosses at 17 seeds. 0.20 is the smallest reduction that the 24-seed budget can
   distinguish from zero. Running both tests at 0.05 each is stated as such.
3. **Step budget.** Chosen from pilots on seeds 100 to 102 only, as the smallest budget in
   {300, 1000, 2000} at which the validity floor in section 5 is reachable at all. The
   floor itself is not changed after any arm result is seen. If no budget reaches it, the
   training regime (not the floor) is revisited under a new draft.
4. **Twin unit.** Positives and negatives share a graph, so the e-process unit is one
   example per generated graph, alternating class, and stopping is checked at unit
   boundaries only.
5. **Weights** `fp_weight`, `swap_weight`, `progressive_alpha` (section 3).
6. **Compute sensitivity table** (section 2).
7. **Outcome when every arm fails the floor:** inconclusive, nothing retired.

## Pilot observations that block locking (seeds 100 to 102, CPU, labelled pilot)

Records: `runs/pilots/`. Three seeds, so these are indications, not results.

- With the shared base stack (progressive loss), **Arm A already ignores the shortcut** at a
  20-step evaluation horizon: id normal / neutral / inverted = 1.00 / 1.00 / 1.00, flip
  rate 0.00, depth 8 to 14 neutral = 1.00, on 3 of 3 seeds. If this holds, d_s is about 0
  on every seed and the thesis test has no room to move: it would come out "refuted" for a
  reason that has nothing to do with stability bounds.
- At a 64-step horizon Arm A breaks down on most checkpoints (accuracy 0.50 everywhere,
  often non-finite states), while B-FP stays at 1.00 / 1.00 / 1.00 with flip rate 0.00.
  A broken-down Arm A has a flip rate of 0, so it looks invariant.
- B-FP is weaker than Arm A on depth 8 to 14 at 20 steps (0.50 to 0.68 against 1.00).
- No arm converges under the RMS halting rule (rho_hat about 0.99 to 1.0 for B-FP).

Consequences, all *proposed*:

8. **Evaluation horizon.** "x_K" needs a fixed K. Proposed: K = 20 (top of the training
   range) is primary, K = 64 is reported separately as horizon extrapolation.
9. **Symmetric validity.** A seed where Arm A is non-finite or at chance on id/neutral
   contributes d_s = 0 to the support test, and is counted and reported.
10. **A stress regime in which the control actually takes the shortcut.** The thesis is
    untestable unless Arm A relies on the shortcut. Proposed: pilot Arm A only, on seeds
    100 to 102, over a small fixed ladder (correlation 0.95 / 0.99 / 1.0, K range [6, 20] /
    [3, 8], progressive loss on / off for all arms) and pick the mildest setting where Arm
    A's flip rate at K = 20 is at least 0.50 on 3 of 3 seeds. No B or C result is looked at
    while choosing.

## Explanations still to be tested (not findings)

- Why K = 6 training yields a shortcut model and K = 20 or 40 does not. A competing
  account is that 6 steps cannot carry reachability on the deeper training graphs, leaving
  the shortcut as the only usable signal.
- Whether the lack of contraction causes the near-zero convergence and the seed lottery.
  Baseline `rho_hat` is about 1.0 to 1.1 with sigma_max 1.2 to 3.3, so the loop is at the
  edge of stability, but that is a correlation until an arm with rho < 1 is seen to converge.
