# Addendum to the Phase 1A pre-registration, 2026-12-25

Requested by Mike on 2026-12-25 (15:48 PT). `docs/phase1a_prereg.md` was locked at commit
d6dae16 and is not edited by this addendum. Nothing here changes an arm, a threshold, a
test or the locked regime. This file was written before any sweep seed (0 to 23) was run.
Pilot runs of Arm A and Arm B-FP on seeds 100 to 102 already existed and are described in
the locked spec.

## 1. CUDA replay of rung 5 before the sweep (pilot, Arm A only, seeds 100 to 102)

Rule approved by Mike (15:44 PT): 3 of 3 seeds with flip rate >= 0.35 at 8 steps and
>= 0.50 at 20 steps, id/normal accuracy >= 0.85 at 20 steps and finite outputs; otherwise
advance to rung 6, then rung 7, and pause for review if none qualifies.

Outcome, as reported from the run on the workstation (two RTX 5060 Ti, code at commit
f5deee2). The raw records are on the workstation in `gpu_replay_arm_a/replay_rung5.json`
and are not in this repository, so the table below is a transcription.

| Seed | Flip, 8 steps | Flip, 20 steps | Unreachable flipped | Reachable flipped | id/normal acc |
| --- | --- | --- | --- | --- | --- |
| 100 | 0.50 | 0.50 | 1.00 | 0.00 | 1.00 |
| 101 | 0.50 | 0.50 | 1.00 | 0.00 | 1.00 |
| 102 | 0.91 | 0.91 | 1.00 | 0.83 | 1.00 |

Rung 5 qualifies and stands; rungs 6 and 7 were not run.

Cautions recorded before the sweep:

- Seeds 100 and 101 meet the 20-step threshold with no margin (64 of 128 twins).
- On those seeds the flipping is one-class: every unreachable example flips and no
  reachable one does, which reads as "path found OR shortcut says reachable". Arm A's flip
  rate is therefore likely to sit near 0.50, which bounds the A minus B difference near 0.5.
- At 64 steps seed 101 gives a constant answer (accuracy 0.50, flip 0).
- The same seeds trained to different weights on CPU and on CUDA (CPU flip rates at 20
  steps were 0.50, 0.50, 0.71).

## 2. Descriptive fields added at Mike's request (15:44 PT)

`flip_rate_pos` and `flip_rate_neg` (flip rate among reachable and unreachable examples)
are logged in every audit row and in the sweep summary. They are descriptive secondary
fields and do not enter any e-process or gate.

## 3. How the sweep driver implements the locked spec (commit b8903c8)

- Seeds enter the support and refutation products in ascending seed order over contiguous
  prefixes only, never in finish order.
- Every seed and arm is audited at K = 20 (primary), K = 8 and K = 64. Only K = 20 enters
  the tests.
- The thesis flip rate is `delta_swap` on the `id` structure, normal versus inverted
  shortcut, at the final checkpoint.
- One extra single-use `id` twin set (split seed + 7919) is evaluated once on the final
  checkpoint for the per-model cap verdict.
