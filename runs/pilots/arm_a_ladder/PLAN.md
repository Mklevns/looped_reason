# Arm A stress-regime ladder (pilot, written before any ladder run)

Purpose: find the mildest training regime in which the control arm (Arm A) relies on the
planted shortcut, so that the thesis test has something to measure. Pilot only: seeds 100,
101, 102, tag `pilot`. Only Arm A is trained or inspected. No B or C result is used.

Fixed: 1,000 optimizer steps, batch 64, cycles, 42 nodes, 2 to 6 hops, CPU.
Evaluation horizon for a rung: K = top of that rung's training K range (in-range), on the
`id` structure, 128 twins, split seed 42. K = 64 is recorded as well but not used.

Ladder order, mildest change first:

| Rung | Train correlation | K range | Progressive loss |
| --- | --- | --- | --- |
| 1 | 0.95 | 6 to 20 | on |
| 2 | 0.99 | 6 to 20 | on |
| 3 | 0.95 | 3 to 8 | on |
| 4 | 0.99 | 3 to 8 | on |
| 5 | 0.95 | 6 to 20 | off |
| 6 | 0.99 | 6 to 20 | off |
| 7 | 0.95 | 3 to 8 | off |
| 8 | 0.99 | 3 to 8 | off |
| D1 to D4 | 1.0 | both | both | diagnostic only |

Selection rule: the first rung in this order where, at step 1,000, on 3 of 3 seeds:
  - the state is finite on every id split,
  - id/normal accuracy >= 0.90 (Arm A is functioning, not broken), and
  - flip rate under shortcut inversion on id >= 0.50.
Recorded next to the flip rate for every rung: id neutral and inverted accuracy and the
non-finite count, so a broken Arm A is not mistaken for one that takes the shortcut.

Correlation 1.0 leaves the shortcut indistinguishable from the rule in training, so the D
rungs are diagnostic and are selected only if no rung 1 to 8 qualifies. If nothing
qualifies, the ladder is not extended; that outcome is reported as is.
