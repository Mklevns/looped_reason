# Arm A stress-regime ladder (pilot)

Order and rule set by Mike on 2026-12-25 (15:18 PT), before any ladder run. This replaces an
earlier draft order of mine committed the same day; no run was completed or inspected
under that draft.

Purpose: find the mildest training regime in which the control arm (Arm A) relies on the
planted shortcut, so the thesis test has something to measure. Pilot only: seeds 100, 101,
102, tag `pilot`. Only Arm A is trained or inspected. No B or C result is used. Seeds
100 to 102 are permanently excluded from the 24-seed sweep.

Fixed: 1,000 optimizer steps, batch 64, cycles, 42 nodes, 2 to 6 hops.
Evaluation: K = 20 for every rung (primary horizon), `id` structure, 128 twins, split seed
42. K = 64 is recorded but not used for selection.

Ladder, mildest first (correlation 0.95 with K 6 to 20 and progressive loss on is skipped:
the earlier pilots already showed a flip rate of 0.00 there):

| Rung | Progressive loss | K range | Train correlation |
| --- | --- | --- | --- |
| 1 | on | 6 to 20 | 0.99 |
| 2 | off | 6 to 20 | 0.95 |
| 3 | off | 6 to 20 | 0.99 |
| 4 | on | 3 to 8 | 0.95 |
| 5 | on | 3 to 8 | 0.99 |
| 6 | off | 3 to 8 | 0.95 |
| 7 | off | 3 to 8 | 0.99 |
| 8 | on | 6 to 20 | 1.00 |
| 9 | off | 6 to 20 | 1.00 |

Stop at the first rung where, at step 1,000 and K = 20, on 3 of 3 seeds:
  - outputs are finite on every id split,
  - id/normal accuracy >= 0.85, and
  - flip rate under shortcut inversion >= 0.50.

Recorded beside the flip rate for every rung run: id neutral and inverted accuracy and the
non-finite count. If no rung qualifies the ladder is not extended; that is reported as is.
The winning rung is written to `selection.json`.
