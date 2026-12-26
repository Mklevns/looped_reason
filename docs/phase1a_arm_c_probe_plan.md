# Arm C probe: tests and pass criteria (exploratory), 2026-12-25

Asked for by Mike after sweep v1: establish whether Arm C's shortcut resistance reflects
graph reasoning, and investigate its long-horizon instability, before any arm combines the
twin-swap loss with stability regularisation.

Status: exploratory. The sweep seeds have been seen. Written and committed before the probe
was run on any sweep checkpoint. No training; saved final weights only. The locked spec and
its gates are not changed. Script: `diagnostics/phase1a_arm_c_probe.py`.
Arms probed: C, with A (including its seeds with flip rate 0.00) and B-FP as comparisons.

## Part 1. Does the answer follow reachability?

The update passes messages one hop forward per step, so with a neutral shortcut the
destination cannot know about a source d hops away in fewer than d steps.

1a. Edge edits on training-distribution graphs (cycles, 42 nodes, 2 to 6 hops), every label
re-checked by BFS, shortcut set from the new label in normal, neutral and inverted modes:
- `cut_path`: remove one edge on the only path (reachable becomes unreachable).
- `join`: add one edge from the source's cycle to the destination's (unreachable becomes
  reachable at 2 to 6 hops). Gives one node in-degree 2, which training never showed.
- `keep_cut`, `keep_add`: remove or add an edge that leaves reachability unchanged.

Criterion, per seed at 20 steps: accuracy >= 0.90 on `cut_path` and on `join` in all three
shortcut modes, accuracy >= 0.90 on both keep edits, and the same answer as the unedited
graph on >= 0.95 of keep edits. `join` is reported separately because it is off-distribution.

1b. Depth against step count, neutral shortcut, depths 2, 3, 4, 5, 6, 8, 10, 14, 20:
- For K < d accuracy must be at chance (0.40 to 0.60). Anything higher means a leak in the
  task or readout, not reasoning.
- For d <= 6 and d <= K <= 20 accuracy >= 0.95 counts as solving within the horizon.
- Depths 8 to 20 are reported as extrapolation, with no criterion.
- Masked-source control at 20 steps must be at chance.

A seed "follows reachability" if it meets 1a (without `join`) and 1b. The headline is the
count of seeds out of 24 for each arm.

## Part 2. Long-horizon instability

Per seed, on the id split (normal and neutral), steps 0 to 64, in float32 and float64:
state RMS (median and maximum over examples), step size, share of non-finite examples,
accuracy, and flip rate among pairs where both outputs are finite.

Reported per seed: first step with a non-finite state; first step after 8 where the largest
state is 10 times its size at step 8; accuracy at 8, 20 and just before the first
non-finite step; median step-size ratio over steps 40 to 64.

Readings fixed in advance:
- Non-finite outputs are never counted as correct or as invariant.
- If float64 turns non-finite at about the same step, or its states grow geometrically
  (step ratio > 1), the update is expanding. If float64 stays bounded where float32 does
  not, it is numerical overflow or precision.
- "Correct and settled before breaking" means accuracy at 20 steps >= 0.95 and the first
  10x growth comes after step 20.
- The swap loss "adds to" instability if C's first non-finite step is earlier than A's on
  the same seed in clearly more than half of the seeds where either breaks.

## Follow-up added after the first probe run (2026-12-25, exploratory)

The first run showed every arm failing `cut_path` while Arm C passed the depth test with no
leak. Cutting a cycle edge creates a node with no incoming edge, which training never
showed, and the plan had not flagged that. One follow-up separates the two readings, with
the reading fixed before running it (`diagnostics/phase1a_arm_c_cut_followup.py`):

- `cut_neg`: unreachable examples, cut one edge 1 to 6 hops upstream of the destination
  inside the destination's own cycle, which holds no source. Still unreachable.
- `cut_pos`: reachable examples, cut the path edge 1 to depth hops upstream.

If accuracy on `cut_neg` is within 0.10 of `cut_pos` and both are low, the wrong "reachable"
answers come from the headless chain itself, and `cut_path` cannot speak to reachability.
If `cut_neg` is >= 0.90 while `cut_pos` stays low, the model ignores a broken path and does
not follow reachability.
