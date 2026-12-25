# DLLR validation and development plan

25 December 2026 · Scope is the DLLR viability suite, including `dllr/` and `tests/`.

**Next milestone — demonstrate that the reasoner needs multiple hops and that the stability loss detects expansion.** The graph and contraction checks below can give false reassurance. Repair them before interpreting another training sweep. Keep Phase 3 open. Its proposed loss change is already present and its effect remains unmeasured on a controlled comparison.

## Evidence at hand

Reproduce from the suite root with the existing environment (PyTorch 2.16.0+cu132, CPU, one thread). The second command currently exits 1.

```bash
OMP_NUM_THREADS=1 .venv/bin/python -B -m diagnostics.baseline
OMP_NUM_THREADS=1 .venv/bin/python -Bu run_all_viability_tests.py --device cpu --seed 42
```

| Check | Observed here | Interpretation |
| --- | --- | --- |
| Phase 0 | PASS. Normal 98.6%, inverted 0%, baseline and patching heads each assigned 100% to their respective expected class. | Reproduces the planted example. A constant report can pass the translator test. |
| Phase 1A | FAIL. ID accuracy 100%, convergence 24.2%, mean halt step 60.9 of 64. Inverted accuracy 98.4%, OOD accuracy 100%, OOD convergence 21.9%. | The gate requires ID convergence above 80%. Investigate the difference from the reported CUDA runs on matched data and weights. |
| Phase 1B | PASS. Gradient cosine 1.000000, relative gradient error 3.82e-7, mean GMRES relative residual 2.55e-6. | Encouraging for this independently trained model. It does not validate the failed 1A checkpoint. |
| Graph probe | On 1,024 graphs requested at 8–14 hops, destination incoming-edge presence alone classified 1,024 correctly. Reachability labels were correct, but 67 stored distances differed from first arrival. | The generator leaks the answer even when the explicit shortcut is inverted. This establishes an available shortcut, not which strategy a trained model used. |
| Contraction probe | For a linear step with rows (0.8, 2) and (0, 0.8) and scalar metric, both loss functions estimated 0.879 versus exact 2.281. Both charged zero penalty at target 0.90. | The shared estimator can miss substantial one-step amplification. This synthetic example does not establish the cause of the 1A failure. |
| SAT probe | Built-in checker accepted 128/128 planted witnesses and 8/128 majority predictions. Z3 is absent. | Generator sanity only. No trained solve rate inferred. |

The [progress report](current_project_progress.txt) records prior CUDA results. No corresponding run manifests or checkpoints were present here. Phases 2–3 and CUDA were not rerun for this review. The [README](README.md) and runner cover only three of six phase scripts. The [design](Engineering_Design_Doc.md) and [tree](project_structure.txt) describe a target package. Keep the flat implementation during validation. Use the script names below because the design groups scale and formal verification under a different phase numbering scheme.

## Ordered work

Each numbered item is a reviewable change. Items 1 and 2 can proceed independently after the baseline is captured. Proposed thresholds below should be fixed before looking at held-out results. Preserve the original gates in a separate historical profile.

### 0. Capture the comparison before changing training

- Extend [the runner](run_all_viability_tests.py) with explicit phase selection and CPU smoke, CUDA regression and full profiles. Run each module in a fresh process or expose structured results consistently, including the scale script which currently only has a CLI entry point for its full sweep.
- Save a manifest and per-phase JSON records under a unique run directory. Include source hash, package versions, hardware, dtype, config, separate training/evaluation/sketch/restart seeds, checkpoint hash, raw counts, timings, pass criteria and failures. Save fixed evaluation batches and initial weights for paired runs. Keep missing dependencies and skipped tests visible.
- Reproduce 1A on seed 42 first. Evaluate the same weights and tensors on both devices before retraining independently. Record residual and step-size histories, cap hits and estimated singular values. Keep results for the old generator under a distinct version.

**Done when** a fresh run can replay the same evaluation, and a failed or missing required phase returns nonzero. Update README commands and dependency records, including a verifier profile with `z3-solver`. Keep CPU unit checks fast enough for every change.

### 1. Remove the graph shortcut and validate depth

[benchmarks.py](dllr/benchmarks.py) always gives a reachable destination a predecessor. The unreachable destination is the first node of a forward chain. Extra edges through off-path nodes can shorten the planted path.

- Construct paired examples using two disjoint directed cycles of equal size. Hold the graph and destination fixed and move the source between cycles. Randomly relabel nodes, shuffle examples and balance labels. Use cycles of at least 21 nodes each for depth 20. Add more varied degree-matched graphs as a second test family. Keep graph size fixed across depth splits and report total latent size separately from the old 512-state benchmark.
- Compute distances independently by BFS after all edits. Stratify positives by measured distance, pair negatives by construction, and randomize the explicit shortcut independently for controls. Reject mislabeled samples. Check destination degree, source degree, edge count and one-step classifiers without the explicit shortcut.
- In [1A](tests/phase1_looped_graph.py), gate inverted and OOD results as well as ID. Train first at 2–6 hops, test 8–14 and 20. Compare fixed horizons, adaptive halting and a source-masked control. Plot accuracy and halt-step distributions by true depth. A model with only local messages should struggle before the source can reach the destination.

**Done when** all distances agree, structural controls score at most 55% on a balanced bank of at least 1,024 cases, and results include each depth band. Proposed model gate is above 90% accuracy and 80% convergence in each band with neutral and inverted shortcuts. If accuracy falls, inspect propagation and horizon length before changing model size. Do not claim adaptive depth without a measured depth response.

### 2. Repair the shared stability estimator and stopping rules

- [core.py](dllr/core.py) and [sat.py](dllr/sat.py) repeatedly apply the transpose of the metric-scaled Jacobian. For a non-normal matrix this can miss the top singular direction. Share one implementation for B = M^(1/2) J M^(-1/2). Alternate normalized B and B-transpose products using JVP and VJP. Detach search directions and differentiate the final norm through the intended parameter group. Restore prior freeze flags even on errors. Distinguish batch mean, p95 and maximum in logs.
- Check against dense SVD on tiny diagonal, non-normal, rank-deficient and nonuniform-metric examples. Require positive loss on the saved probe and within 1% of the exact norm on well-separated fixtures at the chosen iteration budget. Test parameter isolation and finite gradients. Treat sampled estimates and local step ratios as diagnostics, never global contraction proofs.
- Move graph stopping to per-example fp32 RMS as SAT already partly does. Convert old L2 thresholds by dividing by the square root of the reference state size for an equivalent starting point. Evaluate the residual at the returned state. Separate convergence, numerical stagnation and cap hits. Compare bf16 decisions with longer fp32 rollouts before adjusting tolerances.
- Both DEQ paths can apply implicit gradients after exhausting the iteration budget. Record explicit convergence masks and per-example GMRES residuals. Route failed batches to checkpointed BPTT or reject the update and count it. Audit the same checkpoint on converged and deliberately capped inputs. Check gradient magnitude as well as direction.

**Done when** synthetic failures are detected, capped samples cannot silently qualify, and converged fp32 1B comparisons pass cosine >0.98 and GMRES relative residual <1e-3. Repeat 1A with the corrected estimator on both graph versions to isolate the effect of the data change.

### 3. Decide Phase 3 with controlled SAT experiments

[Warmup](dllr/sat.py) already uses `log1p(C * e_k)`. [Phase 3](tests/phase3_sat_deq.py) already applies `log1p(42 * e_fin)` and a phi target of 0.90 with weights 0.15 and 0.25 for warmup and DEQ. The psi target is 0.78. Derive clause count from the batch. Document the phi penalty as an explicit departure from the design's psi-only stability loop.

1. Separate verified witness, unsolved numerical convergence and cap exhaustion per restart. Current CleanHalt combines the first two and reports the selected restart. Log total steps across attempts. Compare one and four starts on identical formulas with a shared first start. Evaluate majority, random restarts and a simple local-search baseline on the same bank, reporting verifier calls and elapsed time.
2. Check every claimed witness independently for promotion. The current optional Z3 check samples at most eight per evaluation group and missing Z3 leaves the gate green. Include intentionally invalid assignments. An unsolved case is unknown. All generated formulas are planted satisfiable.
3. Audit the actual scaled task objective alongside the existing mean-energy audit. Check residual-loss gradients separately because the returned residual bypasses the hooked output. Track task, progress and wall gradient norms before clipping, forward convergence, GMRES tails and exact solve rates at warmup end and after DEQ.
4. Start with seed 42 on a development bank. Cross raw versus scaled energy with phi wall off versus current weights, keeping psi training, initialization, batches and compute fixed. Stop unstable arms. Compare the best stable configuration to warmup continued with BPTT at matched compute. Freeze the choice before evaluating seeds 42, 0 and 1 on independent held-out banks.

**Decision** — retain the current per-seed gates of majority <25%, cosine >0.95, GMRES <1e-3, four-start 12/42 solve >75% and 20/70 solve >50%. Require zero invalid witnesses and report 12/50 and 24/84 separately. Use at least 1,024 formulas per final group and report paired solve-rate differences with confidence intervals and per-seed variation. If the scaled objective fails to improve solves under comparable stability, retire the loss-imbalance explanation. If BPTT wins, keep it as the reference while investigating the DEQ transition.

### 4. Validate the translator before expanding it

- In [gramians.py](dllr/gramians.py), compare reconstructed observability matrices with explicit short-window sums on tiny systems. The recursion normalizes the propagated factor then stacks it with an unscaled fresh readout. Restore their relative scales before QR. Test sketch error across ranks, sign and repeated-singular-value ambiguities, and batch dependence from centering, including a singleton input.
- In [Phase 0](tests/phase0_shortcut_sanity.py) and [2A](tests/phase2_looped_1A_3A.py), mix independently validated shortcut and true-rule reasoners. Hold out target networks. Condition auditors on the actual unpatched prediction, compare with constant and shuffled reports, and assert unchanged reasoner weights and absent translator gradients into the reasoner. The baseline head is explicitly taught a constant class.
- Require both mechanisms to be recognized above 80% separately and positive held-out auditor improvement over shuffled reports with a confidence interval excluding zero. Only then implement the 3C twin-swap audit with an explicit null, exchangeability checks and simulated false-positive controls. Defer language decoding and paraphrasing until this passes.

### 5. Scale and promotion

Run [2B](tests/phase2_scale_stress_test.py) at 2,048, 4,096 and 8,192 states in fp32 and bf16 with batch 8 and sketch rank 64. Require expected gradients to exist, finite factors, convergence reporting and matched fp32 quality checks alongside the existing GMRES limits. Report peak memory per device and latency over repeated trials. This measures component cost. Budget a separate trained end-to-end run before making deployment claims.

Run all six scripts under the frozen three-seed profile. Publish a table of failures as well as passes. Promote reasoner checkpoints using task, witness and stability evidence alone. Keep translator scoring offline with no feedback into the reasoner. Defer deflation, a second formal domain and deployment until measured failure modes justify them.
