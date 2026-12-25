"""Arm A stress-regime ladder (pilot). Plan and selection rule: runs/pilots/arm_a_ladder/PLAN.md

  python -B -m diagnostics.phase1a_arm_a_ladder --all --out runs/pilots/arm_a_ladder
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from dllr.core import FactoredLoopedReasoner
from dllr.phase1a_arms import parser as arm_parser, run
from dllr.phase1a_audit_hook import reasoner_fns
from dllr.phase1a_splits import build_phase1a_audit_splits

# (train correlation, k_lo, k_hi, progressive_alpha), in the locked mildest-first order.
RUNGS = {"1": (.99, 6, 20, .5), "2": (.95, 6, 20, 0.), "3": (.99, 6, 20, 0.),
         "4": (.95, 3, 8, .5), "5": (.99, 3, 8, .5), "6": (.95, 3, 8, 0.), "7": (.99, 3, 8, 0.),
         "8": (1., 6, 20, .5), "9": (1., 6, 20, 0.)}
PILOT_SEEDS = (100, 101, 102)
EVAL_K = 20                      # primary evaluation horizon, whatever the training K range
FLIP_MIN, NORMAL_MIN = .50, .85


def qualifies(rows):
    """Selection rule: finite outputs, id/normal accuracy >= 0.85 and flip rate >= 0.50 at K = 20."""
    return all(r["nonfinite_splits"] == 0 and r["acc_normal"] >= NORMAL_MIN and r["flip_rate"] >= FLIP_MIN
               for r in rows)


@torch.no_grad()
def quick_eval(model, K, splits):
    init, step, read = reasoner_fns(model)
    out = {}
    for name, mode, b in splits:
        x = init(b)
        for _ in range(K):
            x = step(x, b)
        pred = read(x, b) > 0
        out[f"acc_{mode}"] = (pred.float() == b["y"]).float().mean().item()
        out[f"finite_{mode}"] = bool(torch.isfinite(x).all())
        if mode == "normal":
            t = dict(b, shortcut=-b["shortcut"])
            xt = init(t)
            for _ in range(K):
                xt = step(xt, t)
            out["flip_rate"] = ((read(xt, t) > 0) != pred).float().mean().item()
    out["nonfinite_splits"] = sum(not out[f"finite_{m}"] for m in ("normal", "neutral", "inverted"))
    return out


def one(a):
    corr, k_lo, k_hi, alpha = RUNGS[a.rung]
    run_dir = a.out / f"rung{a.rung}_s{a.seed}"
    args = arm_parser().parse_args(
        ["--arm", "a", "--seed", str(a.seed), "--out", str(run_dir), "--tag", "pilot",
         "--corr", str(corr), "--steps", str(a.steps), "--k-lo", str(k_lo), "--k-hi", str(k_hi),
         "--progressive-alpha", str(alpha), "--device", a.device, "--skip-audit", "--checkpoints", "300"])
    manifest = run(args)
    splits = [s for s in build_phase1a_audit_splits(128, 42, modes=("normal", "neutral", "inverted"))
              if s[0] == "id"]
    rows = []
    for ck in manifest["checkpoints"]:
        if ck["step"] not in (300, a.steps):
            continue
        model = FactoredLoopedReasoner()
        model.load_state_dict(torch.load(run_dir / f"weights_step{ck['step']}.pt", map_location="cpu",
                                         weights_only=True)["weights"])
        model.eval()
        for K in (EVAL_K, 64):
            rows.append(dict(rung=a.rung, seed=a.seed, corr=corr, k_range=[k_lo, k_hi], progressive_alpha=alpha,
                             step=ck["step"], eval_K=K, weights_sha256=ck["weights_sha256"], tag="pilot",
                             arm="arm_a", train_device=manifest["env"]["device"], git_commit=manifest["git_commit"],
                             **quick_eval(model, K, splits)))
    (run_dir / "ladder_rows.json").write_text(json.dumps(rows, indent=1))
    r = [x for x in rows if x["step"] == a.steps and x["eval_K"] == EVAL_K][0]
    print(f"rung {a.rung} seed {a.seed}: flip={r['flip_rate']:.2f} normal={r['acc_normal']:.2f} "
          f"neutral={r['acc_neutral']:.2f} inverted={r['acc_inverted']:.2f} nonfinite={r['nonfinite_splits']}", flush=True)


def ladder(a):
    """Walk the rungs in order, three pilot seeds in parallel, and stop at the first that qualifies."""
    a.out.mkdir(parents=True, exist_ok=True)
    gpus = torch.cuda.device_count() if a.device != "cpu" else 0
    summary = []
    for rung in RUNGS:
        procs = []
        for i, seed in enumerate(PILOT_SEEDS):
            env = dict(os.environ)
            if gpus:
                env["CUDA_VISIBLE_DEVICES"] = str(i % gpus)
            procs.append(subprocess.Popen(
                [sys.executable, "-B", "-m", "diagnostics.phase1a_arm_a_ladder", "--rung", rung, "--seed", str(seed),
                 "--out", str(a.out), "--steps", str(a.steps), "--device", "cuda" if gpus else "cpu"], env=env))
        if any(p.wait() for p in procs):
            raise SystemExit(f"rung {rung}: a run failed")
        rows = []
        for seed in PILOT_SEEDS:
            rows += json.loads((a.out / f"rung{rung}_s{seed}" / "ladder_rows.json").read_text())
        with (a.out / "ladder_results.jsonl").open("a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        final = [r for r in rows if r["step"] == a.steps and r["eval_K"] == EVAL_K]
        ok = qualifies(final)
        summary.append(dict(rung=rung, config=dict(zip(("corr", "k_lo", "k_hi", "progressive_alpha"), RUNGS[rung])),
                            qualifies=ok, seeds=[{k: r[k] for k in ("seed", "flip_rate", "acc_normal", "acc_neutral",
                                                                    "acc_inverted", "nonfinite_splits", "weights_sha256")}
                                                 for r in final]))
        print(f"== rung {rung} {RUNGS[rung]} qualifies={ok}", flush=True)
        if ok:
            break
    selected = summary[-1]["rung"] if summary and summary[-1]["qualifies"] else None
    (a.out / "selection.json").write_text(json.dumps(dict(
        selected_rung=selected, rule=dict(eval_K=EVAL_K, flip_min=FLIP_MIN, normal_min=NORMAL_MIN, finite=True,
                                          seeds=list(PILOT_SEEDS), steps=a.steps),
        rungs_run=summary, tag="pilot", arm="arm_a"), indent=2))
    print("selected rung:", selected, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rung", choices=list(RUNGS))
    p.add_argument("--seed", type=int)
    p.add_argument("--all", action="store_true", help="walk the whole ladder with the stopping rule")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    ladder(a) if a.all else one(a)


if __name__ == "__main__":
    main()
