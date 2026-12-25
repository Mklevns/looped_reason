"""Arm A stress-regime ladder (pilot). Plan and selection rule: runs/pilots/arm_a_ladder/PLAN.md

  python -B -m diagnostics.phase1a_arm_a_ladder --rung 3 --seed 100 --out runs/pilots/arm_a_ladder
"""
import argparse
import json
from pathlib import Path

import torch

from dllr.core import FactoredLoopedReasoner
from dllr.phase1a_arms import parser as arm_parser, run
from dllr.phase1a_audit_hook import reasoner_fns
from dllr.phase1a_splits import build_phase1a_audit_splits

RUNGS = {"1": (.95, 6, 20, .5), "2": (.99, 6, 20, .5), "3": (.95, 3, 8, .5), "4": (.99, 3, 8, .5),
         "5": (.95, 6, 20, 0.), "6": (.99, 6, 20, 0.), "7": (.95, 3, 8, 0.), "8": (.99, 3, 8, 0.),
         "D1": (1., 6, 20, .5), "D2": (1., 3, 8, .5), "D3": (1., 6, 20, 0.), "D4": (1., 3, 8, 0.)}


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rung", required=True, choices=list(RUNGS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1000)
    a = p.parse_args()
    corr, k_lo, k_hi, alpha = RUNGS[a.rung]
    run_dir = a.out / f"rung{a.rung}_s{a.seed}"
    args = arm_parser().parse_args(
        ["--arm", "a", "--seed", str(a.seed), "--out", str(run_dir), "--tag", "pilot",
         "--corr", str(corr), "--steps", str(a.steps), "--k-lo", str(k_lo), "--k-hi", str(k_hi),
         "--progressive-alpha", str(alpha), "--device", "cpu", "--skip-audit", "--checkpoints", "300"])
    manifest = run(args)
    splits = [s for s in build_phase1a_audit_splits(128, 42, modes=("normal", "neutral", "inverted"))
              if s[0] == "id"]
    rows = []
    for ck in manifest["checkpoints"]:
        if ck["step"] not in (300, a.steps):
            continue
        model = FactoredLoopedReasoner()
        model.load_state_dict(torch.load(run_dir / f"weights_step{ck['step']}.pt", weights_only=True)["weights"])
        model.eval()
        for K in (k_hi, 64):
            rows.append(dict(rung=a.rung, seed=a.seed, corr=corr, k_range=[k_lo, k_hi], progressive_alpha=alpha,
                             step=ck["step"], eval_K=K, weights_sha256=ck["weights_sha256"], tag="pilot",
                             arm="arm_a", **quick_eval(model, K, splits)))
    with (a.out / "ladder_results.jsonl").open("a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    r = [x for x in rows if x["step"] == a.steps and x["eval_K"] == k_hi][0]
    print(f"rung {a.rung} seed {a.seed}: flip={r['flip_rate']:.2f} normal={r['acc_normal']:.2f} "
          f"neutral={r['acc_neutral']:.2f} inverted={r['acc_inverted']:.2f} nonfinite={r['nonfinite_splits']}", flush=True)


if __name__ == "__main__":
    main()
