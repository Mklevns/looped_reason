"""Audit one saved Phase 1A checkpoint with Phase1AAuditHook.

  python -B -m diagnostics.phase1a_audit_checkpoint runs/paired/graph.pt \
      --arm arm_b_structural --run-id baseline_paired --out runs/audit_step1/phase1a_audits.jsonl
"""
import argparse
import subprocess
from pathlib import Path

import torch

from dllr.core import FactoredLoopedReasoner
from dllr.phase1a_audit_hook import Phase1AAuditHook, reasoner_fns, weights_sha256
from dllr.phase1a_splits import build_phase1a_audit_splits, make_twin_swap_fn, source_masked


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--arm", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--k-max", type=int, default=64)
    args = p.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = FactoredLoopedReasoner()
    model.load_state_dict(saved["weights"])
    model.to(args.device).eval()
    config = saved.get("config", {})
    splits = build_phase1a_audit_splits(args.batch, args.split_seed, args.device)
    splits += [(name + "/source_masked", mode, source_masked(b)) for name, mode, b in splits
               if mode == "neutral"]
    hook = Phase1AAuditHook(args.out, args.run_id, args.arm, config.get("seed", -1))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    extra = dict(weights_sha256=weights_sha256(model), git_commit=commit, compute_multiplier=None,
                 null_delta_swap=None, torch=torch.__version__,
                 split_seed=args.split_seed, train_config=config,
                 checkpoint=str(args.checkpoint))
    recs = hook.log_checkpoint(config.get("steps", -1), splits, *reasoner_fns(model),
                               twin_fn=make_twin_swap_fn("invert"), metric_diag=model.metric_diag(),
                               k_max=args.k_max, extra=extra)
    for r in recs:
        f, s, h, rd = r["faithfulness"], r["stability"], r["halting"], r["readout"]
        ds = "  n/a" if f["delta_swap"] is None else f"{f['delta_swap']:.3f}"
        print(f"{r['split']:34} {r['shortcut_mode']:21} x0={rd['acc_x0']:.3f} x1={rd['acc_x1']:.3f} xK={rd['acc_xK']:.3f} "
              f"swap={ds} conv={h['conv_rate']:.2f} sigma={s['sigma_max_metric']:.2f} rho={s['rho_hat']:.2f} "
              f"kappa={[None if k is None else round(k, 3) for k in f['kappa_s_steps']]}")


if __name__ == "__main__":
    main()
