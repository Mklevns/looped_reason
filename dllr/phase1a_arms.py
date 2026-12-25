"""Phase 1A three-arm training harness (see docs/phase1a_prereg.md).

  python -B -m dllr.phase1a_arms --arm b_spec --seed 100 --corr 0.95 --steps 300 \
      --out runs/pilot_b_spec_s100 --tag pilot

Arms
  a       task BCE only; every parameter trained on it. No stability or audit term.
  b_spec  existing DLLR loop: phi on BCE + 0.5*mean(res^2); psi and metric on the
          metric-scaled sigma_max hinge only.
  b_fp    BCE + fp_weight * mean((step(x_K) - x_K)^2) on every parameter; no sigma hinge.
  c       arm a plus a bounded twin-swap invariance loss on the training batch (no
          stability term), so every arm differs from arm a by exactly one factor.

All arms share one base stack: dense input recall (U is injected at every step by the
architecture), a progressive loss, initial weights per seed, batch size, K schedule and
data stream. Only the stability or audit term differs.
Writes weights at each checkpoint, phase1a_audits.jsonl and run_manifest.json.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dllr.benchmarks import make_graph_batch
from dllr.core import FactoredLoopedReasoner
from dllr.phase1a_audit_hook import Phase1AAuditHook, reasoner_fns, weights_sha256
from dllr.phase1a_splits import SHORTCUT_MODES, build_phase1a_audit_splits, make_twin_swap_fn, source_masked
from dllr.stability import contraction

ARMS = ("a", "b_spec", "b_fp", "c")
POWER_ITERS = 10


def arm_specs(args) -> dict:
    return {
        "a": "BCE only, all parameters",
        "b_spec": f"phi: BCE + 0.5*mean(res^2); psi+metric: hinge(sigma_max - {args.rho})^2, "
                  f"{POWER_ITERS} alternating power iterations",
        "b_fp": f"BCE + {args.fp_weight}*mean((step(x_K)-x_K)^2), all parameters",
        "c": f"a + {args.swap_weight}*mean((sigmoid(l)-sigmoid(l_twin))^2), twin = shortcut inverted",
    }


def git_commit() -> str | None:
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent)
    return out.stdout.strip() or None


def audit(model, hook, step, splits, args, extra):
    model.eval()
    out = []
    for k in args.k_max:        # first horizon is primary; its records are returned first
        out += hook.log_checkpoint(step, splits, *reasoner_fns(model),
                                   twin_fn=make_twin_swap_fn("invert"), metric_diag=model.metric_diag(),
                                   k_max=k, extra=dict(extra, eval_K=k, eval_K_primary=k == args.k_max[0]))
    model.train()
    return out


def run(args) -> dict:
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model = FactoredLoopedReasoner().to(device)
    init_hash = weights_sha256(model)
    rng = torch.Generator().manual_seed(args.seed + 1)
    probe = torch.Generator(device=device).manual_seed(args.seed + 3)
    phi = [*model.enc.parameters(), *model.R_phi.parameters(), *model.head.parameters()]
    psi = [*model.P_psi.parameters(), model.log_metric]
    opt_phi = torch.optim.Adam(phi, lr=3e-3)
    opt_psi = torch.optim.Adam(psi, lr=2e-3)

    splits = build_phase1a_audit_splits(args.eval_batch, args.split_seed, device, modes=tuple(args.modes))
    splits += [(n + "/source_masked", m, source_masked(b)) for n, m, b in splits if m == "neutral"]
    hook = Phase1AAuditHook(args.out / "phase1a_audits.jsonl", args.out.name, "arm_" + args.arm, args.seed)
    checkpoints = sorted({max(1, round(args.steps * f)) for f in (1 / 6, 1 / 3, 2 / 3, 1)}
                         | {s for s in args.checkpoints if s <= args.steps})
    commit = git_commit()
    role = {"a": "control", "b_fp": "primary", "b_spec": "exploratory", "c": "reference"}[args.arm]
    manifest = dict(
        run_id=args.out.name, tag=args.tag, arm="arm_" + args.arm, role=role,
        primary_arm_b="arm_b_fp", exploratory_arms=["arm_b_spec"], reference_arm="arm_c",
        constants=dict(alpha=.05, tau=0., S_max=24, delta_0=.05, N_twins=512,
                       acc_floor_neutral_inv=.75, bypass_gap_floor=.15, joint_conv_floor=.5), arm_specs=arm_specs(args),
        thresholds_locked=True, locked_regime="arm_a_ladder rung 5", eval_K_primary=args.k_max[0], prereg="docs/phase1a_prereg.md", git_commit=commit,
        seed=args.seed, train_seed=args.seed + 1, probe_seed=args.seed + 3,
        split_seed=args.split_seed, null_split_id="same arm and seed trained at shortcut_corr=0.5",
        compute_match_mode="equal optimizer steps; compute_multiplier = step_fn-equivalent "
                           "calls per optimizer step relative to arm a",
        config=dict(steps=args.steps, batch=64, nodes=42, hops=[2, 6], family="cycles",
                    shortcut_corr=args.corr, k_range=[args.k_lo, args.k_hi], rho=args.rho,
                    fp_weight=args.fp_weight, swap_weight=args.swap_weight,
                    progressive_alpha=args.progressive_alpha, k_max_eval=args.k_max,
                    lr_phi=3e-3, lr_psi=2e-3, width=32, clip=1.0),
        env=dict(torch=torch.__version__, device=str(device), python=platform.python_version(),
                 gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None),
        initial_weights_sha256=init_hash, checkpoints=[])

    calls = base_calls = 0.0     # step_fn-equivalent calls: this arm, and arm a on the same K
    history, t0 = [], time.time()
    model.train()
    for step in range(1, args.steps + 1):
        A, U, y, _ = make_graph_batch(64, 42, 2, 6, args.corr, device, generator=rng)
        K = round(math.exp(torch.empty(1).uniform_(math.log(args.k_lo), math.log(args.k_hi),
                                                   generator=rng).item()))
        logits, X, res = model.forward_fixed_k(A, U, K)
        bce = F.binary_cross_entropy_with_logits(logits, y)
        base_calls += K
        calls += K
        loss = bce
        if args.progressive_alpha > 0:
            # Shared base stack (all arms): progressive loss. n warm steps without gradient,
            # then k steps with gradient, loss on the output after n + k <= K steps.
            n = int(torch.randint(0, K, (1,), generator=rng))
            k = int(torch.randint(1, K - n + 1, (1,), generator=rng))
            with torch.no_grad():
                Xp = torch.tanh(model.enc(U))
                for _ in range(n):
                    Xp = model.step(Xp, A, U)[0]
            for _ in range(k):
                Xp = model.step(Xp, A, U)[0]
            prog = F.binary_cross_entropy_with_logits(model.readout(Xp, U), y)
            loss = (1 - args.progressive_alpha) * bce + args.progressive_alpha * prog
            base_calls += n + k
            calls += n + k
        if args.arm == "b_spec":
            loss = loss + .5 * res.square().mean()
        if args.arm == "b_fp":
            loss = loss + args.fp_weight * (model.step(X, A, U)[0] - X).square().mean()
            calls += 1
        if args.arm == "c":
            V = U.clone()
            V[..., 2] = -V[..., 2]
            twin_logits = model.forward_fixed_k(A, V, K)[0]
            loss = loss + args.swap_weight * (logits.sigmoid() - twin_logits.sigmoid()).square().mean()
            calls += K
        opt_phi.zero_grad()
        opt_psi.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(phi, 1.)
        opt_phi.step()
        if args.arm != "b_spec":
            torch.nn.utils.clip_grad_norm_(psi, 1.)
            opt_psi.step()
        else:
            wall, _ = contraction(model, X, (A, U), args.rho, POWER_ITERS, generator=probe)
            opt_psi.zero_grad()
            wall.backward()
            torch.nn.utils.clip_grad_norm_(psi, 1.)
            opt_psi.step()
            calls += 2 * POWER_ITERS + 2
        if not math.isfinite(loss.item()):
            manifest["diverged_at_step"] = step
            break
        if step in checkpoints:
            digest = weights_sha256(model)
            torch.save(dict(weights=model.state_dict(), config=manifest["config"] | dict(seed=args.seed, steps=step)),
                       args.out / f"weights_step{step}.pt")
            mult = calls / base_calls
            if args.skip_audit:
                manifest["checkpoints"].append(dict(step=step, weights_sha256=digest, compute_multiplier=mult,
                                                    wall_seconds=time.time() - t0, bce=bce.item()))
                continue
            recs = audit(model, hook, step, splits, args, dict(
                weights_sha256=digest, git_commit=commit, compute_multiplier=mult,
                null_delta_swap=None, tag=args.tag, shortcut_corr_train=args.corr))
            manifest["checkpoints"].append(dict(step=step, weights_sha256=digest, compute_multiplier=mult,
                                                wall_seconds=time.time() - t0, bce=bce.item()))
            row = {(r["split"], r["shortcut_mode"]): r for r in recs if r["eval_K_primary"]}
            g = lambda s, m, grp, k: float('nan') if row[(s, m)][grp][k] is None else row[(s, m)][grp][k]
            history.append(dict(step=step, bce=bce.item()))
            nonfinite = sum(r['halting']['nonfinite'] for r in recs)
            print(f"[{args.out.name}] step {step} bce={bce.item():.3f} "
                  f"id n/neu/inv={g('id','normal','readout','acc_xK'):.2f}/{g('id','neutral','readout','acc_xK'):.2f}/"
                  f"{g('id','inverted','readout','acc_xK'):.2f} d8-14 neu={g('ood_depth_8_14','neutral','readout','acc_xK'):.2f} "
                  f"d20 neu={g('ood_depth_20','neutral','readout','acc_xK'):.2f} back neu={g('ood_backedges','neutral','readout','acc_xK'):.2f} "
                  f"x1={g('id','normal','readout','acc_x1'):.2f} swap={g('id','normal','faithfulness','delta_swap'):.2f} "
                  f"conv={g('id','neutral','halting','conv_rate'):.2f} sigma={g('id','neutral','stability','sigma_max_metric'):.2f} "
                  f"rho={g('id','neutral','stability','rho_hat'):.2f} mult={mult:.2f} nonfinite_splits={nonfinite}/{len(recs)}", flush=True)
    if "diverged_at_step" not in manifest and not args.skip_audit:
        # Single-use held-out twin stream: evaluated once, on the final checkpoint only.
        stream = build_phase1a_audit_splits(args.eval_batch, args.split_seed + 7919, device, modes=("normal",))[:1]
        hook.log_checkpoint(args.steps, [("final_stream/" + n, m, b) for n, m, b in stream],
                            *reasoner_fns(model.eval()), twin_fn=make_twin_swap_fn("invert"),
                            metric_diag=model.metric_diag(), k_max=args.k_max[0],
                            extra=dict(weights_sha256=weights_sha256(model), git_commit=commit, tag=args.tag,
                                       eval_K=args.k_max[0], eval_K_primary=True, single_use_stream=True,
                                       shortcut_corr_train=args.corr))
    manifest["wall_seconds"] = time.time() - t0
    (args.out / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tag", default="pilot", help="pilot until the pre-registration is locked")
    p.add_argument("--corr", type=float, default=.99)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--checkpoints", type=int, nargs="*", default=[])
    p.add_argument("--device", default="auto")
    p.add_argument("--k-lo", type=int, default=3)
    p.add_argument("--k-hi", type=int, default=8)
    p.add_argument("--rho", type=float, default=.78)
    p.add_argument("--fp-weight", type=float, default=1.0)
    p.add_argument("--swap-weight", type=float, default=1.0)
    p.add_argument("--progressive-alpha", type=float, default=.5,
                   help="weight of the progressive loss shared by every arm; 0 disables it")
    p.add_argument("--k-max", type=int, nargs="+", default=[20, 8, 64],
                   help="evaluation horizons; the first is primary")
    p.add_argument("--eval-batch", type=int, default=512, help="N_twins per evaluation split")
    p.add_argument("--skip-audit", action="store_true", help="save checkpoints only")
    p.add_argument("--modes", nargs="+", default=list(SHORTCUT_MODES))
    p.add_argument("--split-seed", type=int, default=42)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
