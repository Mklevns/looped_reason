"""Phase 3 Viability Test: Quiet 3-SAT with 2B Verifier Progress + Live 2A DEQ Training + OOD Generalization."""

import argparse
import math
import sys
import torch
import torch.nn.functional as F

from dllr.sat import (
    FactoredSATReasoner,
    forward_checkpointed_bptt_sat,
    forward_deq_sat_2A,
    forward_warmup_2B_progress,
    make_quiet_3sat_batch,
    riemannian_contraction_loss_sat,
    rms_norm,
    sat_verifier_metrics,
    solve_with_certified_halting,
    verify_witness_with_z3,
)


def flatten_grads(module, device):
    grads = [p.grad.detach().reshape(-1) for p in module.parameters() if p.grad is not None]
    return torch.cat(grads) if grads else torch.tensor([], device=device)


def audit_live_deq_vs_bptt(model, device, num_vars=12, num_clauses=42, k_audit=96):
    """Audits 1-step 2A DEQ implicit gradients against exact K-step checkpointed BPTT mid-training."""
    model.eval()
    Lp, Ln, _ = make_quiet_3sat_batch(16, num_vars=num_vars, num_clauses=num_clauses, device=device)
    z_seed = model.sample_seed(16, num_vars, num_clauses, device, Lp.dtype)

    model.zero_grad()
    logits_bptt, _, _ = forward_checkpointed_bptt_sat(model, Lp, Ln, z_seed, K=k_audit)
    e_bptt, _, _ = sat_verifier_metrics(logits_bptt, Lp, Ln, temp=0.5)
    e_bptt.mean().backward()
    g_bptt = flatten_grads(model.R_phi, device).clone()

    model.zero_grad()
    logits_deq, _, res_deq, _, stats = forward_deq_sat_2A(
        model, Lp, Ln, z_seed, k_max=k_audit, tol_q_rms=1e-5, tol_r_rms=1e-5, gmres_iter=45
    )
    e_deq, _, _ = sat_verifier_metrics(logits_deq, Lp, Ln, temp=0.5)
    e_deq.mean().backward()
    g_deq = flatten_grads(model.R_phi, device).clone()

    cos = F.cosine_similarity(g_bptt.unsqueeze(0), g_deq.unsqueeze(0)).item()
    gmres_res = stats["rel_res"] if stats["rel_res"] is not None else 1.0
    res_r = rms_norm(res_deq).mean().item()
    model.train()
    return cos, gmres_res, res_r


def run_test(
    seed: int = 42,
    warmup_steps: int = 200,
    deq_steps: int = 150,
    d_latent: int = 32,
    device_str: str = "auto",
) -> bool:
    torch.manual_seed(seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )
    print(f"[Phase 3] Verifier-Backed Quiet 3-SAT + 2B Progress + Live 2A DEQ ({device}, seed={seed})")

    # 0. Sanity-check that majority-vote shortcut does NOT solve quiet 3-SAT
    Lp_chk, Ln_chk, _ = make_quiet_3sat_batch(128, num_vars=12, num_clauses=42, device=device)
    maj_logits = Lp_chk.sum(dim=1) - Ln_chk.sum(dim=1)
    _, maj_sat, maj_solved = sat_verifier_metrics(maj_logits, Lp_chk, Ln_chk)
    maj_solve_rate = maj_solved.float().mean().item()
    print(f"  Baseline Majority-Vote (V=12, C=42) -> ClauseSat: {maj_sat.mean():.1%} | Solved: {maj_solve_rate:.1%}")

    model = FactoredSATReasoner(d_latent=d_latent, rank=4, alpha=0.5).to(device)
    phi_params = (
        list(model.R_phi.parameters())
        + list(model.head.parameters())
        + list(model.seed_proj.parameters())
    )
    psi_params = list(model.P_psi.parameters()) + [model.log_metric]
    opt_phi = torch.optim.Adam(phi_params, lr=3e-3)
    opt_psi = torch.optim.Adam(psi_params, lr=2e-3)

    # ------------------------------------------------------------------
    # Stage 1: Horizon-Free Warmup + 2B Dense Verifier Progress (Unsupervised)
    # ------------------------------------------------------------------
    print(f"  Stage 1: Horizon-Free Warmup + 2B Progress ({warmup_steps} steps, V=12, C=42)...")
    for step in range(1, warmup_steps + 1):
        Lp, Ln, _ = make_quiet_3sat_batch(32, num_vars=12, num_clauses=42, device=device)
        z_seed = model.sample_seed(32, 12, 42, device, Lp.dtype)
        K = int(round(math.exp(torch.empty(1).uniform_(math.log(8), math.log(18)).item())))

        logits, X_K, res_K, U_inj, loss_2b = forward_warmup_2B_progress(model, Lp, Ln, z_seed, K=K, tail_m=4)
        e_fin, sat_r, solved = sat_verifier_metrics(logits, Lp, Ln, temp=0.5)
        loss_wall, _, _ = riemannian_contraction_loss_sat(
            model, X_K, Lp, Ln, U_inj, rho_target=0.90, power_iters=10, target="phi"
        )
        loss_phi = torch.log1p(42.0 * e_fin).mean() + 0.3 * loss_2b + 0.25 * rms_norm(res_K).pow(2).mean() + 0.15 * loss_wall

        opt_phi.zero_grad()
        loss_phi.backward()
        torch.nn.utils.clip_grad_norm_(phi_params, 1.0)
        opt_phi.step()

        loss_psi, sigma_mean, sigma_max = riemannian_contraction_loss_sat(
            model, X_K, Lp, Ln, U_inj, rho_target=0.78, power_iters=10, target="psi"
        )
        opt_psi.zero_grad()
        loss_psi.backward()
        torch.nn.utils.clip_grad_norm_(psi_params, 1.0)
        opt_psi.step()

        if step % 100 == 0 or step == warmup_steps:
            print(
                f"    Warmup {step:3d} | K={K:2d} | ClauseSat={sat_r.mean():.1%} | "
                f"Solved={solved.float().mean():.1%} | ||R||_rms={rms_norm(res_K).mean():.3f} | "
                f"sigma={sigma_mean:.3f} | sig_max={sigma_max:.3f}"
            )

    # ------------------------------------------------------------------
    # Stage 2: Live 2A DEQ Implicit Differentiation Training (Zero Rollout Tape)
    # ------------------------------------------------------------------
    print(f"  Stage 2: Live 2A DEQ Training ({deq_steps} steps, 1-step GMRES adjoint)...")
    for g in opt_phi.param_groups:
        g["lr"] = 1.5e-3

    live_cos, live_gmres = 0.0, 1.0
    for step in range(1, deq_steps + 1):
        Lp, Ln, _ = make_quiet_3sat_batch(32, num_vars=12, num_clauses=42, device=device)
        z_seed = model.sample_seed(32, 12, 42, device, Lp.dtype)

        logits, X_star, res_star, U_inj, stats = forward_deq_sat_2A(
            model, Lp, Ln, z_seed, k_max=64, tol_q_rms=1e-4, tol_r_rms=1e-4, gmres_iter=40
        )
        e_fin, sat_r, solved = sat_verifier_metrics(logits, Lp, Ln, temp=0.5)
        loss_wall, _, _ = riemannian_contraction_loss_sat(
            model, X_star, Lp, Ln, U_inj, rho_target=0.90, power_iters=10, target="phi"
        )
        loss_phi = torch.log1p(42.0 * e_fin).mean() + 0.5 * rms_norm(res_star).pow(2).mean() + 0.25 * loss_wall

        opt_phi.zero_grad()
        loss_phi.backward()
        torch.nn.utils.clip_grad_norm_(phi_params, 1.0)
        opt_phi.step()

        loss_psi, sigma_mean, sigma_max = riemannian_contraction_loss_sat(
            model, X_star, Lp, Ln, U_inj, rho_target=0.78, power_iters=10, target="psi"
        )
        opt_psi.zero_grad()
        loss_psi.backward()
        torch.nn.utils.clip_grad_norm_(psi_params, 1.0)
        opt_psi.step()

        if step % 50 == 0 or step == deq_steps:
            gm_r = stats["rel_res"] if stats["rel_res"] is not None else float("nan")
            print(
                f"    DEQ    {step:3d} | K*={int(stats['k_used']):2d} | ClauseSat={sat_r.mean():.1%} | "
                f"Solved={solved.float().mean():.1%} | ||R*||_rms={stats['res_rms']:.2e} | "
                f"GMRES={gm_r:.2e} | sigma={sigma_mean:.3f} | sig_max={sigma_max:.3f}"
            )

    live_cos, live_gmres, live_res = audit_live_deq_vs_bptt(model, device, num_vars=12, num_clauses=42)
    print(
        f"  Live DEQ vs BPTT Audit -> cos={live_cos:.6f} | GMRES={live_gmres:.2e} | ||R*||_rms={live_res:.2e}"
    )

    # ------------------------------------------------------------------
    # Stage 3: Certified Verifier + 3B Banach Halting Evaluation (ID & OOD)
    # ------------------------------------------------------------------
    model.eval()
    print("\n  === Phase 3 Evaluation (Certified Verifier + 3B RMS-Banach Halting, k_max=96) ===")
    eval_scores = {}
    z3_ok = True

    for name, V, C, restarts in [
        ("ID  (V=12, C=42, alpha=3.50) 1-start ", 12, 42, 1),
        ("ID  (V=12, C=42, alpha=3.50) 4-start ", 12, 42, 4),
        ("ID  (V=12, C=50, alpha=4.17) 4-start ", 12, 50, 4),
        ("OOD (V=20, C=70, alpha=3.50) 4-start ", 20, 70, 4),
        ("OOD (V=24, C=84, alpha=3.50) 4-start ", 24, 84, 4),
    ]:
        Lp, Ln, _ = make_quiet_3sat_batch(128, num_vars=V, num_clauses=C, device=device)
        out = solve_with_certified_halting(model, Lp, Ln, k_max=96, restarts=restarts)
        solve_rate = out["solved"].float().mean().item()
        clause_sat = out["sat_rate"].mean().item()
        avg_k = out["k_halt"].float().mean().item()
        clean_halt = out["halted_clean"].float().mean().item()
        eval_scores[name.strip()] = solve_rate

        # Cross-verify emitted witnesses with Z3 if installed
        if out["solved"].any():
            idx = torch.nonzero(out["solved"], as_tuple=False).flatten()[:8]
            z3_res = verify_witness_with_z3(Lp[idx], Ln[idx], out["logits"][idx])
            if z3_res is False:
                z3_ok = False

        print(
            f"  {name} | Solved={solve_rate:5.1%} | ClauseSat={clause_sat:5.1%} | "
            f"Avg K={avg_k:4.1f} | CleanHalt={clean_halt:5.1%}"
        )

    id_4 = eval_scores["ID  (V=12, C=42, alpha=3.50) 4-start"]
    ood_20 = eval_scores["OOD (V=20, C=70, alpha=3.50) 4-start"]

    passed = (
        (maj_solve_rate < 0.25)
        and (live_cos > 0.95)
        and (live_gmres < 1e-3)
        and (id_4 > 0.75)
        and (ood_20 > 0.50)
        and z3_ok
    )
    print(f"[Phase 3] RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--deq-steps", type=int, default=150)
    parser.add_argument("--d-latent", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    sys.exit(
        0
        if run_test(
            seed=args.seed,
            warmup_steps=args.warmup_steps,
            deq_steps=args.deq_steps,
            d_latent=args.d_latent,
            device_str=args.device,
        )
        else 1
    )