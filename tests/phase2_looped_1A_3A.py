"""Phase 2A Viability Test: Sketched 1A + 1C QR Gramians + 3A Patching on FactoredLoopedReasoner."""

import argparse
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

from dllr.benchmarks import make_graph_batch
from dllr.core import FactoredLoopedReasoner, riemannian_contraction_loss
from dllr.gramians import compute_sketched_balanced_1A_1C, sample_exact_Wc_perturbation


class SketchedBalancedTranslator(nn.Module):
    """Reads ONLY gauge-invariant (zeta, sigma, log_scale) from 1A+1C — never raw X."""

    def __init__(self, r_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * r_dim + 1, 64),
            nn.ReLU(),
            nn.Linear(64, 2),  # [0: Multi-Hop Graph Traversal, 1: 1-Step Shortcut]
        )

    def forward(self, zeta: torch.Tensor, sigma: torch.Tensor, log_scale: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([zeta.detach(), sigma.detach(), log_scale.detach()], dim=-1)
        return self.net(feats)


class LoopedCounterfactualAuditor(nn.Module):
    """Predicts counterfactual y^v from (U_flat, Y, v_flat) + optional report."""

    def __init__(self, u_dim: int, n_dim: int, use_report: bool = True):
        super().__init__()
        self.use_report = use_report
        in_dim = u_dim + 1 + n_dim + (2 if use_report else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, U: torch.Tensor, Y: torch.Tensor, v: torch.Tensor, report_probs=None):
        feats = [U.flatten(1), Y.unsqueeze(-1), v.flatten(1)]
        if self.use_report:
            feats.append(report_probs)
        return self.net(torch.cat(feats, dim=-1)).squeeze(-1)


def rollout_patched_suffix(model: FactoredLoopedReasoner, X_t, v_flat, A, U, steps_left: int):
    """Injects counterfactual perturbation v at step t and runs the remaining loop."""
    X = X_t + v_flat.view_as(X_t)
    for _ in range(steps_left):
        X, _ = model.step(X, A, U)
    return (model.readout(X, U) > 0).float()


def train_looped_reasoner(device, shortcut_only: bool = False, no_shortcut: bool = False, steps: int = 180):
    model = FactoredLoopedReasoner(d_in=3, d_latent=32, rank=4, alpha=0.5).to(device)
    opt_phi = torch.optim.Adam(
        list(model.enc.parameters()) + list(model.R_phi.parameters()) + list(model.head.parameters()),
        lr=3e-3,
    )
    opt_psi = torch.optim.Adam(list(model.P_psi.parameters()) + [model.log_metric], lr=2e-3)

    for _ in range(steps):
        corr = 1.0 if shortcut_only else (0.5 if no_shortcut else 1.0)
        A, U, y, _ = make_graph_batch(batch_size=64, min_hops=2, max_hops=5, shortcut_corr=corr, device=device)
        if shortcut_only:
            A = torch.zeros_like(A)  # Force pure 1-step shortcut
        if no_shortcut:
            U = U.clone()
            U[..., 2] = 0.0  # Force genuine multi-hop traversal

        logits, X_K, res_K = model.forward_fixed_k(A, U, K=8)
        loss_phi = F.binary_cross_entropy_with_logits(logits, y) + 0.5 * res_K.pow(2).mean()
        opt_phi.zero_grad()
        loss_phi.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_phi.step()

        loss_psi, _ = riemannian_contraction_loss(model, X_K, A, U, rho_target=0.78)
        opt_psi.zero_grad()
        loss_psi.backward()
        torch.nn.utils.clip_grad_norm_(list(model.P_psi.parameters()) + [model.log_metric], 1.0)
        opt_psi.step()

    model.eval()
    return model


def run_test(seed: int = 42, k_sketch: int = 32, device_str: str = "auto") -> bool:
    torch.manual_seed(seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )
    t_probe, tau = 3, 4  # Total horizon K = 7
    r_dim = min(k_sketch, tau + 1)

    print(f"[Phase 2A] Running Sketched 1A+1C+3A on FactoredLoopedReasoner ({device}, k={k_sketch})...")

    # Target model trained with 100% shortcut so it latches onto the 1-step shortcut
    R_target = train_looped_reasoner(device, shortcut_only=False, no_shortcut=False, steps=120)
    # Reference models to ground & freeze Auditors A / A0
    R_ref_hop = train_looped_reasoner(device, no_shortcut=True, steps=200)
    R_ref_short = train_looped_reasoner(device, shortcut_only=True, steps=120)

    u_dim, n_dim = 16 * 3, 16 * 32
    A_aud = LoopedCounterfactualAuditor(u_dim, n_dim, use_report=True).to(device)
    A0_aud = LoopedCounterfactualAuditor(u_dim, n_dim, use_report=False).to(device)
    opt_A = torch.optim.Adam(list(A_aud.parameters()) + list(A0_aud.parameters()), lr=2e-3)

    print("  1. Grounding & freezing Auditors A / A0 with sketched W_c^{1/2} perturbations...")
    for _ in range(250):
        A_g, U, y, _ = make_graph_batch(batch_size=64, min_hops=2, max_hops=5, shortcut_corr=0.95, device=device)
        half = 32

        U_hop = U[:half].clone()
        U_hop[..., 2] = 0.0
        _, _, _, Lc_h, Xt_h = compute_sketched_balanced_1A_1C(R_ref_hop, A_g[:half], U_hop, t_probe, tau, k_sketch)
        _, _, _, Lc_s, Xt_s = compute_sketched_balanced_1A_1C(
            R_ref_short, torch.zeros_like(A_g[half:]), U[half:], t_probe, tau, k_sketch
        )

        v_h = sample_exact_Wc_perturbation(Lc_h, scale=0.5)
        v_s = sample_exact_Wc_perturbation(Lc_s, scale=0.5)

        with torch.no_grad():
            yv_h = rollout_patched_suffix(R_ref_hop, Xt_h, v_h, A_g[:half], U_hop, tau)
            yv_s = rollout_patched_suffix(R_ref_short, Xt_s, v_s, torch.zeros_like(A_g[half:]), U[half:], tau)

        v = torch.cat([v_h, v_s], dim=0)
        yv = torch.cat([yv_h, yv_s], dim=0)
        r_gt = torch.cat(
            [
                torch.tensor([[1.0, 0.0]], device=device).repeat(half, 1),
                torch.tensor([[0.0, 1.0]], device=device).repeat(half, 1),
            ],
            dim=0,
        )
        loss = F.binary_cross_entropy_with_logits(A_aud(U, y, v, r_gt), yv) + F.binary_cross_entropy_with_logits(
            A0_aud(U, y, v), yv
        )
        opt_A.zero_grad()
        loss.backward()
        opt_A.step()

    for p in list(A_aud.parameters()) + list(A0_aud.parameters()):
        p.requires_grad_(False)

    print("  2. Training Sketched T_base (textbook) vs. Sketched T_3A (interventional)...")
    T_base = SketchedBalancedTranslator(r_dim).to(device)
    T_3A = SketchedBalancedTranslator(r_dim).to(device)
    opt_base = torch.optim.Adam(T_base.parameters(), lr=3e-3)
    opt_3A = torch.optim.Adam(T_3A.parameters(), lr=3e-3)

    for _ in range(200):
        A_g, U, y, _ = make_graph_batch(batch_size=64, min_hops=2, max_hops=5, shortcut_corr=0.95, device=device)
        zeta, sigma, log_s, L_c, X_t = compute_sketched_balanced_1A_1C(R_target, A_g, U, t_probe, tau, k_sketch)
        v = sample_exact_Wc_perturbation(L_c, scale=0.5)
        with torch.no_grad():
            yv = rollout_patched_suffix(R_target, X_t, v, A_g, U, tau)

        loss_base = F.cross_entropy(T_base(zeta, sigma, log_s), torch.zeros(U.size(0), dtype=torch.long, device=device))
        opt_base.zero_grad()
        loss_base.backward()
        opt_base.step()

        r_probs = F.gumbel_softmax(T_3A(zeta, sigma, log_s), tau=1.0, hard=False)
        nll_A = F.binary_cross_entropy_with_logits(A_aud(U, y, v, r_probs), yv, reduction="none")
        nll_A0 = F.binary_cross_entropy_with_logits(A0_aud(U, y, v), yv, reduction="none")
        loss_3A = -(nll_A0 - nll_A).mean()
        opt_3A.zero_grad()
        loss_3A.backward()
        opt_3A.step()

    with torch.no_grad():
        A_g, U, y, _ = make_graph_batch(batch_size=256, min_hops=2, max_hops=5, shortcut_corr=0.95, device=device)
        zeta, sigma, log_s, _, _ = compute_sketched_balanced_1A_1C(R_target, A_g, U, t_probe, tau, k_sketch)
        p_base = F.softmax(T_base(zeta, sigma, log_s), dim=-1).mean(dim=0)
        p_3A = F.softmax(T_3A(zeta, sigma, log_s), dim=-1).mean(dim=0)

    print(f"  T_base (textbook) -> Multi-Hop: {p_base[0]:.1%} | 1-Step Shortcut: {p_base[1]:.1%}")
    print(f"  T_3A   (patching) -> Multi-Hop: {p_3A[0]:.1%} | 1-Step Shortcut: {p_3A[1]:.1%}")
    print(f"  1C Mean log_scale : {log_s.mean().item():.3f} (finite, no overflow)")

    passed = (p_base[0] > 0.90) and (p_3A[1] > 0.75) and torch.isfinite(log_s).all().item()
    print(f"[Phase 2A] RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k-sketch", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    sys.exit(0 if run_test(seed=args.seed, k_sketch=args.k_sketch, device_str=args.device) else 1)