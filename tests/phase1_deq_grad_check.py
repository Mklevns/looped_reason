"""Phase 1B Viability Test: 2A DEQ GMRES Implicit Adjoint vs. Checkpointed BPTT."""

import argparse
import sys
import torch
import torch.nn.functional as F

from dllr.benchmarks import make_graph_batch
from dllr.core import (
    FactoredLoopedReasoner,
    forward_checkpointed_bptt,
    forward_deq_2A,
    riemannian_contraction_loss,
)


def flatten_grads(module, device):
    grads = [p.grad.detach().reshape(-1) for p in module.parameters() if p.grad is not None]
    return torch.cat(grads) if grads else torch.tensor([], device=device)


def run_test(seed: int = 42, k_max: int = 80, device_str: str = "auto") -> bool:
    torch.manual_seed(seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )
    print(f"[Phase 1B] Running DEQ vs BPTT gradient check on {device} (seed={seed}, K={k_max})...")

    model = FactoredLoopedReasoner(d_in=3, d_latent=32, rank=4, alpha=0.5).to(device)
    opt_phi = torch.optim.Adam(
        list(model.enc.parameters()) + list(model.R_phi.parameters()) + list(model.head.parameters()),
        lr=3e-3,
    )
    opt_psi = torch.optim.Adam(list(model.P_psi.parameters()) + [model.log_metric], lr=2e-3)

    for _ in range(150):
        A, U, y, _ = make_graph_batch(batch_size=64, min_hops=2, max_hops=6, shortcut_corr=0.95, device=device)
        logits, X_K, res_K = model.forward_fixed_k(A, U, K=12)
        loss_phi = F.binary_cross_entropy_with_logits(logits, y) + 0.5 * res_K.pow(2).mean()
        opt_phi.zero_grad()
        loss_phi.backward()
        opt_phi.step()

        loss_psi, _ = riemannian_contraction_loss(model, X_K, A, U, rho_target=0.85)
        opt_psi.zero_grad()
        loss_psi.backward()
        opt_psi.step()

    model.eval()
    A, U, y, _ = make_graph_batch(batch_size=32, min_hops=2, max_hops=6, shortcut_corr=0.95, device=device)

    model.zero_grad()
    logits_bptt, _, _ = forward_checkpointed_bptt(model, A, U, K=k_max)
    F.binary_cross_entropy_with_logits(logits_bptt, y).backward()
    g_phi_bptt = flatten_grads(model.R_phi, device).clone()
    g_psi_bptt = flatten_grads(model.P_psi, device).clone()

    model.zero_grad()
    logits_deq, _, res_deq, stats = forward_deq_2A(model, A, U, k_max=k_max, gmres_iter=35)
    F.binary_cross_entropy_with_logits(logits_deq, y).backward()
    g_phi_deq = flatten_grads(model.R_phi, device).clone()
    g_psi_deq = flatten_grads(model.P_psi, device).clone()

    cos_phi = F.cosine_similarity(g_phi_bptt.unsqueeze(0), g_phi_deq.unsqueeze(0)).item()
    rel_err_phi = (g_phi_bptt - g_phi_deq).norm().item() / g_phi_bptt.norm().clamp_min(1e-12).item()
    gmres_res = stats["rel_res"] if stats["rel_res"] is not None else 1.0

    print(f"  Fixed-point residual ||R_phi(X*)|| : {res_deq.flatten(1).norm(dim=-1).mean().item():.2e}")
    print(f"  GMRES linear system rel. residual  : {gmres_res:.2e}")
    print(f"  R_phi grad cosine similarity       : {cos_phi:.6f}")
    print(f"  R_phi grad relative L2 error       : {rel_err_phi:.2e}")
    print(f"  P_psi grad norm (BPTT / DEQ)       : {g_psi_bptt.norm().item():.2e} / {g_psi_deq.norm().item():.2e}")

    passed = (cos_phi > 0.98) and (gmres_res < 1e-3)
    print(f"[Phase 1B] RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k-max", type=int, default=80)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    sys.exit(0 if run_test(seed=args.seed, k_max=args.k_max, device_str=args.device) else 1)
