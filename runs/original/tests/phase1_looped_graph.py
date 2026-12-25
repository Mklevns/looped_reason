"""Phase 1A Viability Test: Factored P_psi * R_phi Looped Reasoner + 3B Banach Halting."""

import argparse
import math
import sys
import torch
import torch.nn.functional as F

from dllr.benchmarks import make_graph_batch
from dllr.core import FactoredLoopedReasoner, riemannian_contraction_loss


def run_test(seed: int = 42, steps: int = 300, device_str: str = "auto") -> bool:
    torch.manual_seed(seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )
    print(f"[Phase 1A] Running on {device} (seed={seed}, steps={steps})...")

    model = FactoredLoopedReasoner(d_in=3, d_latent=32, rank=4, alpha=0.5).to(device)
    opt_phi = torch.optim.Adam(
        list(model.enc.parameters()) + list(model.R_phi.parameters()) + list(model.head.parameters()),
        lr=3e-3,
    )
    opt_psi = torch.optim.Adam(list(model.P_psi.parameters()) + [model.log_metric], lr=2e-3)

    sigma_mean = 1.0
    for step in range(1, steps + 1):
        A, U, y, _ = make_graph_batch(batch_size=64, min_hops=2, max_hops=6, shortcut_corr=0.95, device=device)
        K = int(round(math.exp(torch.empty(1).uniform_(math.log(6), math.log(20)).item())))

        logits, X_K, res_K = model.forward_fixed_k(A, U, K)
        loss_phi = F.binary_cross_entropy_with_logits(logits, y) + 0.5 * res_K.pow(2).mean()
        opt_phi.zero_grad()
        loss_phi.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_phi.step()

        loss_psi, sigma_mean = riemannian_contraction_loss(model, X_K, A, U, rho_target=0.78)
        opt_psi.zero_grad()
        loss_psi.backward()
        torch.nn.utils.clip_grad_norm_(list(model.P_psi.parameters()) + [model.log_metric], 1.0)
        opt_psi.step()

        if step % 100 == 0 or step == steps:
            acc = ((logits > 0) == y).float().mean().item()
            print(
                f"  Step {step:3d} | K={K:2d} | Acc={acc:.1%} | "
                f"||R_phi||={res_K.flatten(1).norm(dim=-1).mean().item():.3f} | "
                f"sigma_max={sigma_mean:.3f}"
            )

    model.eval()
    id_acc, id_conv = 0.0, 0.0
    for name, lo, hi, corr in [
        ("In-Dist (d=2..6, normal shortcut)  ", 2, 6, 0.95),
        ("In-Dist (d=2..6, INVERTED shortcut)", 2, 6, 0.00),
        ("OOD Depth (d=8..14, normal)        ", 8, 14, 0.95),
    ]:
        A, U, y, _ = make_graph_batch(batch_size=128, min_hops=lo, max_hops=hi, shortcut_corr=corr, device=device)
        logits, k_halt, converged = model.forward_banach_halting(A, U, k_max=64)
        acc = ((logits > 0) == y).float().mean().item()
        avg_k = k_halt.float().mean().item()
        conv = converged.float().mean().item()
        print(f"  {name} | Acc={acc:.1%} | Avg Halt K={avg_k:4.1f} | Converged={conv:.1%}")
        if corr == 0.95 and lo == 2:
            id_acc, id_conv = acc, conv

    passed = (id_acc > 0.90) and (id_conv > 0.80) and (sigma_mean < 0.98)
    print(f"[Phase 1A] RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    sys.exit(0 if run_test(seed=args.seed, steps=args.steps, device_str=args.device) else 1)
