"""Phase 2B Scale Stress-Test: n = 2048 -> 8192 in bf16 (VRAM, latency, log_scale, DEQ GMRES)."""

import argparse
import gc
import sys
import time
import torch
import torch.nn.functional as F

from dllr.benchmarks import make_graph_batch
from dllr.core import FactoredLoopedReasoner, forward_deq_2A
from dllr.gramians import compute_sketched_balanced_1A_1C


def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_vram(device: torch.device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def peak_vram_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)


def build_contractive_model(d_latent: int, rank: int, device: torch.device, dtype: torch.dtype):
    """Instantiates FactoredLoopedReasoner scaled so the initial map starts contractive."""
    model = FactoredLoopedReasoner(d_in=3, d_latent=d_latent, rank=rank, alpha=0.5)
    # Damp initial R_phi MLP gain so we stress-test the realistic contractive operating regime
    with torch.no_grad():
        model.R_phi.mlp[-1].weight.mul_(0.25)
        model.R_phi.mlp[-1].bias.zero_()
    return model.to(device=device, dtype=dtype)


def benchmark_single_scale(
    n_total: int,
    num_nodes: int,
    batch_size: int,
    k_sketch: int,
    chunk_size: int,
    t_probe: int,
    tau: int,
    k_max: int,
    gmres_iter: int,
    warmup: int,
    iters: int,
    device: torch.device,
    dtype: torch.dtype,
):
    assert n_total % num_nodes == 0, f"n={n_total} must be divisible by num_nodes={num_nodes}"
    d_latent = n_total // num_nodes
    rank = min(16, max(4, d_latent // 32))

    model = build_contractive_model(d_latent=d_latent, rank=rank, device=device, dtype=dtype)
    n_params = sum(p.numel() for p in model.parameters())

    A, U, y, _ = make_graph_batch(
        batch_size=batch_size, num_nodes=num_nodes, min_hops=2, max_hops=6, shortcut_corr=0.95, device=device
    )
    A = A.to(dtype=dtype)
    U = U.to(dtype=dtype)

    # bf16 has ~7.8e-3 machine epsilon; use realistic fp tolerances per dtype
    tol_q = 2e-2 if dtype == torch.bfloat16 else 1e-5
    tol_r = 5e-2 if dtype == torch.bfloat16 else 1e-5

    # ------------------------------------------------------------------
    # Benchmark A: 1A + 1C Sketched Balanced Gramians (k_sketch = 64)
    # ------------------------------------------------------------------
    for _ in range(warmup):
        compute_sketched_balanced_1A_1C(
            model, A, U, t=t_probe, tau=tau, k_sketch=k_sketch, chunk_size=chunk_size
        )
    sync(device)
    reset_vram(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        zeta, sigma, log_s, L_c, _ = compute_sketched_balanced_1A_1C(
            model, A, U, t=t_probe, tau=tau, k_sketch=k_sketch, chunk_size=chunk_size
        )
    sync(device)
    gram_ms = (time.perf_counter() - t0) * 1000.0 / iters
    gram_vram = peak_vram_mb(device)

    gram_finite = (
        torch.isfinite(zeta).all().item()
        and torch.isfinite(sigma).all().item()
        and torch.isfinite(log_s).all().item()
        and torch.isfinite(L_c).all().item()
    )
    ls_mean = log_s.mean().item()
    ls_max_abs = log_s.abs().max().item()

    # ------------------------------------------------------------------
    # Benchmark B: 2A DEQ Forward + GMRES Implicit Adjoint Backward
    # ------------------------------------------------------------------
    for _ in range(warmup):
        model.zero_grad(set_to_none=True)
        logits, _, _, _ = forward_deq_2A(model, A, U, k_max=k_max, tol_q=tol_q, tol_r=tol_r, gmres_iter=gmres_iter)
        F.binary_cross_entropy_with_logits(logits.float(), y.float()).backward()
    sync(device)
    reset_vram(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        model.zero_grad(set_to_none=True)
        logits, _, res_star, stats = forward_deq_2A(
            model, A, U, k_max=k_max, tol_q=tol_q, tol_r=tol_r, gmres_iter=gmres_iter
        )
        F.binary_cross_entropy_with_logits(logits.float(), y.float()).backward()
    sync(device)
    deq_ms = (time.perf_counter() - t0) * 1000.0 / iters
    deq_vram = peak_vram_mb(device)

    res_norm = res_star.float().flatten(1).norm(dim=-1).mean().item()
    gmres_res = stats["rel_res"] if stats["rel_res"] is not None else float("inf")
    k_used = int(stats["k_used"]) if stats["k_used"] is not None else k_max
    grads_finite = all(
        torch.isfinite(p.grad).all().item() for p in model.R_phi.parameters() if p.grad is not None
    )

    gmres_thresh = 2e-2 if dtype == torch.bfloat16 else 1e-3
    passed = gram_finite and grads_finite and (ls_max_abs < 50.0) and (gmres_res < gmres_thresh)

    result = {
        "n": n_total,
        "params_m": n_params / 1e6,
        "gram_ms": gram_ms,
        "gram_vram": gram_vram,
        "ls_mean": ls_mean,
        "ls_max_abs": ls_max_abs,
        "deq_ms": deq_ms,
        "deq_vram": deq_vram,
        "k_used": k_used,
        "res_norm": res_norm,
        "gmres_res": gmres_res,
        "passed": passed,
    }

    del model, A, U, y, zeta, sigma, log_s, L_c, logits, res_star
    reset_vram(device)
    return result


def main():
    parser = argparse.ArgumentParser(description="DLLR Scale Stress-Test (n=2048..8192)")
    parser.add_argument("--dims", type=int, nargs="+", default=[2048, 4096, 8192])
    parser.add_argument("--num-nodes", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--k-sketch", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--t-probe", type=int, default=8)
    parser.add_argument("--tau", type=int, default=8)
    parser.add_argument("--k-max", type=int, default=64)
    parser.add_argument("--gmres-iter", type=int, default=30)
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    print(
        f"[Phase 2B Scale Stress-Test] device={device} | dtype={args.dtype} | "
        f"B={args.batch_size} | k_sketch={args.k_sketch} (chunk={args.chunk_size}) | "
        f"t={args.t_probe}, tau={args.tau}, k_max={args.k_max}"
    )
    print("-" * 114)
    print(
        f"{'n':>6} | {'Params':>7} | {'1A+1C ms':>9} | {'1A VRAM':>8} | {'log_s':>7} | "
        f"{'DEQ ms':>8} | {'DEQ VRAM':>8} | {'K':>3} | {'||R*||':>8} | {'GMRES':>8} | {'Status'}"
    )
    print("-" * 114)

    all_passed = True
    for n in args.dims:
        r = benchmark_single_scale(
            n_total=n,
            num_nodes=args.num_nodes,
            batch_size=args.batch_size,
            k_sketch=args.k_sketch,
            chunk_size=args.chunk_size,
            t_probe=args.t_probe,
            tau=args.tau,
            k_max=args.k_max,
            gmres_iter=args.gmres_iter,
            warmup=2,
            iters=5,
            device=device,
            dtype=dtype,
        )
        all_passed = all_passed and r["passed"]
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"{r['n']:6d} | {r['params_m']:6.2f}M | {r['gram_ms']:8.1f}  | {r['gram_vram']:6.0f}MB | "
            f"{r['ls_mean']:7.3f} | {r['deq_ms']:7.1f}  | {r['deq_vram']:6.0f}MB | "
            f"{r['k_used']:3d} | {r['res_norm']:8.2e} | {r['gmres_res']:8.2e} | {status}"
        )

    print("-" * 114)
    print(f"[Phase 2B] OVERALL RESULT: {'PASS' if all_passed else 'FAIL'}")
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()