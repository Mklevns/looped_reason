"""1A balanced Gramian modes: exact (Phase 0) and rank-k sketched + 1C QR-discounted (Phase 2+)."""

from typing import Optional, Tuple
import math
import torch
from torch.func import jvp, vjp, vmap


# ==============================================================================
# Phase 0: Exact Full-Rank 1A Balanced Gramians (kept for backward compatibility)
# ==============================================================================
@torch.no_grad()
def compute_balanced_1A(
    reasoner,
    U: torch.Tensor,
    t: int,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = U.device
    U_eff = U * mask if mask is not None else U
    eye_in = torch.eye(reasoner.d_in, device=device, dtype=U.dtype)

    def single_sample_gramians(u_single: torch.Tensor):
        def prefix(u):
            return reasoner.forward_to_t(u, t)

        x_t_rep, L_c_T = vmap(lambda e: jvp(prefix, (u_single,), (e,)))(eye_in)
        x_t = x_t_rep[0]
        L_c = L_c_T.T  # [n, d_in]

        def suffix(x):
            return reasoner.forward_from_t(x, u_single, t)

        _, vjp_fn = vjp(suffix, x_t)
        (grad_x,) = vjp_fn(torch.ones((), device=device, dtype=U.dtype))
        L_o = grad_x.unsqueeze(-1)  # [n, 1]
        return x_t, L_c, L_o

    x_t, L_c, L_o = vmap(single_sample_gramians)(U_eff)
    delta_x = x_t - x_t.mean(dim=0, keepdim=True)

    M = torch.bmm(L_o.transpose(1, 2), L_c)
    P, S, _ = torch.linalg.svd(M, full_matrices=False)

    Lo_dx = torch.bmm(L_o.transpose(1, 2), delta_x.unsqueeze(-1))
    proj = torch.bmm(P.transpose(1, 2), Lo_dx).squeeze(-1)
    zeta = S.clamp_min(eps).rsqrt() * proj
    return zeta, S, L_c


def sample_exact_Wc_perturbation(L_c: torch.Tensor, scale: float = 0.5) -> torch.Tensor:
    """Exact/sketched on-manifold perturbation v = W_c^{1/2} * xi = L_c @ xi."""
    xi = torch.randn(L_c.size(0), L_c.size(2), 1, device=L_c.device, dtype=L_c.dtype)
    return scale * torch.bmm(L_c, xi).squeeze(-1)


# ==============================================================================
# Phase 2+: Rank-k Gaussian Sketched 1A + 1C QR-Discounted Stabilization
# Scales to n = 2048..8192 with O(n * k^2) QR cost and zero overflow.
# ==============================================================================
def compute_sketched_balanced_1A_1C(
    model,
    A: torch.Tensor,
    U: torch.Tensor,
    t: int,
    tau: int = 4,
    k_sketch: int = 32,
    gamma: float = 0.95,
    eps: float = 1e-6,
    chunk_size: Optional[int] = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Chunked, bf16-safe rank-k sketched 1A balanced Gramians + 1C QR-discounted stabilization.
    Model JVP/VJP passes run in model dtype (e.g., bf16); QR, SVD, and log_scale run in fp32.
    """
    B = U.size(0)
    device, dtype = U.device, U.dtype

    # 1. Controllability Factor L_c via Chunked Rank-k Gaussian JVP Sketch
    def prefix_fn(u_in: torch.Tensor) -> torch.Tensor:
        X = torch.tanh(model.enc(u_in))
        for _ in range(t):
            X, _ = model.step(X, A, u_in)
        return X

    with torch.no_grad():
        sketches = torch.randn(k_sketch, *U.shape, device=device, dtype=dtype) / math.sqrt(k_sketch)
        if chunk_size is None or chunk_size >= k_sketch:
            X_t_rep, L_c_raw = vmap(lambda s: jvp(prefix_fn, (U,), (s,)))(sketches)
            X_t = X_t_rep[0].detach()
        else:
            chunks = []
            X_t = None
            for start in range(0, k_sketch, chunk_size):
                s_chunk = sketches[start : start + chunk_size]
                x_rep, lc_chunk = vmap(lambda s: jvp(prefix_fn, (U,), (s,)))(s_chunk)
                if X_t is None:
                    X_t = x_rep[0].detach()
                chunks.append(lc_chunk.detach())
            L_c_raw = torch.cat(chunks, dim=0)

        n = X_t[0].numel()
        L_c = L_c_raw.reshape(k_sketch, B, n).permute(1, 2, 0).detach()  # [B, n, k_sketch]

    # 2. Forward rollout over observability window [t, t + tau]
    traj = [X_t]
    with torch.no_grad():
        X_cur = X_t
        for _ in range(tau):
            X_cur, _ = model.step(X_cur, A, U)
            traj.append(X_cur)

    # 3. 1C QR-Discounted Backward Square-Root Observability Propagation (fp32 QR)
    with torch.enable_grad():
        def local_readout_C(X_state: torch.Tensor) -> torch.Tensor:
            X_req = X_state.detach().requires_grad_(True)
            out = model.readout(X_req, U)
            (grad_x,) = torch.autograd.grad(out.float().sum(), X_req, create_graph=False)
            return grad_x.detach().float().reshape(B, 1, n)

        L_T = local_readout_C(traj[-1])  # [B, r, n] in fp32
        norm_init = L_T.flatten(1).norm(dim=-1, keepdim=True).clamp_min(eps)
        L_T = L_T / norm_init.unsqueeze(-1)
        log_scale = norm_init.log()

        for j in range(tau - 1, -1, -1):
            X_j = traj[j].detach().requires_grad_(True)
            X_next, _ = model.step(X_j, A, U)

            r = L_T.size(1)
            grad_out_batched = L_T.to(dtype).permute(1, 0, 2).reshape(r, *X_j.shape)
            (jt_L,) = torch.autograd.grad(
                outputs=X_next,
                inputs=X_j,
                grad_outputs=grad_out_batched,
                is_grads_batched=True,
                create_graph=False,
            )
            prop_T = gamma * jt_L.detach().float().reshape(r, B, n).permute(1, 0, 2)

            C_j = local_readout_C(traj[j])
            M_stack = torch.cat([C_j, prop_T], dim=1)  # fp32

            _, R = torch.linalg.qr(M_stack, mode="reduced")
            if R.size(1) > k_sketch:
                R = R[:, :k_sketch, :]

            step_norm = R.flatten(1).norm(dim=-1, keepdim=True).clamp_min(eps)
            L_T = R / step_norm.unsqueeze(-1)
            log_scale = log_scale + step_norm.log()

    L_o = L_T.transpose(1, 2)  # [B, n, r_o] in fp32

    # 4. Balanced SVD in fp32: L_o^T L_c = P Sigma Q^T
    delta_x = (X_t.float() - X_t.float().mean(dim=0, keepdim=True)).reshape(B, n, 1)
    M_bal = torch.bmm(L_o.transpose(1, 2), L_c.float())
    P, S, _ = torch.linalg.svd(M_bal, full_matrices=False)

    Lo_dx = torch.bmm(L_o.transpose(1, 2), delta_x)
    proj = torch.bmm(P.transpose(1, 2), Lo_dx).squeeze(-1)
    zeta = S.clamp_min(eps).rsqrt() * proj

    return zeta.detach(), S.detach(), log_scale.detach(), L_c.detach(), X_t