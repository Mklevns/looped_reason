"""Core DLLR modules: Factored P_psi * R_phi Reasoner, 1A Contraction, 2A DEQ, 3B Halting."""

import math
from typing import Callable, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class LogicResidualRPhi(nn.Module):
    """
    R_phi(X, A, U): Defines WHAT a valid solution is.
    Uses standard LayerNorm (for radial scale-invariance) + dense input injection u_proj(U)
    so ||X*|| stays O(1) at any scale n=512..8192 and DEQ receives direct input-projection grads.
    """

    def __init__(self, d_latent: int = 32, d_in: int = 3):
        super().__init__()
        self.u_proj = nn.Linear(d_in, d_latent)
        self.msg = nn.Linear(d_latent, d_latent)
        self.norm = nn.LayerNorm(d_latent)
        self.mlp = nn.Sequential(
            nn.Linear(d_latent * 2 + d_in, d_latent * 2),
            nn.SiLU(),
            nn.Linear(d_latent * 2, d_latent),
        )

    def forward(self, X: torch.Tensor, A: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        agg = torch.bmm(A.transpose(1, 2), self.msg(X))
        # Compute LayerNorm in fp32 then cast back so CUDA bf16 JVP tangents don't stay fp32
        x_norm = F.layer_norm(
            X.float(),
            self.norm.normalized_shape,
            self.norm.weight.float() if self.norm.weight is not None else None,
            self.norm.bias.float() if self.norm.bias is not None else None,
            self.norm.eps,
        ).to(X.dtype)
        h = torch.cat([x_norm, agg, U], dim=-1)
        u_inj = torch.tanh(self.u_proj(U))
        return X - (u_inj + self.mlp(h))


class InvertiblePreconditionerPPsi(nn.Module):
    """
    P_psi(X): Strictly positive-definite (invertible) Diagonal + Low-Rank stepper.
    P_psi(X) v = diag(d(X)) v + L(X) (L(X)^T v), with d(X) > 0.
    """

    def __init__(self, d_latent: int = 32, rank: int = 4):
        super().__init__()
        self.rank = rank
        self.diag_net = nn.Sequential(
            nn.Linear(d_latent, d_latent),
            nn.SiLU(),
            nn.Linear(d_latent, d_latent),
        )
        self.lowrank_net = nn.Linear(d_latent, d_latent * rank)

    def forward(self, X: torch.Tensor, R_val: torch.Tensor) -> torch.Tensor:
        B, V, D = X.shape
        d = 0.05 + 1.45 * torch.sigmoid(self.diag_net(X))
        L = torch.tanh(self.lowrank_net(X)).view(B, V, D, self.rank) * (0.1 / math.sqrt(D))
        diag_term = d * R_val
        Lt_r = torch.einsum("bvdr,bvd->bvr", L, R_val)
        lr_term = torch.einsum("bvdr,bvr->bvd", L, Lt_r)
        return diag_term + lr_term


class FactoredLoopedReasoner(nn.Module):
    """Stationary looped latent Reasoner with P_psi * R_phi split and 3B Banach halting."""

    def __init__(self, d_in: int = 3, d_latent: int = 32, rank: int = 4, alpha: float = 0.5):
        super().__init__()
        self.d_latent = d_latent
        self.alpha = alpha
        self.enc = nn.Linear(d_in, d_latent)
        self.R_phi = LogicResidualRPhi(d_latent=d_latent, d_in=d_in)
        self.P_psi = InvertiblePreconditionerPPsi(d_latent=d_latent, rank=rank)
        self.log_metric = nn.Parameter(torch.zeros(d_latent))
        self.head = nn.Linear(d_latent, 1)

    def metric_diag(self) -> torch.Tensor:
        return F.softplus(self.log_metric) + 0.05

    def step(
        self, X: torch.Tensor, A: torch.Tensor, U: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        res = self.R_phi(X, A, U)
        update = self.P_psi(X, res)
        X_next = X - self.alpha * update
        return X_next, res

    def readout(self, X: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        dst_mask = U[..., 1:2]
        dst_state = (X * dst_mask).sum(dim=1)
        return self.head(dst_state).squeeze(-1)

    def forward_fixed_k(
        self, A: torch.Tensor, U: torch.Tensor, K: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        X = torch.tanh(self.enc(U))
        res = torch.zeros_like(X)
        for _ in range(K):
            X, res = self.step(X, A, U)
        return self.readout(X, U), X, res

    @torch.no_grad()
    def forward_banach_halting(
        self,
        A: torch.Tensor,
        U: torch.Tensor,
        k_max: int = 64,
        tol_q: float = 1e-2,
        tol_r: float = 5e-2,
        window: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """3B A Posteriori Banach Contraction-Based Halting."""
        B = A.size(0)
        device = A.device
        X = torch.tanh(self.enc(U))
        m_sqrt = self.metric_diag().sqrt().view(1, 1, -1)

        halted = torch.zeros(B, dtype=torch.bool, device=device)
        k_halt = torch.full((B,), k_max, dtype=torch.long, device=device)
        d_prev: Optional[torch.Tensor] = None
        ratio_hist = []

        for k in range(1, k_max + 1):
            X_next, res = self.step(X, A, U)
            diff_m = (X_next - X) * m_sqrt
            d_k = diff_m.flatten(1).norm(dim=-1)
            r_norm = res.flatten(1).norm(dim=-1)

            active_mask = (~halted).view(B, 1, 1)
            X = torch.where(active_mask, X_next, X)

            if d_prev is not None:
                ratio = d_k / d_prev.clamp_min(1e-8)
                ratio_hist.append(ratio)
                if len(ratio_hist) > window:
                    ratio_hist.pop(0)

                if len(ratio_hist) == window:
                    rho_hat = torch.stack(ratio_hist, dim=0).max(dim=0).values
                    banach_err = (rho_hat / (1.0 - rho_hat).clamp_min(1e-6)) * d_k
                    can_halt = (rho_hat < 0.99) & (banach_err <= tol_q) & (r_norm <= tol_r)
                    newly_halted = can_halt & (~halted)
                    k_halt = torch.where(newly_halted, torch.full_like(k_halt, k), k_halt)
                    halted = halted | newly_halted

            d_prev = d_k
            if halted.all():
                break

        return self.readout(X, U), k_halt, halted


def riemannian_contraction_loss(
    model: FactoredLoopedReasoner,
    X_det: torch.Tensor,
    A: torch.Tensor,
    U: torch.Tensor,
    rho_target: float = 0.88,
    power_iters: int = 10,
) -> Tuple[torch.Tensor, float]:
    """
    1A Riemannian contraction hinge loss on P_psi and metric M ONLY.
    R_phi parameters are temporarily frozen so contraction never smears logic.
    """
    X = X_det.detach().requires_grad_(True)
    m_sqrt = model.metric_diag().sqrt().view(1, 1, -1)
    m_inv_sqrt = m_sqrt.reciprocal()

    for p in model.R_phi.parameters():
        p.requires_grad_(False)

    X_next, _ = model.step(X, A, U)
    Y_m = X_next * m_sqrt

    v = torch.randn_like(X)
    v = v / v.flatten(1).norm(dim=-1).view(-1, 1, 1).clamp_min(1e-8)

    for _ in range(power_iters):
        u_tmp = (
            torch.autograd.grad(
                outputs=Y_m, inputs=X, grad_outputs=v, retain_graph=True, create_graph=False
            )[0]
            * m_inv_sqrt
        )
        v = u_tmp.detach()
        v = v / v.flatten(1).norm(dim=-1).view(-1, 1, 1).clamp_min(1e-8)

    jt_u = (
        torch.autograd.grad(
            outputs=Y_m, inputs=X, grad_outputs=v, retain_graph=True, create_graph=True
        )[0]
        * m_inv_sqrt
    )
    sigma_est = jt_u.flatten(1).norm(dim=-1)

    for p in model.R_phi.parameters():
        p.requires_grad_(True)

    loss_psi = F.relu(sigma_est - rho_target).pow(2).mean()
    return loss_psi, sigma_est.mean().item()


def batched_gmres(
    matvec_fn: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    max_iter: int = 35,
    tol: float = 1e-7,
) -> Tuple[torch.Tensor, float]:
    """Mixed-precision, rank-safe Batched Arnoldi / GMRES (bf16 matvec, fp32 Krylov & SVD solve)."""
    orig_shape = b.shape
    orig_dtype = b.dtype
    B = b.size(0)
    b_flat = b.float().reshape(B, -1)
    N = b_flat.size(1)

    beta = b_flat.norm(dim=-1)
    if beta.max().item() < 1e-12:
        return torch.zeros_like(b), 0.0

    Q = torch.zeros(max_iter + 1, B, N, device=b.device, dtype=torch.float32)
    H = torch.zeros(B, max_iter + 1, max_iter, device=b.device, dtype=torch.float32)
    active = beta > 1e-12
    Q[0] = torch.where(
        active.unsqueeze(-1),
        b_flat / beta.clamp_min(1e-12).unsqueeze(-1),
        torch.zeros_like(b_flat),
    )

    m_used = max_iter
    for j in range(max_iter):
        w = matvec_fn(Q[j].to(orig_dtype).view(orig_shape)).float().reshape(B, N)
        w = torch.where(active.unsqueeze(-1), w, torch.zeros_like(w))
        for i in range(j + 1):
            h_ij = (w * Q[i]).sum(dim=-1)
            H[:, i, j] = torch.where(active, h_ij, torch.zeros_like(h_ij))
            w = w - H[:, i, j].unsqueeze(-1) * Q[i]

        h_next = w.norm(dim=-1)
        H[:, j + 1, j] = torch.where(active, h_next, torch.zeros_like(h_next))
        still_active = active & (h_next > tol)
        Q[j + 1] = torch.where(
            still_active.unsqueeze(-1),
            w / h_next.clamp_min(1e-12).unsqueeze(-1),
            torch.zeros_like(w),
        )
        active = still_active
        if not active.any():
            m_used = j + 1
            break

    rhs = torch.zeros(B, m_used + 1, 1, device=b.device, dtype=torch.float32)
    rhs[:, 0, 0] = beta
    H_sub = H[:, : m_used + 1, :m_used]

    # Rank-safe SVD least squares (avoids CUDA gels degradation when batch items finish early)
    U_s, S_s, Vh_s = torch.linalg.svd(H_sub, full_matrices=False)
    thresh = 1e-10 * S_s[:, :1].clamp_min(1e-12)
    S_inv = torch.where(S_s > thresh, S_s.reciprocal(), torch.zeros_like(S_s))
    Ut_rhs = torch.bmm(U_s.transpose(1, 2), rhs).squeeze(-1)
    y = torch.bmm(Vh_s.transpose(1, 2), (S_inv * Ut_rhs).unsqueeze(-1)).squeeze(-1)

    x_flat = torch.einsum("bm,mbn->bn", y, Q[:m_used])
    x = x_flat.view(orig_shape).to(orig_dtype)

    res_norm = (matvec_fn(x).float().reshape(B, N) - b_flat).norm(dim=-1)
    rel_res = (res_norm / beta.clamp_min(1e-12)).mean().item()
    return x, rel_res


def forward_deq_2A(
    model: FactoredLoopedReasoner,
    A: torch.Tensor,
    U: torch.Tensor,
    k_max: int = 80,
    tol_q: float = 1e-5,
    tol_r: float = 1e-5,
    gmres_iter: int = 35,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Optional[float]]]:
    """2A Implicit-Function (DEQ) forward pass with bf16-safe GMRES backward hook."""
    k_used = k_max
    with torch.no_grad():
        X = torch.tanh(model.enc(U))
        for k in range(1, k_max + 1):
            X_next, res = model.step(X, A, U)
            diff_max = (X_next - X).float().flatten(1).norm(dim=-1).max().item()
            res_max = res.float().flatten(1).norm(dim=-1).max().item()
            X = X_next
            if diff_max < tol_q and res_max < tol_r:
                k_used = k
                break
        X_star = X

    X_star_in = X_star.detach().requires_grad_(True)
    X_out, res_star = model.step(X_star_in, A, U)
    gmres_stats: Dict[str, Optional[float]] = {"rel_res": None, "k_used": float(k_used)}

    def implicit_adjoint_hook(grad_out: torch.Tensor) -> torch.Tensor:
        def matvec(v: torch.Tensor) -> torch.Tensor:
            v_cast = v.to(X_out.dtype)
            (jt_v,) = torch.autograd.grad(
                outputs=X_out,
                inputs=X_star_in,
                grad_outputs=v_cast,
                retain_graph=True,
                create_graph=False,
            )
            return v_cast - jt_v

        mu, rel_res = batched_gmres(matvec, grad_out, max_iter=gmres_iter)
        gmres_stats["rel_res"] = rel_res
        return mu.to(grad_out.dtype)

    X_hooked = X_out.clone()
    if X_hooked.requires_grad:
        X_hooked.register_hook(implicit_adjoint_hook)

    logits = model.readout(X_hooked, U)
    return logits, X_hooked, res_star, gmres_stats


def forward_checkpointed_bptt(
    model: FactoredLoopedReasoner, A: torch.Tensor, U: torch.Tensor, K: int = 80
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact discrete gradient with O(1) per-step activation memory via checkpointing."""
    X = torch.tanh(model.enc(U))
    res = torch.zeros_like(X)
    for _ in range(K):
        X, res = checkpoint(model.step, X, A, U, use_reentrant=False)
    return model.readout(X, U), X, res
