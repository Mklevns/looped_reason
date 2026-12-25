"""Phase 3: Verifier-backed Quiet 3-SAT Reasoner (P_psi * R_phi + 2B progress + Live 2A DEQ + 3B/Certified halting)."""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from dllr.core import InvertiblePreconditionerPPsi, batched_gmres


def rms_norm(t: torch.Tensor) -> torch.Tensor:
    """Scale-invariant per-sample RMS norm: ||t||_2 / sqrt(numel_per_sample)."""
    return t.float().flatten(1).pow(2).mean(dim=-1).sqrt()


# ==============================================================================
# 1. Quiet-Planted 3-SAT Generator & Exact Symbolic Verifier
# ==============================================================================
def make_quiet_3sat_batch(
    batch_size: int = 32,
    num_vars: int = 12,
    num_clauses: int = 42,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quiet-planted 3-SAT generator (P(1 true)=0.6, P(2 true)=0.3, P(3 true)=0.1).
    Expected (#aligned - #misaligned) = 0.6*(-1) + 0.3*(+1) + 0.1*(+3) = 0.0 exactly,
    eliminating literal-frequency majority-vote shortcuts.
    Returns: L_pos [B, C, V], L_neg [B, C, V], planted_sol [B, V] (for baseline audit only).
    """
    sol = torch.randint(0, 2, (batch_size, num_vars), device=device)
    L_pos = torch.zeros(batch_size, num_clauses, num_vars, device=device, dtype=dtype)
    L_neg = torch.zeros(batch_size, num_clauses, num_vars, device=device, dtype=dtype)

    u_k = torch.rand(batch_size, num_clauses, device=device)
    k_true = torch.where(u_k < 0.6, 1, torch.where(u_k < 0.9, 2, 3))
    c_idx = torch.arange(num_clauses, device=device).unsqueeze(-1).expand(-1, 3)

    for b in range(batch_size):
        s = sol[b]
        vs = torch.rand(num_clauses, num_vars, device=device).topk(3, dim=-1).indices
        s_vs = s[vs]
        pos_perm = torch.rand(num_clauses, 3, device=device).argsort(dim=-1)
        is_true = pos_perm < k_true[b].unsqueeze(-1)
        is_pos = is_true == (s_vs == 1)
        L_pos[b, c_idx[is_pos], vs[is_pos]] = 1.0
        L_neg[b, c_idx[~is_pos], vs[~is_pos]] = 1.0

    return L_pos, L_neg, sol.to(dtype)


def sat_verifier_metrics(
    logits: torch.Tensor,
    L_pos: torch.Tensor,
    L_neg: torch.Tensor,
    temp: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Differentiable MAX-SAT verifier energy + exact discrete symbolic verifier.
    Returns:
      smooth_energy: [B] mean clause violation probability in (0, 1) (0 iff crisp SAT)
      hard_sat_rate: [B] exact fraction of clauses satisfied by (logits > 0)
      solved:        [B] bool, True iff ALL clauses are satisfied (exact symbolic certificate)
    """
    logits_f = logits.float()
    Lp_f, Ln_f = L_pos.float(), L_neg.float()

    log_1mp = F.logsigmoid(-logits_f / temp)
    log_p = F.logsigmoid(logits_f / temp)
    log_viol = torch.bmm(Lp_f, log_1mp.unsqueeze(-1)) + torch.bmm(Ln_f, log_p.unsqueeze(-1))
    clause_viol = log_viol.squeeze(-1).exp()
    smooth_energy = clause_viol.mean(dim=-1)

    with torch.no_grad():
        x_hard = (logits_f > 0).float()
        true_lits = torch.bmm(Lp_f, x_hard.unsqueeze(-1)) + torch.bmm(Ln_f, (1.0 - x_hard).unsqueeze(-1))
        clause_sat = (true_lits.squeeze(-1) >= 0.5).float()
        hard_sat_rate = clause_sat.mean(dim=-1)
        solved = clause_sat.min(dim=-1).values > 0.5

    return smooth_energy, hard_sat_rate, solved


def verify_witness_with_z3(L_pos: torch.Tensor, L_neg: torch.Tensor, assignments: torch.Tensor) -> Optional[bool]:
    """Optional external Z3 cross-check of emitted witnesses (returns None if z3 is not installed)."""
    try:
        import z3
    except ImportError:
        return None

    Lp_cpu = L_pos.detach().cpu()
    Ln_cpu = L_neg.detach().cpu()
    asgn_cpu = (assignments.detach().cpu() > 0).tolist()

    B, C, V = Lp_cpu.shape
    for b in range(B):
        s = z3.Solver()
        zvars = [z3.Bool(f"x_{v}") for v in range(V)]
        for v, val in enumerate(asgn_cpu[b]):
            s.add(zvars[v] == bool(val))
        for c in range(C):
            lits = []
            for v in torch.nonzero(Lp_cpu[b, c] > 0.5, as_tuple=False).flatten().tolist():
                lits.append(zvars[v])
            for v in torch.nonzero(Ln_cpu[b, c] > 0.5, as_tuple=False).flatten().tolist():
                lits.append(z3.Not(zvars[v]))
            s.add(z3.Or(lits))
        if s.check() != z3.sat:
            return False
    return True


# ==============================================================================
# 2. Flip-Equivariant Factored P_psi * R_phi 3-SAT Reasoner
# ==============================================================================
class FlipEquivariantSATRPhi(nn.Module):
    """
    Bipartite factor-graph Logic Residual R_phi on unified state X: [B, V + C, D].
      - X[:, :V, :] = [h_pos, h_neg] (flip-equivariant variable latents)
      - X[:, V:, :] = clause latents
    Dense input injection U_inj keeps ||X*|| = O(1) and breaks symmetric SAT ambiguities.
    """

    def __init__(self, d_latent: int = 32):
        super().__init__()
        assert d_latent % 2 == 0, "d_latent must be even for flip-equivariant split."
        self.d_latent = d_latent
        self.d_half = d_latent // 2

        self.v2c_msg = nn.Linear(d_latent, d_latent)
        self.c_norm = nn.LayerNorm(d_latent)
        self.c_mlp = nn.Sequential(
            nn.Linear(d_latent * 2, d_latent * 2),
            nn.SiLU(),
            nn.Linear(d_latent * 2, d_latent),
        )

        self.c2v_msg = nn.Linear(d_latent, self.d_half)
        self.v_norm = nn.LayerNorm(self.d_half)
        self.v_mlp = nn.Sequential(
            nn.Linear(self.d_half * 4, d_latent * 2),
            nn.SiLU(),
            nn.Linear(d_latent * 2, self.d_half),
        )

    @staticmethod
    def _fp32_ln(x: torch.Tensor, ln_mod: nn.LayerNorm) -> torch.Tensor:
        return F.layer_norm(
            x.float(),
            ln_mod.normalized_shape,
            ln_mod.weight.float() if ln_mod.weight is not None else None,
            ln_mod.bias.float() if ln_mod.bias is not None else None,
            ln_mod.eps,
        ).to(x.dtype)

    def forward(
        self, X: torch.Tensor, L_pos: torch.Tensor, L_neg: torch.Tensor, U_inj: torch.Tensor
    ) -> torch.Tensor:
        V = L_pos.size(2)
        Xv, Xc = X[:, :V, :], X[:, V:, :]

        h_pos, h_neg = Xv.split(self.d_half, dim=-1)
        Xv_flip = torch.cat([h_neg, h_pos], dim=-1)

        # Variable -> Clause messages (normalized by 3 literals per clause)
        c_agg = (torch.bmm(L_pos, self.v2c_msg(Xv)) + torch.bmm(L_neg, self.v2c_msg(Xv_flip))) / 3.0
        Xc_norm = self._fp32_ln(Xc, self.c_norm)
        c_target = U_inj[:, V:, :] + self.c_mlp(torch.cat([Xc_norm, c_agg], dim=-1))

        # Clause -> Variable messages (degree-normalized)
        c_out = self.c2v_msg(Xc)
        deg_v = (L_pos.sum(dim=1) + L_neg.sum(dim=1)).clamp_min(1.0).unsqueeze(-1)
        m_pos = torch.bmm(L_pos.transpose(1, 2), c_out) / deg_v
        m_neg = torch.bmm(L_neg.transpose(1, 2), c_out) / deg_v

        # Symmetric variable half updates
        hp_n = self._fp32_ln(h_pos, self.v_norm)
        hn_n = self._fp32_ln(h_neg, self.v_norm)
        v_pos = self.v_mlp(torch.cat([hp_n, hn_n, m_pos, m_neg], dim=-1))
        v_neg = self.v_mlp(torch.cat([hn_n, hp_n, m_neg, m_pos], dim=-1))
        v_target = U_inj[:, :V, :] + torch.cat([v_pos, v_neg], dim=-1)

        return X - torch.cat([v_target, c_target], dim=1)


class FactoredSATReasoner(nn.Module):
    """Weight-tied P_psi * R_phi 3-SAT Reasoner generalizing across arbitrary (V, C)."""

    def __init__(self, d_latent: int = 32, rank: int = 4, alpha: float = 0.5, seed_dim: int = 4):
        super().__init__()
        self.d_latent = d_latent
        self.d_half = d_latent // 2
        self.alpha = alpha
        self.seed_dim = seed_dim

        self.R_phi = FlipEquivariantSATRPhi(d_latent=d_latent)
        self.P_psi = InvertiblePreconditionerPPsi(d_latent=d_latent, rank=rank)
        self.log_metric = nn.Parameter(torch.zeros(d_latent))
        self.head = nn.Linear(self.d_half, 1, bias=False)
        self.seed_proj = nn.Linear(seed_dim, d_latent, bias=False)

        with torch.no_grad():
            self.R_phi.c_mlp[-1].weight.mul_(0.5)
            self.R_phi.v_mlp[-1].weight.mul_(0.5)

    def metric_diag(self) -> torch.Tensor:
        return F.softplus(self.log_metric) + 0.05

    def sample_seed(self, B: int, V: int, C: int, device, dtype) -> torch.Tensor:
        return torch.randn(B, V + C, self.seed_dim, device=device, dtype=dtype)

    def encode_seed(self, z_seed: torch.Tensor) -> torch.Tensor:
        return 0.5 * torch.tanh(self.seed_proj(z_seed))

    def step(
        self, X: torch.Tensor, L_pos: torch.Tensor, L_neg: torch.Tensor, U_inj: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        res = self.R_phi(X, L_pos, L_neg, U_inj)
        upd = self.P_psi(X, res)
        return X - self.alpha * upd, res

    def readout_logits(self, X: torch.Tensor, num_vars: int) -> torch.Tensor:
        h_pos, h_neg = X[:, :num_vars, :].split(self.d_half, dim=-1)
        return (self.head(h_pos) - self.head(h_neg)).squeeze(-1)


# ==============================================================================
# 3. 1A Contraction, 2B Dense Progress Warmup, Live 2A DEQ, & 3B Certified Halting
# ==============================================================================
def riemannian_contraction_loss_sat(
    model: FactoredSATReasoner,
    X_det: torch.Tensor,
    L_pos: torch.Tensor,
    L_neg: torch.Tensor,
    U_inj_det: torch.Tensor,
    rho_target: float = 0.78,
    power_iters: int = 10,
    target: str = "psi",
) -> Tuple[torch.Tensor, float, float]:
    """
    1A Riemannian spectral hinge loss: max(0, sigma_max(M^{1/2} J M^{-1/2}) - rho_target)^2.
      - target="psi": freezes R_phi, backprops ONLY into P_psi + log_metric.
      - target="phi": freezes P_psi + log_metric, backprops ONLY into R_phi (bifurcation safety wall).
    """
    X = X_det.detach().requires_grad_(True)
    U_inj = U_inj_det.detach()

    if target == "psi":
        freeze_params = list(model.R_phi.parameters())
    elif target == "phi":
        freeze_params = list(model.P_psi.parameters()) + [model.log_metric]
    else:
        raise ValueError(f"Unknown target: {target}")

    prev_flags = [p.requires_grad for p in freeze_params]
    for p in freeze_params:
        p.requires_grad_(False)

    try:
        m_sqrt = model.metric_diag().sqrt().view(1, 1, -1)
        m_inv_sqrt = m_sqrt.reciprocal()
        X_next, _ = model.step(X, L_pos, L_neg, U_inj)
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
        loss = F.relu(sigma_est - rho_target).pow(2).mean()
        return loss, sigma_est.mean().item(), sigma_est.max().item()
    finally:
        for p, flag in zip(freeze_params, prev_flags):
            p.requires_grad_(flag)


def forward_warmup_2B_progress(
    model: FactoredSATReasoner,
    L_pos: torch.Tensor,
    L_neg: torch.Tensor,
    z_seed: torch.Tensor,
    K: int,
    tail_m: int = 4,
    temp: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Horizon-free checkpointed rollout with 2B dense verifier progress signals
    over the last `tail_m` steps (encourages monotone clause-violation descent).
    """
    C = L_pos.size(1)
    V = L_pos.size(2)
    U_inj = model.encode_seed(z_seed)
    X = U_inj.clone()
    res = torch.zeros_like(X)

    tail_start = max(0, K - tail_m)
    prog_terms = []
    e_prev = None

    for k in range(K):
        X, res = checkpoint(model.step, X, L_pos, L_neg, U_inj, use_reentrant=False)
        if k >= tail_start:
            logits_k = model.readout_logits(X, V)
            e_k, _, _ = sat_verifier_metrics(logits_k, L_pos, L_neg, temp=temp)
            v_k = torch.log1p(C * e_k)
            term = v_k.mean()
            if e_prev is not None:
                # 2B monotone progress penalty: penalize any step that increases verifier violations
                term = term + 0.5 * F.relu(v_k - e_prev).mean()
            prog_terms.append(term)
            e_prev = v_k.detach()

    logits_final = model.readout_logits(X, V)
    loss_2b = torch.stack(prog_terms).mean()
    return logits_final, X, res, U_inj, loss_2b


def forward_checkpointed_bptt_sat(
    model: FactoredSATReasoner,
    L_pos: torch.Tensor,
    L_neg: torch.Tensor,
    z_seed: torch.Tensor,
    K: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact checkpointed BPTT rollout (used to audit live 2A DEQ gradients)."""
    V = L_pos.size(2)
    U_inj = model.encode_seed(z_seed)
    X = U_inj.clone()
    res = torch.zeros_like(X)
    for _ in range(K):
        X, res = checkpoint(model.step, X, L_pos, L_neg, U_inj, use_reentrant=False)
    return model.readout_logits(X, V), X, res


def forward_deq_sat_2A(
    model: FactoredSATReasoner,
    L_pos: torch.Tensor,
    L_neg: torch.Tensor,
    z_seed: torch.Tensor,
    k_max: int = 64,
    tol_q_rms: float = 1e-4,
    tol_r_rms: float = 1e-4,
    gmres_iter: int = 35,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Optional[float]]]:
    """
    Live 2A DEQ Implicit Adjoint with RMS-normalized stopping (scale-invariant across V, C, bf16/fp32).
    Zero trajectory storage during the forward fixed-point solve.
    """
    V = L_pos.size(2)
    k_used = k_max
    with torch.no_grad():
        U_inj_ng = model.encode_seed(z_seed)
        X = U_inj_ng.clone()
        for k in range(1, k_max + 1):
            X_next, res = model.step(X, L_pos, L_neg, U_inj_ng)
            if rms_norm(X_next - X).max().item() < tol_q_rms and rms_norm(res).max().item() < tol_r_rms:
                X = X_next
                k_used = k
                break
            X = X_next
        X_star = X

    # Single differentiable step at X*
    U_inj = model.encode_seed(z_seed)
    X_star_in = X_star.detach().requires_grad_(True)
    X_out, res_star = model.step(X_star_in, L_pos, L_neg, U_inj)
    stats: Dict[str, Optional[float]] = {
        "rel_res": None,
        "k_used": float(k_used),
        "res_rms": rms_norm(res_star).mean().item(),
    }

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
        stats["rel_res"] = rel_res
        return mu.to(grad_out.dtype)

    X_hooked = X_out.clone()
    if X_hooked.requires_grad:
        X_hooked.register_hook(implicit_adjoint_hook)

    logits = model.readout_logits(X_hooked, V)
    return logits, X_hooked, res_star, U_inj, stats


@torch.no_grad()
def solve_with_certified_halting(
    model: FactoredSATReasoner,
    L_pos: torch.Tensor,
    L_neg: torch.Tensor,
    k_max: int = 96,
    restarts: int = 1,
    tol_q_rms: float = 2e-3,
    tol_r_rms: float = 5e-3,
    window: int = 5,
) -> Dict[str, torch.Tensor]:
    """
    Test-time solver combining:
      1) Exact Symbolic Verifier Early Exit (halts immediately when 0 clauses are violated)
      2) 3B RMS-Normalized Banach Contraction Halting
      3) Parallel latent seed restarts (continuous test-time search, keeping best/certified witness)
    """
    B, C, V = L_pos.shape
    device, dtype = L_pos.device, L_pos.dtype
    m_sqrt = model.metric_diag().sqrt().view(1, 1, -1)

    best_logits = torch.zeros(B, V, device=device, dtype=torch.float32)
    best_sat_rate = torch.full((B,), -1.0, device=device)
    best_solved = torch.zeros(B, dtype=torch.bool, device=device)
    best_k = torch.full((B,), k_max, dtype=torch.long, device=device)
    best_banach = torch.zeros(B, dtype=torch.bool, device=device)

    for _ in range(restarts):
        z_seed = model.sample_seed(B, V, C, device, dtype)
        U_inj = model.encode_seed(z_seed)
        X = U_inj.clone()

        halted = best_solved.clone()  # Skip formulas already certified by an earlier restart
        k_halt = torch.full((B,), k_max, dtype=torch.long, device=device)
        banach_conv = torch.zeros(B, dtype=torch.bool, device=device)
        solved_run = torch.zeros(B, dtype=torch.bool, device=device)
        d_prev: Optional[torch.Tensor] = None
        ratio_hist = []

        for k in range(1, k_max + 1):
            if halted.all():
                break

            X_next, res = model.step(X, L_pos, L_neg, U_inj)
            d_k = rms_norm((X_next - X) * m_sqrt)
            r_rms = rms_norm(res)

            active_mask = (~halted).view(B, 1, 1)
            X = torch.where(active_mask, X_next, X)

            # 1) Exact symbolic verifier check (instant proof-of-SAT early exit)
            logits_k = model.readout_logits(X, V).float()
            _, _, solved_k = sat_verifier_metrics(logits_k, L_pos, L_neg)
            newly_solved = solved_k & (~halted)

            # 2) 3B Banach contraction check (RMS-normalized)
            newly_banach = torch.zeros(B, dtype=torch.bool, device=device)
            if d_prev is not None:
                ratio_hist.append(d_k / d_prev.clamp_min(1e-8))
                if len(ratio_hist) > window:
                    ratio_hist.pop(0)
                if len(ratio_hist) == window:
                    rho_hat = torch.stack(ratio_hist, dim=0).max(dim=0).values
                    banach_err = (rho_hat / (1.0 - rho_hat).clamp_min(1e-6)) * d_k
                    can_halt = (rho_hat < 0.99) & (banach_err <= tol_q_rms) & (r_rms <= tol_r_rms)
                    newly_banach = can_halt & (~halted) & (~newly_solved)

            newly_halted = newly_solved | newly_banach
            k_halt = torch.where(newly_halted, torch.full_like(k_halt, k), k_halt)
            solved_run = solved_run | newly_solved
            banach_conv = banach_conv | newly_banach
            halted = halted | newly_halted
            d_prev = d_k

        logits_end = model.readout_logits(X, V).float()
        _, sat_rate_end, solved_end = sat_verifier_metrics(logits_end, L_pos, L_neg)

        # Keep witness if newly certified SAT or higher clause satisfaction than previous restarts
        improved = (~best_solved) & (solved_end | (sat_rate_end > best_sat_rate))
        best_logits = torch.where(improved.unsqueeze(-1), logits_end, best_logits)
        best_sat_rate = torch.where(improved, sat_rate_end, best_sat_rate)
        best_k = torch.where(improved, k_halt, best_k)
        best_banach = torch.where(improved, banach_conv | solved_end, best_banach)
        best_solved = best_solved | solved_end

    return {
        "logits": best_logits,
        "sat_rate": best_sat_rate,
        "solved": best_solved,
        "k_halt": best_k,
        "halted_clean": best_banach,
    }