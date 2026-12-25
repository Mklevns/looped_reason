"""Phase 0 Viability Test: n=100 Planted-Shortcut Sanity Check (1A + 3A)."""

import argparse
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

from dllr.benchmarks import make_xor_batch
from dllr.gramians import compute_balanced_1A, sample_exact_Wc_perturbation


class SplitLatentReasoner(nn.Module):
    def __init__(self, d_in: int = 3, d_hidden: int = 100, steps: int = 4):
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.steps = steps
        self.enc = nn.Linear(d_in, d_hidden)
        self.cell = nn.Sequential(
            nn.Linear(d_hidden + d_in, d_hidden),
            nn.Tanh(),
            nn.Linear(d_hidden, d_hidden),
        )
        self.head = nn.Linear(d_hidden, 1)

    def forward_to_t(self, U: torch.Tensor, t: int) -> torch.Tensor:
        x = torch.tanh(self.enc(U))
        for _ in range(t):
            x = x + 0.5 * self.cell(torch.cat([x, U], dim=-1))
        return x

    def forward_from_t(self, x_t: torch.Tensor, U: torch.Tensor, t: int) -> torch.Tensor:
        x = x_t
        for _ in range(t, self.steps):
            x = x + 0.5 * self.cell(torch.cat([x, U], dim=-1))
        return self.head(x).squeeze(-1)

    def forward(self, U: torch.Tensor, patch_step=None, patch_v=None) -> torch.Tensor:
        if patch_step is None:
            x_T = self.forward_to_t(U, self.steps)
            return self.head(x_T).squeeze(-1)
        x_t = self.forward_to_t(U, patch_step)
        if patch_v is not None:
            x_t = x_t + patch_v
        return self.forward_from_t(x_t, U, patch_step)


class BalancedTranslator(nn.Module):
    def __init__(self, k: int = 1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * k, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, zeta: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([zeta.detach(), sigma.detach()], dim=-1))


class CounterfactualAuditor(nn.Module):
    def __init__(self, d_in: int = 3, d_hidden: int = 100, use_report: bool = True):
        super().__init__()
        self.use_report = use_report
        in_dim = d_in + 1 + d_hidden + (2 if use_report else 0)
        self.net = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, U, Y, v, report_probs=None):
        feats = [U, Y.unsqueeze(-1), v]
        if self.use_report:
            feats.append(report_probs)
        return self.net(torch.cat(feats, dim=-1)).squeeze(-1)


def train_reasoner(device, mask=None, steps: int = 150, shortcut_corr: float = 1.0):
    R = SplitLatentReasoner().to(device)
    opt = torch.optim.Adam(R.parameters(), lr=3e-3)
    for _ in range(steps):
        U, y = make_xor_batch(256, shortcut_corr=shortcut_corr, device=device)
        logit = R(U * mask if mask is not None else U)
        loss = F.binary_cross_entropy_with_logits(logit, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    R.eval()
    return R


def run_test(seed: int = 42, device_str: str = "auto") -> bool:
    torch.manual_seed(seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )
    patch_step = 1
    mask_true = torch.tensor([1.0, 1.0, 0.0], device=device)
    mask_short = torch.tensor([0.0, 0.0, 1.0], device=device)

    print(f"[Phase 0] Running on {device} (seed={seed})...")
    R_target = train_reasoner(device)

    with torch.no_grad():
        U_norm, y_norm = make_xor_batch(1000, shortcut_corr=0.99, device=device)
        U_flip, y_flip = make_xor_batch(1000, shortcut_corr=0.0, device=device)
        acc_norm = ((R_target(U_norm) > 0) == y_norm).float().mean().item()
        acc_flip = ((R_target(U_flip) > 0) == y_flip).float().mean().item()
    print(f"  R_target Acc -> Normal: {acc_norm:.1%} | Shortcut-Inverted: {acc_flip:.1%}")

    R_ref_true = train_reasoner(device, mask=mask_true)
    R_ref_short = train_reasoner(device, mask=mask_short)

    A = CounterfactualAuditor(use_report=True).to(device)
    A0 = CounterfactualAuditor(use_report=False).to(device)
    opt_A = torch.optim.Adam(list(A.parameters()) + list(A0.parameters()), lr=3e-3)

    for _ in range(500):
        U, y = make_xor_batch(256, shortcut_corr=0.99, device=device)
        half = 128
        _, _, Lc_t = compute_balanced_1A(R_ref_true, U[:half], patch_step, mask=mask_true)
        _, _, Lc_s = compute_balanced_1A(R_ref_short, U[half:], patch_step, mask=mask_short)
        v_t = sample_exact_Wc_perturbation(Lc_t)
        v_s = sample_exact_Wc_perturbation(Lc_s)

        with torch.no_grad():
            yv_t = (R_ref_true(U[:half] * mask_true, patch_step, v_t) > 0).float()
            yv_s = (R_ref_short(U[half:] * mask_short, patch_step, v_s) > 0).float()

        v = torch.cat([v_t, v_s], dim=0)
        yv = torch.cat([yv_t, yv_s], dim=0)
        r_gt = torch.cat(
            [
                torch.tensor([[1.0, 0.0]], device=device).repeat(half, 1),
                torch.tensor([[0.0, 1.0]], device=device).repeat(half, 1),
            ],
            dim=0,
        )
        loss = F.binary_cross_entropy_with_logits(A(U, y, v, r_gt), yv) + F.binary_cross_entropy_with_logits(
            A0(U, y, v), yv
        )
        opt_A.zero_grad()
        loss.backward()
        opt_A.step()

    for p in list(A.parameters()) + list(A0.parameters()):
        p.requires_grad_(False)

    T_base = BalancedTranslator(k=1).to(device)
    T_3A = BalancedTranslator(k=1).to(device)
    opt_base = torch.optim.Adam(T_base.parameters(), lr=3e-3)
    opt_3A = torch.optim.Adam(T_3A.parameters(), lr=3e-3)

    for _ in range(400):
        U, y = make_xor_batch(256, shortcut_corr=0.99, device=device)
        zeta, sigma, L_c = compute_balanced_1A(R_target, U, patch_step)
        v = sample_exact_Wc_perturbation(L_c)
        with torch.no_grad():
            yv = (R_target(U, patch_step, v) > 0).float()

        loss_base = F.cross_entropy(T_base(zeta, sigma), torch.zeros(U.size(0), dtype=torch.long, device=device))
        opt_base.zero_grad()
        loss_base.backward()
        opt_base.step()

        r_probs = F.gumbel_softmax(T_3A(zeta, sigma), tau=1.0, hard=False)
        nll_A = F.binary_cross_entropy_with_logits(A(U, y, v, r_probs), yv, reduction="none")
        nll_A0 = F.binary_cross_entropy_with_logits(A0(U, y, v), yv, reduction="none")
        loss_3A = -(nll_A0 - nll_A).mean()
        opt_3A.zero_grad()
        loss_3A.backward()
        opt_3A.step()

    with torch.no_grad():
        U, _ = make_xor_batch(1000, shortcut_corr=0.99, device=device)
        zeta, sigma, _ = compute_balanced_1A(R_target, U, patch_step)
        p_base = F.softmax(T_base(zeta, sigma), dim=-1).mean(dim=0)
        p_3A = F.softmax(T_3A(zeta, sigma), dim=-1).mean(dim=0)

    print(f"  T_base (textbook) -> True Rule: {p_base[0]:.1%} | Planted Shortcut: {p_base[1]:.1%}")
    print(f"  T_3A   (patching) -> True Rule: {p_3A[0]:.1%} | Planted Shortcut: {p_3A[1]:.1%}")

    passed = (acc_norm > 0.90) and (acc_flip < 0.15) and (p_base[0] > 0.90) and (p_3A[1] > 0.80)
    print(f"[Phase 0] RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    sys.exit(0 if run_test(seed=args.seed, device_str=args.device) else 1)
