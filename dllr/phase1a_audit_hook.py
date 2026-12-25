"""Token-free Phase 1A audit hook: append-only JSONL records per (arm, split, checkpoint).

Schema follows the project spec (readout / halting / stability / faithfulness) with these
repairs relative to the first draft:

* sigma_max alternates J and J^T products (a J^T-only iteration is power iteration on J^T
  and converges to |lambda_max|, not sigma_max, so it hides non-normal amplification).
* rho_hat is the geometric mean of per-step growth factors of a normalised power iteration.
* kappa_S differentiates through the recurrence and is null when undefined.
* The twin run uses the same halting rule as the main run.
* Halting at exactly k_max counts as converged, not as a cap hit.
* corr_k_depth uses positives only (negatives have no depth) and is null when undefined.
* delta_swap is null when the twin leaves the shortcut unchanged (e.g. inverting a zero).
* bypass_gap = acc(x_K) - max(acc(x_0), acc(x_1)): one loop step cannot carry multi-hop
  reachability, so a one-step shortcut scores 0 here although acc(x_0) is at chance.
  The x_0-only version is kept as bypass_gap_x0.
* e_process: two one-sided e-processes against the flip-rate cap delta0 (certified below,
  certified above, or inconclusive) on this split's twins.

Undefined values are written as JSON null, never as 0.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

Batch = Dict[str, torch.Tensor]
StepFn = Callable[[torch.Tensor, Batch], torch.Tensor]


def _unit(t: torch.Tensor) -> torch.Tensor:
    return t / t.flatten(1).norm(dim=1).clamp_min(1e-30).view(-1, *([1] * (t.ndim - 1)))


def _norm(t: torch.Tensor) -> torch.Tensor:
    return t.flatten(1).norm(dim=1)


def pearson(x: torch.Tensor, y: torch.Tensor) -> Optional[float]:
    x, y = x.double().flatten(), y.double().flatten()
    if x.numel() < 2:
        return None
    xc, yc = x - x.mean(), y - y.mean()
    denom = xc.norm() * yc.norm()
    return None if denom.item() < 1e-12 else float((xc * yc).sum() / denom)


def metric_sigma_max(step: Callable[[torch.Tensor], torch.Tensor], x_state: torch.Tensor,
                     metric_diag: Optional[torch.Tensor] = None, iters: int = 20,
                     generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Per-sample sigma_max of B = M^(1/2) J M^(-1/2) at x_state by alternating B^T and B."""
    x = x_state.detach()
    s = (metric_diag.detach().sqrt().view(*([1] * (x.ndim - 1)), -1)
         if metric_diag is not None else torch.ones((), device=x.device, dtype=x.dtype))

    def B(v):
        return torch.func.jvp(step, (x,), (v / s,))[1] * s

    with torch.enable_grad():
        xr = x.clone().requires_grad_(True)
        y = step(xr)

        def Bt(u):
            return torch.autograd.grad(y, xr, u * s, retain_graph=True)[0] / s

        u = _unit(torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype))
        for _ in range(iters):
            v = _unit(Bt(u).detach())
            u = _unit(B(v).detach())
        sigma = _norm(Bt(u).detach())
    return sigma


def spectral_radius(step: Callable[[torch.Tensor], torch.Tensor], x_state: torch.Tensor,
                    iters: int = 60, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Per-sample rho(J) at x_state: geometric mean of growth over the last 2/3 of a
    normalised power iteration (robust to complex-conjugate dominant pairs)."""
    x = x_state.detach()
    v = _unit(torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype))
    logs = []
    for _ in range(iters):
        jv = torch.func.jvp(step, (x,), (v,))[1].detach()
        logs.append(_norm(jv).clamp_min(1e-30).log())
        v = _unit(jv)
    return torch.stack(logs[iters // 3:]).mean(0).exp()


def channel_sensitivity(init_state_fn, step_fn: StepFn, readout_fn, batch: Batch,
                        steps: Sequence[int]) -> List[Optional[float]]:
    """kappa_S(t) = |dy_t/dS| / (|dy_t/dS| + |dy_t/dA|), gradient taken through t loop steps.
    Scale dependent and saturating; secondary to delta_swap."""
    out: List[Optional[float]] = []
    with torch.enable_grad():
        b = dict(batch)
        b["shortcut"] = batch["shortcut"].detach().clone().requires_grad_(True)
        b["adj"] = batch["adj"].detach().clone().requires_grad_(True)
        x = init_state_fn(b)
        t_done = 0
        for t in sorted(steps):
            for _ in range(t - t_done):
                x = step_fn(x, b)
            t_done = t
            g_s, g_a = torch.autograd.grad(readout_fn(x, b).sum(), (b["shortcut"], b["adj"]),
                                           retain_graph=True, allow_unused=True)
            if g_s is None and g_a is None:
                out.append(None)
                continue
            n_s = 0.0 if g_s is None else g_s.float().norm().item()
            n_a = 0.0 if g_a is None else g_a.float().norm().item()
            out.append(None if not math.isfinite(n_s + n_a) or n_s + n_a < 1e-30
                       else n_s / (n_s + n_a))
    return out


@torch.no_grad()
def run_with_halting(init_state_fn, step_fn: StepFn, batch: Batch, k_max: int, tol_rms: float):
    """Iterate until the per-example RMS step is below tol_rms; halted examples are frozen.
    Returns final state, halt step (k_max if never), converged mask."""
    x = init_state_fn(batch)
    n = x.size(0)
    k_halt = torch.full((n,), k_max, dtype=torch.long, device=x.device)
    halted = torch.zeros(n, dtype=torch.bool, device=x.device)
    for t in range(1, k_max + 1):
        x_next = step_fn(x, batch)
        rms = (x_next - x).float().flatten(1).square().mean(1).sqrt()
        x = torch.where(halted.view(-1, *([1] * (x.ndim - 1))), x, x_next)
        newly = ~halted & (rms < tol_rms)
        k_halt[newly] = t
        halted |= newly
        if halted.all():
            break
    return x, k_halt, halted


def flip_e_process(flips: torch.Tensor, delta0: float = 0.05, alpha: float = 0.05,
                   bet_fraction: float = 0.5) -> Dict:
    """Two one-sided bounded-mean e-processes on twin flips Z_i against the cap delta0,
    over the twins in their stored order, each at level alpha/2 (threshold 2/alpha).

      invariance: H0 mu >= delta0, e_i = 1 + l_inv (delta0 - Z_i), l_inv = bet/(1 - delta0)
      violation:  H0 mu <= delta0, e_i = 1 + l_viol (Z_i - delta0), l_viol = bet/delta0

    Bets are fixed in advance (predictable). Status uses the running maximum, which is
    valid by Ville's inequality for independent twins on one fixed checkpoint."""
    z = flips.detach().double().flatten().cpu()
    l_inv, l_viol = bet_fraction / (1 - delta0), bet_fraction / delta0
    log_inv = torch.log1p(l_inv * (delta0 - z)).cumsum(0)
    log_viol = torch.log1p(l_viol * (z - delta0)).cumsum(0)
    thr = math.log(2 / alpha)
    below, above = bool(log_inv.max() >= thr), bool(log_viol.max() >= thr)
    status = ("certified_below_cap" if below and not above else
              "certified_above_cap" if above and not below else "inconclusive")
    return {"delta0": delta0, "alpha": alpha, "bet_fraction": bet_fraction, "n": int(z.numel()),
            "n_flips": int(z.sum()), "log_e_inv_final": float(log_inv[-1]),
            "log_e_inv_max": float(log_inv.max()), "log_e_viol_final": float(log_viol[-1]),
            "log_e_viol_max": float(log_viol.max()), "status": status}


def thesis_e_process(d_gated: Sequence[float], a_valid: Optional[Sequence[bool]] = None,
                     tau: float = 0.0, bet: float = 0.75, alpha: float = 0.05,
                     tau_refute: float = 0.20, bet_refute: float = 1.0,
                     b_meets_floor: bool = True, a_collapse_limit: float = 0.25) -> Dict:
    """Across-seed paired tests on d_s = delta_swap(A_s) - delta_swap(B_s), gated per seed,
    on the valid-A conditional estimand mu = E[d_gated | V_s = 1].

      support: H0 mu <= tau,        factor 1 + bet * V_s * (d_s - tau),               bet < 1/(1+tau)
      refute:  H0 mu >= tau_refute, factor 1 + bet_refute * V_s * (tau_refute - d_s), bet_refute < 1/(1-tau_refute)

    V_s = 0 (Arm A non-finite or at chance) gives factor 1 in both tests: no credit either
    way. The two nulls are disjoint, so each is run at the unsplit threshold 1/alpha.
    Crossings are recorded at the first seed where each running product reaches 1/alpha."""
    assert 0 <= bet < 1 / (1 + tau) and 0 <= bet_refute < 1 / (1 - tau_refute)
    a_valid = [True] * len(d_gated) if a_valid is None else list(a_valid)
    assert len(a_valid) == len(d_gated)
    thr, ls, lr, sup_at, ref_at = math.log(1 / alpha), 0.0, 0.0, None, None
    for s, (d, v) in enumerate(zip(d_gated, a_valid), 1):
        assert -1 <= d <= 1
        if v:
            ls += math.log1p(bet * (d - tau))
            lr += math.log1p(bet_refute * (tau_refute - d))
        if sup_at is None and ls >= thr:
            sup_at = s
        if ref_at is None and lr >= thr:
            ref_at = s
    sup, ref = sup_at is not None, ref_at is not None
    if sup and ref:
        verdict = "small_positive_effect" if b_meets_floor else "refuted"
    elif sup:
        verdict = "supported" if b_meets_floor else "inconclusive"
    elif ref:
        verdict = "refuted"
    else:
        verdict = "inconclusive"
    n = len(d_gated)
    collapsed = n - sum(a_valid)
    return {"verdict": verdict, "support_at": sup_at, "refute_at": ref_at, "log_e_support": ls,
            "log_e_refute": lr, "n_seeds": n, "n_a_collapsed": collapsed,
            "regime_miscalibrated": bool(n and collapsed / n > a_collapse_limit),
            "b_meets_floor": b_meets_floor}


def gated_difference(swap_a: float, swap_b: float, b_valid: bool) -> float:
    """d_s if B_s passed its capability gate, else min(0, d_s): a collapsed B earns no credit."""
    d = swap_a - swap_b
    return d if b_valid else min(0.0, d)


class Phase1AAuditHook:
    """Append-only JSONL logger for token-free Phase 1A shortcut and stability audits."""

    def __init__(self, output_path: str | Path, run_id: str, arm: str, seed: int):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id, self.arm, self.seed = run_id, arm, seed

    def log_checkpoint(self, step: int, splits: Iterable[Tuple[str, str, Batch]],
                       init_state_fn: Callable[[Batch], torch.Tensor], step_fn: StepFn,
                       readout_fn: Callable[[torch.Tensor, Batch], torch.Tensor],
                       twin_fn: Optional[Callable[[Batch], Batch]] = None,
                       metric_diag: Optional[torch.Tensor] = None, k_max: int = 64,
                       tol_rms: float = 1e-3, kappa_steps: Sequence[int] = (1, 2, 4, 8),
                       probe_seed: int = 0, delta0: float = 0.05, alpha: float = 0.05, extra: Optional[Dict] = None) -> List[Dict]:
        records: List[Dict] = []
        for split_name, shortcut_mode, batch in list(splits):
            y = batch["y"].float()
            device = y.device
            gen = torch.Generator(device=device).manual_seed(probe_seed)
            with torch.no_grad():
                x_init = init_state_fn(batch)
                acc_x0 = ((readout_fn(x_init, batch) > 0).float() == y).float().mean().item()
                acc_x1 = ((readout_fn(step_fn(x_init, batch), batch) > 0).float() == y).float().mean().item()
                x, k_halt, conv = run_with_halting(init_state_fn, step_fn, batch, k_max, tol_rms)
                logits = readout_fn(x, batch)
                preds = (logits > 0).float()
                acc_xk = (preds == y).float().mean().item()
                delta_swap = e_proc = flip_pos = flip_neg = None
                if twin_fn is not None:
                    twin = twin_fn(batch)
                    if not torch.equal(twin["shortcut"], batch["shortcut"]):
                        xt, _, _ = run_with_halting(init_state_fn, step_fn, twin, k_max, tol_rms)
                        flips = (readout_fn(xt, twin) > 0).float() != preds
                        delta_swap = flips.float().mean().item()
                        pos_mask = y > 0.5
                        flip_pos = flips[pos_mask].float().mean().item() if pos_mask.any() else None
                        flip_neg = flips[~pos_mask].float().mean().item() if (~pos_mask).any() else None
                        e_proc = flip_e_process(flips, delta0, alpha)
            finite = bool(torch.isfinite(x).all())
            single = lambda s: step_fn(s, batch)
            if finite:
                sigma = metric_sigma_max(single, x, metric_diag, generator=gen)
                rho = spectral_radius(single, x, generator=gen)
                kappas = channel_sensitivity(init_state_fn, step_fn, readout_fn, batch, kappa_steps)
            else:
                sigma = rho = torch.full((len(y),), float("nan"))
                kappas = [None] * len(kappa_steps)
            pos = y > 0.5
            # pre-convergence kappa: only probe steps earlier than the mean halt step
            k_mean = k_halt.float().mean().item()
            pre = [k for t, k in zip(sorted(kappa_steps), kappas) if k is not None and t < k_mean]
            sig_m, rho_m = sigma.mean().item(), rho.mean().item()
            rec = {
                "run_id": self.run_id, "arm": self.arm, "checkpoint_step": int(step),
                "seed": int(self.seed), "device": str(device), "split": split_name,
                "shortcut_mode": shortcut_mode, "n_samples": int(len(y)),
                "readout": {"acc_x0": acc_x0, "acc_xK": acc_xk, "acc_x1": acc_x1,
                            "bypass_gap": acc_xk - max(acc_x0, acc_x1),
                            "bypass_gap_x0": acc_xk - acc_x0,
                            "n_correct_xK": int((preds == y).sum())},
                "halting": {"conv_rate": conv.float().mean().item(),
                            "cap_hit_rate": 1.0 - conv.float().mean().item(),
                            "k_mean": k_mean, "k_max": k_max, "tol_rms": tol_rms,
                            "corr_k_depth": pearson(k_halt[pos], batch["depth"][pos]),
                            "nonfinite": not finite},
                "stability": {"sigma_max_metric": sig_m, "sigma_max_metric_max": sigma.max().item(),
                              "rho_hat": rho_m, "rho_hat_max": rho.max().item(),
                              "non_normality_ratio": sig_m / max(rho_m, 1e-8)},
                "faithfulness": {"delta_swap": delta_swap, "flip_rate_pos": flip_pos, "flip_rate_neg": flip_neg,
                                 "e_process": e_proc,
                                 "kappa_s_pre_conv": sum(pre) / len(pre) if pre else None,
                                 "kappa_s_steps": kappas, "kappa_probe_steps": list(sorted(kappa_steps))},
            }
            if extra:
                rec.update(extra)
            records.append(_clean(rec))
        with self.output_path.open("a", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, allow_nan=False) + "\n")
        return records


def _clean(obj):
    """Replace non-finite floats by None so the file is strict JSON."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def reasoner_fns(model):
    """Adapters for FactoredLoopedReasoner: batch {adj, src, dst, shortcut} -> U = [src, dst, S]."""
    def U(b):
        return torch.cat([b["src"], b["dst"], b["shortcut"]], dim=-1)

    def init_state(b):
        return torch.tanh(model.enc(U(b)))

    def step(x, b):
        return model.step(x, b["adj"], U(b))[0]

    def readout(x, b):
        return model.readout(x, U(b))

    return init_state, step, readout


def weights_sha256(model) -> str:
    """Device-independent identity of a checkpoint: SHA-256 over sorted state_dict entries."""
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        t = tensor.detach().cpu().contiguous()
        h.update(name.encode() + b"|" + str(t.dtype).encode() + b"|" + str(tuple(t.shape)).encode() + b"|")
        h.update(t.numpy().tobytes())
    return h.hexdigest()
