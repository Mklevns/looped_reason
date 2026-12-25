"""Phase 1A step-1 audit: frozen baseline record plus shortcut-leak hypothesis tests.

Usage (from the suite root):
  python -B -m diagnostics.phase1a_leak_audit --device cpu --out runs/audit_step1

Never writes to existing run directories. Each experiment is one JSON record.
"""
import argparse
import json
import math
import platform
from pathlib import Path

import torch
import torch.nn.functional as F

from dllr.benchmarks import make_graph_batch
from dllr.core import FactoredLoopedReasoner
from dllr.stability import contraction
from tests.phase1_looped_graph import bank

MODES = ("normal", "neutral", "inverted", "masked")


def set_mode(inputs, y, mode):
    U = inputs.clone()
    if mode != "normal":
        U[:, :, 2] = (1 - 2 * y[:, None]) if mode == "inverted" else 0
    if mode == "masked":
        U[:, :, 0] = 0
    return U


def train(seed, corr, device, steps=300, k_range=(6, 20), hops=(2, 6), rho=.78):
    """Mirror of tests.phase1_looped_graph training with exposed K and hop ranges."""
    torch.manual_seed(seed)
    model = FactoredLoopedReasoner().to(device)
    rng = torch.Generator().manual_seed(seed + 1)
    probe = torch.Generator(device=device).manual_seed(seed + 3)
    phi = [*model.enc.parameters(), *model.R_phi.parameters(), *model.head.parameters()]
    psi = [*model.P_psi.parameters(), model.log_metric]
    opt_phi = torch.optim.Adam(phi, lr=3e-3)
    opt_psi = torch.optim.Adam(psi, lr=2e-3)
    history = []
    for step in range(1, steps + 1):
        A, U, y, _ = make_graph_batch(64, 42, hops[0], hops[1], corr, device, generator=rng)
        K = round(math.exp(torch.empty(1).uniform_(math.log(k_range[0]), math.log(k_range[1]),
                                                   generator=rng).item()))
        logits, X, res = model.forward_fixed_k(A, U, K)
        loss = F.binary_cross_entropy_with_logits(logits, y) + .5 * res.square().mean()
        opt_phi.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(phi, 1.)
        opt_phi.step()
        wall, sigma = contraction(model, X, (A, U), rho, 10, generator=probe)
        opt_psi.zero_grad()
        wall.backward()
        torch.nn.utils.clip_grad_norm_(psi, 1.)
        opt_psi.step()
        if step % 25 == 0 or step == steps:
            history.append(dict(step=step, K=K, loss=loss.item(), sigma_mean=sigma.mean().item(),
                                sigma_max=sigma.max().item(),
                                residual_rms=res.detach().square().mean().sqrt().item()))
    return model, history


def measure(model, batches, device, probe_seed=45):
    """Accuracy, halting, residual, step-ratio and local sigma for every band and mode."""
    model.eval()
    out = {}
    for name, batch in batches.items():
        A, inputs, y, hops = (t.to(device) for t in batch)
        for mode in MODES:
            U = set_mode(inputs, y, mode)
            with torch.no_grad():
                logits, k, conv = model.forward_banach_halting(A, U)
                fixed = {}
                for horizon in (1, 6, 20, 64):
                    lg, X, res = model.forward_fixed_k(A, U, horizon)
                    fixed[horizon] = int(((lg > 0) == y).sum())
                # state after 64 steps: residual norm and one-step movement ratio
                X63 = model.forward_fixed_k(A, U, 63)[1]
                X64, res64 = model.step(X63, A, U)
                X65, _ = model.step(X64, A, U)
                d1 = (X64 - X63).flatten(1).norm(dim=1)
                d2 = (X65 - X64).flatten(1).norm(dim=1)
                ratio = d2 / d1.clamp_min(1e-12)
                margin = logits * (2 * y - 1)
            gen = torch.Generator(device=device).manual_seed(probe_seed)
            _, sigma = contraction(model, X64, (A, U), .78, 20, generator=gen)
            out[f"{name}/{mode}"] = dict(
                total=len(y), correct=int(((logits > 0) == y).sum()), converged=int(conv.sum()),
                mean_halt_step=k.float().mean().item(), fixed_correct=fixed,
                rphi_norm_mean=res64.flatten(1).norm(dim=1).mean().item(),
                rphi_rms=res64.square().mean().sqrt().item(),
                step_norm_mean=d1.mean().item(),
                step_ratio_mean=ratio.mean().item(), step_ratio_max=ratio.max().item(),
                sigma_mean=sigma.mean().item(), sigma_p95=sigma.quantile(.95).item(),
                sigma_max=sigma.max().item(),
                state_norm_mean=X64.flatten(1).norm(dim=1).mean().item(),
                margin_mean=margin.mean().item())
    return out


def summary(metrics):
    """Mean accuracy per mode across the six bands, and per band for neutral/inverted."""
    s = {}
    for mode in MODES:
        rows = [v for k, v in metrics.items() if k.endswith("/" + mode)]
        s[mode] = sum(r["correct"] for r in rows) / sum(r["total"] for r in rows)
        s[mode + "_conv"] = sum(r["converged"] for r in rows) / sum(r["total"] for r in rows)
    return s


@torch.no_grad()
def feature_path_probe(model, batches, device):
    """Where does the shortcut bit enter? Flip channel 2 at the destination only,
    everywhere except the destination, or everywhere, and count logit sign flips.
    Also report accuracy after a single step (no multi-hop transport possible)."""
    model.eval()
    out = {}
    for name, batch in batches.items():
        A, U, y, _ = (t.to(device) for t in batch)
        dst = U[..., 1].bool()
        base = model.forward_fixed_k(A, U, 64)[0] > 0
        row = {}
        for label, mask in (("dst_only", dst), ("non_dst", ~dst), ("all", torch.ones_like(dst))):
            V = U.clone()
            V[..., 2] = torch.where(mask, -V[..., 2], V[..., 2])
            row["flip_" + label] = int(((model.forward_fixed_k(A, V, 64)[0] > 0) != base).sum())
        row["total"] = len(y)
        row["normal_acc_K1"] = int(((model.forward_fixed_k(A, U, 1)[0] > 0) == y).sum())
        row["follows_shortcut_K64"] = int((base == (U[:, 0, 2] > 0)).sum())
        out[name] = row
    return out


@torch.no_grad()
def depth_curve(model, device, seed=1234, k=64):
    """Neutral-shortcut accuracy and mean signed margin at each exact depth 2..20 (cycles)."""
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    out = {}
    for d in range(2, 21):
        A, U, y, _ = make_graph_batch(256, 42, d, d, .5, device, generator=rng)
        U[:, :, 2] = 0
        lg = model.forward_fixed_k(A, U, k)[0]
        out[d] = dict(acc=((lg > 0) == y).float().mean().item(),
                      pos_logit=lg[y == 1].mean().item(), neg_logit=lg[y == 0].mean().item())
    return out


def load(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = FactoredLoopedReasoner()
    model.load_state_dict(saved["weights"])
    return model.to(device), saved


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    p.add_argument("--only", nargs="*", default=None)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    env = dict(torch=torch.__version__, device=str(device), python=platform.python_version(),
               threads=torch.get_num_threads())

    def want(name):
        return args.only is None or name in args.only

    def save(name, record):
        record["env"] = env
        (args.out / f"{name}.json").write_text(json.dumps(record, indent=2))
        print("wrote", name, flush=True)

    # E0: frozen baseline from the saved weights and saved evaluation banks.
    if want("baseline"):
        rec = {}
        for run in ("paired", "randomized"):
            model, saved = load(args.runs / run / "graph.pt", device)
            m = measure(model, saved["bank"], device)
            rec[run] = dict(config=saved["config"], train_history=saved["history"], metrics=m,
                            summary=summary(m), feature_path=feature_path_probe(model, saved["bank"], device),
                            depth_curve=depth_curve(model, device))
        save("baseline", rec)

    # E1: training sampling. Same seeds, only the train-time shortcut correlation differs.
    if want("sampling"):
        rec = {}
        for seed in args.seeds:
            for corr in (.95, .5):
                model, hist = train(seed, corr, device)
                m = measure(model, bank(seed + 2), device)
                rec[f"seed{seed}/corr{corr}"] = dict(summary=summary(m), metrics=m, history=hist,
                                                     feature_path=feature_path_probe(model, bank(seed + 2), device),
                                                     depth_curve=depth_curve(model, device))
                print(seed, corr, rec[f"seed{seed}/corr{corr}"]["summary"], flush=True)
        save("sampling", rec)

    # E3: early-horizon loss weighting. corr fixed at .95; only the training horizon changes.
    if want("horizon"):
        rec = {}
        for seed in args.seeds:
            for kr in ((6, 6), (20, 20), (40, 40)):
                model, hist = train(seed, .95, device, k_range=kr)
                m = measure(model, bank(seed + 2), device)
                rec[f"seed{seed}/K{kr[0]}"] = dict(summary=summary(m), metrics=m, history=hist)
                print(seed, kr, rec[f"seed{seed}/K{kr[0]}"]["summary"], flush=True)
        save("horizon", rec)


if __name__ == "__main__":
    main()
