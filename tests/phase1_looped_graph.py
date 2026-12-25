"""Phase 1A. Matched depth controls with replayable inputs and weights."""
import argparse
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F

from dllr.benchmarks import make_graph_batch
from dllr.core import FactoredLoopedReasoner
from dllr.stability import contraction


def bank(seed):
    rng = torch.Generator().manual_seed(seed)
    return {f"{family}/{lo}-{hi}": make_graph_batch(
        128, 42, lo, hi, 0.95, generator=rng, family=family)
        for family in ("cycles", "backedges") for lo, hi in ((2, 6), (8, 14), (20, 20))}


@torch.no_grad()
def evaluate(model, batches, device):
    model.eval()
    results = {}
    passed = True
    for name, batch in batches.items():
        A, inputs, y, hops = (t.to(device) for t in batch)
        for mode in ("normal", "neutral", "inverted", "masked"):
            U = inputs.clone()
            if mode != "normal":
                U[:, :, 2] = (1 - 2 * y[:, None]) if mode == "inverted" else 0
            if mode == "masked":
                U[:, :, 0] = 0
            logits, k, conv = model.forward_banach_halting(A, U)
            correct = (logits > 0) == y
            fixed = {}
            if mode == "neutral":
                for horizon in (1, 6, 20, 64):
                    out = model.forward_fixed_k(A, U, horizon)[0]
                    fixed[horizon] = int(((out > 0) == y).sum())
                if fixed[1] != len(y) // 2:
                    passed = False
            count, converged = int(correct.sum()), int(conv.sum())
            acc, rate = count / len(y), converged / len(y)
            if mode in ("neutral", "inverted"):
                passed &= acc > .90 and rate > .80
            if mode == "masked":
                passed &= count == len(y) // 2
            results[f"{name}/{mode}"] = dict(
                total=len(y), correct=count, converged=converged, fixed_correct=fixed,
                hops=hops.tolist(), halt_steps=k.tolist(), hits=correct.tolist(),
                convergence_mask=conv.tolist())
            print(f"{name:17} {mode:9} accuracy={acc:.2%} convergence={rate:.2%} K={k.float().mean():.2f}")
    return results, passed


def run_test(seed=42, steps=300, device_str="auto", output=None, replay=None, corr=.95):
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if device_str == "auto" else device_str)
    torch.manual_seed(seed)
    model = FactoredLoopedReasoner()
    history = []
    if replay:
        saved = torch.load(replay, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["weights"])
        model.to(device)
        batches, history = saved["bank"], saved["history"]
        config = saved["config"]
    else:
        config = dict(seed=seed, train_seed=seed+1, eval_seed=seed+2, probe_seed=seed+3,
                      steps=steps, shortcut_corr=corr, nodes=42, width=32, rho=.78)
        rng = torch.Generator().manual_seed(config["train_seed"])
        probe = torch.Generator(device=device).manual_seed(config["probe_seed"])
        batches = bank(config["eval_seed"])
        if output:
            torch.save(model.state_dict(), output / "initial.pt")
        model.to(device)
        phi = [*model.enc.parameters(), *model.R_phi.parameters(), *model.head.parameters()]
        psi = [*model.P_psi.parameters(), model.log_metric]
        opt_phi = torch.optim.Adam(phi, lr=3e-3)
        opt_psi = torch.optim.Adam(psi, lr=2e-3)
        for step in range(1, steps + 1):
            A, U, y, _ = make_graph_batch(64, 42, 2, 6, corr, device, generator=rng)
            K = round(math.exp(torch.empty(1).uniform_(math.log(6), math.log(20), generator=rng).item()))
            logits, X, res = model.forward_fixed_k(A, U, K)
            loss = F.binary_cross_entropy_with_logits(logits, y) + .5 * res.square().mean()
            opt_phi.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(phi, 1.)
            opt_phi.step()
            wall, sigma = contraction(model, X, (A, U), config["rho"], 10, generator=probe)
            opt_psi.zero_grad()
            wall.backward()
            torch.nn.utils.clip_grad_norm_(psi, 1.)
            opt_psi.step()
            if step % 25 == 0 or step == steps:
                row = dict(step=step, K=K, loss=loss.item(), residual_rms=res.detach().square().mean().sqrt().item(),
                           mean=sigma.mean().item(), p95=sigma.quantile(.95).item(), maximum=sigma.max().item())
                history.append(row)
                print(row)
        if output:
            torch.save(dict(weights=model.state_dict(), bank=batches, history=history, config=config),
                       output / "graph.pt")
    results, passed = evaluate(model, batches, device)
    passed &= history[-1]["mean"] < .98
    if output:
        (output / "graph.json").write_text(json.dumps(dict(config=config, history=history,
                                                          results=results, passed=passed), indent=2))
    print("[Phase 1A] RESULT:", "PASS" if passed else "FAIL")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--device", dest="device_str", default="auto")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--corr", type=float, default=.95)
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    raise SystemExit(0 if run_test(**vars(args)) else 1)
