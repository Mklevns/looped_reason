"""Exploratory probe of saved sweep checkpoints (no training). See docs/phase1a_arm_c_probe_plan.md.

  python -B -m diagnostics.phase1a_arm_c_probe --runs runs/sweep_v1 --out runs/sweep_v1_probe \
      --arms c a b_fp --device cuda

Three parts, all on final-checkpoint weights:
  edits   edge edits that change or preserve reachability, shortcut set from the NEW label
  depth   accuracy by depth and step count with a neutral shortcut, plus a masked-source control
  trace   per-step state size, non-finite share, accuracy and flip rate up to 64 steps,
          in float32 and float64
Non-finite outputs are never counted as correct or as "not flipped".
"""
import argparse
import json
from pathlib import Path

import torch

from dllr.benchmarks import shortest_hops
from dllr.core import FactoredLoopedReasoner
from dllr.phase1a_audit_hook import weights_sha256
from dllr.phase1a_splits import build_phase1a_audit_splits, make_split, shortcut_values, source_masked

EDITS = ("cut_path", "join", "keep_cut", "keep_add")
MODES = ("normal", "neutral", "inverted")
DEPTHS = (2, 3, 4, 5, 6, 8, 10, 14, 20)
K_TRACE = 64


def U_of(b):
    return torch.cat([b["src"], b["dst"], b["shortcut"]], -1)


def with_mode(b, mode):
    out = dict(b)
    out["shortcut"] = shortcut_values(b["y"], mode)[:, None, None].expand(-1, b["adj"].size(1), 1).clone()
    return out


def edited_batches(base, gen):
    """Return {edit: batch} built from a neutral base batch (cycles family). Labels by BFS."""
    A0, src, dst, y0 = base["adj"].cpu(), base["src"].cpu(), base["dst"].cpu(), base["y"].cpu()
    n = A0.size(1)
    out = {e: A0.clone() for e in EDITS}
    r = lambda lo, hi: int(torch.randint(lo, hi + 1, (1,), generator=gen))
    for i in range(len(A0)):
        succ = A0[i].argmax(1)
        pred = A0[i].argmax(0)
        s, d = int(src[i, :, 0].argmax()), int(dst[i, :, 0].argmax())
        walk = lambda v, steps, nxt: [v := int(nxt[v]) for _ in range(steps)][-1] if steps else v
        comp_s, v = [s], int(succ[s])
        while v != s:
            comp_s.append(v)
            v = int(succ[v])
        other = [u for u in range(n) if u not in comp_s]
        if y0[i] > 0:
            depth = comp_s.index(d)
            p = comp_s[r(0, depth - 1)]                       # an edge on the only path
            out["cut_path"][i, p, succ[p]] = 0
            q = comp_s[r(depth, len(comp_s) - 1)]             # an edge after the destination
            out["keep_cut"][i, q, succ[q]] = 0
            u = other[r(0, len(other) - 1)]                   # chord in the other component
            out["keep_add"][i, u, walk(u, 2, succ)] = 1
        else:
            total = r(2, 6)                                   # bridge giving a path of `total` hops
            j = r(0, total - 1)
            out["join"][i, walk(s, j, succ), walk(d, total - 1 - j, pred)] = 1
            q = comp_s[r(0, len(comp_s) - 1)]
            out["keep_cut"][i, q, succ[q]] = 0
            u = comp_s[r(0, len(comp_s) - 1)]                 # chord inside the source component
            out["keep_add"][i, u, walk(u, 2, succ)] = 1
    batches = {}
    for e, A in out.items():
        hops = shortest_hops(A, U_of({**base, "adj": A, "src": src, "dst": dst, "shortcut": base["shortcut"].cpu()}))
        y = (hops > 0).float()
        keep = torch.ones(len(A), dtype=torch.bool)
        if e == "cut_path":
            keep = y0 > 0
            assert not y[keep].any()
        elif e == "join":
            keep = y0 == 0
            assert y[keep].all()
        else:
            assert torch.equal(y, y0)
        batches[e] = {"adj": A[keep], "src": src[keep], "dst": dst[keep], "y": y[keep],
                      "depth": hops[keep].float(), "orig_index": keep.nonzero()[:, 0]}
    return batches


@torch.no_grad()
def rollout(model, b, k_max, dtype=torch.float32):
    """Logits after 0..k_max steps (K+1, B) and per-step per-example state and step RMS."""
    A, U = b["adj"].to(dtype), U_of(b).to(dtype)
    X = torch.tanh(model.enc(U))
    logits, state, step = [model.readout(X, U)], [X.pow(2).mean((1, 2)).sqrt()], []
    for _ in range(k_max):
        Xn = model.step(X, A, U)[0]
        step.append((Xn - X).pow(2).mean((1, 2)).sqrt())
        X = Xn
        logits.append(model.readout(X, U))
        state.append(X.pow(2).mean((1, 2)).sqrt())
    return torch.stack(logits), torch.stack(state), torch.stack(step)


def acc(logit, y):
    """Accuracy with non-finite outputs counted as wrong."""
    ok = torch.isfinite(logit)
    return float((((logit > 0).float() == y) & ok).float().mean())


def to_dev(b, device):
    return {k: v.to(device) for k, v in b.items()}


def probe(model, device, edits, base, depth_batches, id_modes):
    rec = {"edits": {}, "depth": {}, "trace": {}}
    base_logit = rollout(model, to_dev(base, device), 20)[0]
    for e, eb in edits.items():
        rec["edits"][e] = {"n": int(len(eb["y"]))}
        for mode in MODES:
            b = to_dev(with_mode(eb, mode), device)
            lg = rollout(model, b, 20)[0]
            cell = {"acc_K8": acc(lg[8], b["y"]), "acc_K20": acc(lg[20], b["y"]),
                    "nonfinite_K20": float((~torch.isfinite(lg[20])).float().mean())}
            if mode == "neutral" and e.startswith("keep"):
                same = (lg[20] > 0) == (base_logit[20][b["orig_index"]] > 0)
                cell["same_answer_as_unedited_K20"] = float(same.float().mean())
            rec["edits"][e][mode] = cell
    for d, b in depth_batches.items():
        b = to_dev(b, device)
        lg = rollout(model, b, K_TRACE)[0]
        lgm = rollout(model, to_dev(source_masked(b), device), 20)[0]
        rec["depth"][str(d)] = {"acc_by_K": [acc(lg[k], b["y"]) for k in range(K_TRACE + 1)],
                                "nonfinite_by_K": [float((~torch.isfinite(lg[k])).float().mean())
                                                   for k in range(K_TRACE + 1)],
                                "acc_source_masked_K20": acc(lgm[20], b["y"])}
    for mode, b in id_modes.items():
        b = to_dev(b, device)
        for name, dtype in (("float32", torch.float32), ("float64", torch.float64)):
            m = model.double() if dtype == torch.float64 else model.float()
            lg, state, step = rollout(m, b, K_TRACE, dtype)
            twin = dict(b)
            twin["shortcut"] = -b["shortcut"]
            lt = rollout(m, twin, K_TRACE, dtype)[0]
            both = torch.isfinite(lg) & torch.isfinite(lt)
            flips = ((lg > 0) != (lt > 0)) & both
            bad = ~torch.isfinite(state)
            first_bad = next((k for k in range(K_TRACE + 1) if bad[k].any()), None)
            ref = state[8].max()
            first_big = next((k for k in range(9, K_TRACE + 1)
                              if bad[k].any() or state[k].max() > 10 * ref), None)
            ratio = (step[1:] / step[:-1].clamp_min(1e-30))
            tail = ratio[39:][torch.isfinite(ratio[39:])]
            rec["trace"][f"{mode}/{name}"] = {
                "acc_by_K": [acc(lg[k], b["y"]) for k in range(K_TRACE + 1)],
                "nonfinite_share_by_K": [float(bad[k].float().mean()) for k in range(K_TRACE + 1)],
                "state_rms_median_by_K": [float(state[k].nan_to_num(float("inf")).median()) for k in range(K_TRACE + 1)],
                "state_rms_max_by_K": [float(state[k].nan_to_num(float("inf")).max()) for k in range(K_TRACE + 1)],
                "step_rms_median_by_K": [float(step[k].nan_to_num(float("inf")).median()) for k in range(K_TRACE)],
                "flip_among_finite_by_K": [float(flips[k].sum() / both[k].sum().clamp_min(1)) for k in range(K_TRACE + 1)],
                "finite_pairs_by_K": [int(both[k].sum()) for k in range(K_TRACE + 1)],
                "first_nonfinite_K": first_bad, "first_10x_growth_K": first_big,
                "step_ratio_median_K40_64": float(tail.median()) if len(tail) else None,
                "acc_K8": acc(lg[8], b["y"]), "acc_K20": acc(lg[20], b["y"]),
                "acc_before_first_nonfinite": acc(lg[first_bad - 1], b["y"]) if first_bad else None}
        model.float()
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=["c", "a", "b_fp"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(24)))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--probe-seed", type=int, default=20261226)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(args.probe_seed)
    base = make_split(args.batch, 42, 2, 6, "cycles", "neutral", gen)
    edits = edited_batches(base, gen)
    depth_batches = {d: make_split(args.batch // 2, 42, d, d, "cycles", "neutral", gen) for d in DEPTHS}
    id_modes = {m: b for n, m, b in build_phase1a_audit_splits(args.batch, 42, "cpu", modes=("normal", "neutral"))
                if n == "id"}
    out_file = args.out / "probe.jsonl"
    done = set()
    if out_file.exists():
        done = {(r["arm"], r["seed"]) for r in map(json.loads, out_file.read_text().splitlines())}
    for arm in args.arms:
        for seed in args.seeds:
            if (arm, seed) in done:
                continue
            run = args.runs / f"arm_{arm}_s{seed}"
            ckpt = max(run.glob("weights_step*.pt"), key=lambda f: int(f.stem.split("step")[1]))
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
            model = FactoredLoopedReasoner()
            model.load_state_dict(saved["weights"])
            digest = weights_sha256(model)
            model.to(args.device).eval()
            rec = dict(arm=arm, seed=seed, checkpoint=str(ckpt), weights_sha256=digest,
                       probe_seed=args.probe_seed, exploratory=True,
                       **probe(model, args.device, edits, base, depth_batches, id_modes))
            with out_file.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            e, t = rec["edits"], rec["trace"]["neutral/float32"]
            print(f"arm_{arm} s{seed}: neutral K20 cut={e['cut_path']['neutral']['acc_K20']:.2f} "
                  f"join={e['join']['neutral']['acc_K20']:.2f} keep_cut={e['keep_cut']['neutral']['acc_K20']:.2f} "
                  f"keep_add={e['keep_add']['neutral']['acc_K20']:.2f} | depth4 K3/K4={rec['depth']['4']['acc_by_K'][3]:.2f}/"
                  f"{rec['depth']['4']['acc_by_K'][4]:.2f} | first nonfinite K={t['first_nonfinite_K']} "
                  f"(f64 {rec['trace']['neutral/float64']['first_nonfinite_K']})", flush=True)


if __name__ == "__main__":
    main()
