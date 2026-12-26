"""Follow-up to the Arm C probe (exploratory, no training): is the cut_path failure about
reachability, or about a node that has lost its only incoming edge?

Reading fixed before running (see docs/phase1a_arm_c_probe_plan.md, follow-up section):
  cut_neg  unreachable examples; cut one edge t hops upstream of the destination inside the
           destination's own cycle, which holds no source. Still unreachable.
  cut_pos  reachable examples; cut the path edge t hops upstream of the destination.
If accuracy on cut_neg is within 0.10 of cut_pos (both low), the model answers "reachable"
whenever a headless chain leads to the destination: an artefact of an unseen node type, and
cut_path says nothing about reachability. If cut_neg >= 0.90 while cut_pos stays low, the
model ignores a broken path and does not follow reachability.

  python -B -m diagnostics.phase1a_arm_c_cut_followup --runs runs/sweep_v1 --out runs/sweep_v1_probe
"""
import argparse
import json
from pathlib import Path

import torch

from dllr.benchmarks import shortest_hops
from dllr.core import FactoredLoopedReasoner
from dllr.phase1a_splits import make_split
from diagnostics.phase1a_arm_c_probe import U_of, rollout, to_dev

KS = (1, 2, 3, 4, 5, 6, 8, 10, 14, 20)


def build(batch, gen):
    base = make_split(batch, 42, 2, 6, "cycles", "neutral", gen)
    A = base["adj"].clone()
    t_up = torch.zeros(len(A), dtype=torch.long)
    for i in range(len(A)):
        pred = A[i].argmax(0)
        d = int(base["dst"][i, :, 0].argmax())
        depth = int(base["depth"][i])
        t = int(torch.randint(1, (depth if depth else 6) + 1, (1,), generator=gen))
        v = d
        for _ in range(t):
            u, v = int(pred[v]), int(pred[v])
        A[i, v, int(base["adj"][i, v].argmax())] = 0      # edge leaving the node t hops upstream
        t_up[i] = t
    out = dict(base, adj=A)
    assert not shortest_hops(A, U_of(out)).any()           # every example is now unreachable
    out["was_reachable"], out["t_up"] = base["y"].clone(), t_up
    out["y"] = torch.zeros_like(base["y"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=["c", "a", "b_fp"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(24)))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=512)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    b = to_dev(build(args.batch, torch.Generator().manual_seed(20261227)), args.device)
    pos, t_up = b["was_reachable"] > 0, b["t_up"]
    with (args.out / "cut_followup.jsonl").open("w") as f:
        for arm in args.arms:
            for seed in args.seeds:
                run = args.runs / f"arm_{arm}_s{seed}"
                ckpt = max(run.glob("weights_step*.pt"), key=lambda q: int(q.stem.split("step")[1]))
                model = FactoredLoopedReasoner()
                model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["weights"])
                model.to(args.device).eval()
                lg = rollout(model, b, 20)[0]
                says_no = (lg <= 0) & torch.isfinite(lg)          # correct answer is "unreachable"
                rec = dict(arm=arm, seed=seed, exploratory=True,
                           cut_pos={str(k): float(says_no[k][pos].float().mean()) for k in KS},
                           cut_neg={str(k): float(says_no[k][~pos].float().mean()) for k in KS},
                           cut_pos_K20_by_t={str(t): float(says_no[20][pos & (t_up == t)].float().mean())
                                             for t in range(1, 7) if (pos & (t_up == t)).any()},
                           cut_neg_K20_by_t={str(t): float(says_no[20][~pos & (t_up == t)].float().mean())
                                             for t in range(1, 7) if (~pos & (t_up == t)).any()})
                f.write(json.dumps(rec) + "\n")
                print(f"arm_{arm} s{seed}: K20 acc cut_pos={rec['cut_pos']['20']:.2f} cut_neg={rec['cut_neg']['20']:.2f}", flush=True)


if __name__ == "__main__":
    main()
