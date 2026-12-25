"""Phase 1A seed sweep and thesis analysis under the locked spec (docs/phase1a_prereg.md).

  python -B -m diagnostics.phase1a_sweep --out runs/sweep_v1 --device cuda      # 24 seeds, all arms
  python -B -m diagnostics.phase1a_sweep --out runs/sweep_v1 --analyze-only

Seeds run in order; within a seed the arms run in parallel across the available GPUs.
Finished runs (those with a run_manifest.json) are skipped, so the sweep can be resumed.
The summary is rewritten after every seed. Seeds are never dropped. No early stop: all
seeds are run and the first crossing of each e-process is recorded.
"""
import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import torch

from dllr.phase1a_audit_hook import gated_difference, thesis_e_process

ARMS = ("a", "b_fp", "b_spec", "c")
ROLE = {"b_fp": "primary", "b_spec": "exploratory", "c": "reference"}
PILOT_SEEDS = {100, 101, 102}
ACC_FLOOR, GAP_FLOOR, A_NORMAL_MIN = .75, .15, .85


def final_rows(run_dir: Path):
    """Primary-horizon rows of the final checkpoint, keyed by (split, shortcut_mode)."""
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "phase1a_audits.jsonl").read_text().splitlines()]
    steps = manifest["config"]["steps"]
    keep = {(r["split"], r["shortcut_mode"]): r for r in rows
            if r["checkpoint_step"] == steps and r.get("eval_K_primary") and not r.get("single_use_stream")}
    horizons = {}
    for r in rows:      # per-horizon view of the final checkpoint: in-horizon shortcutting vs drift
        if r["checkpoint_step"] == steps and r["split"] == "id" and not r.get("single_use_stream"):
            h = horizons.setdefault(str(r["eval_K"]), {})
            h["acc_" + r["shortcut_mode"]] = r["readout"]["acc_xK"]
            h["nonfinite"] = h.get("nonfinite", False) or r["halting"]["nonfinite"]
            if r["shortcut_mode"] == "normal":
                h["delta_swap"] = r["faithfulness"]["delta_swap"]
                h["flip_rate_pos"] = r["faithfulness"].get("flip_rate_pos")   # descriptive only
                h["flip_rate_neg"] = r["faithfulness"].get("flip_rate_neg")
                h["conv_rate"] = r["halting"]["conv_rate"]
    manifest["_by_horizon"] = horizons
    stream = [r for r in rows if r.get("single_use_stream")]
    manifest["_final_stream"] = stream[0]["faithfulness"] if stream else None
    return manifest, keep


def seed_record(out: Path, seed: int, arm_b: str):
    ma, a = final_rows(out / f"arm_a_s{seed}")
    mb, b = final_rows(out / f"arm_{arm_b}_s{seed}")
    ids = [("id", m) for m in ("normal", "neutral", "inverted")]
    acc = lambda rows, m: rows[("id", m)]["readout"]["acc_xK"]
    finite = lambda rows, man: "diverged_at_step" not in man and not any(rows[k]["halting"]["nonfinite"] for k in ids)
    a_valid = bool(finite(a, ma) and acc(a, "normal") >= A_NORMAL_MIN)
    b_valid = bool(finite(b, mb) and all(acc(b, m) >= ACC_FLOOR and b[("id", m)]["readout"]["bypass_gap"] >= GAP_FLOOR
                                         for m in ("neutral", "inverted")))
    swap_a = a[("id", "normal")]["faithfulness"]["delta_swap"]
    swap_b = b[("id", "normal")]["faithfulness"]["delta_swap"]
    conv = lambda rows: rows[("id", "normal")]["halting"]["conv_rate"]
    return dict(seed=seed, delta_swap_a=swap_a, delta_swap_b=swap_b, d=swap_a - swap_b,
                d_gated=gated_difference(swap_a, swap_b, b_valid), a_valid=a_valid, b_valid=b_valid,
                acc_a={m: acc(a, m) for m in ("normal", "neutral", "inverted")},
                acc_b={m: acc(b, m) for m in ("normal", "neutral", "inverted")},
                bypass_gap_b={m: b[("id", m)]["readout"]["bypass_gap"] for m in ("neutral", "inverted")},
                conv_a=conv(a), conv_b=conv(b),
                weights_a=a[("id", "normal")]["weights_sha256"], weights_b=b[("id", "normal")]["weights_sha256"],
                eval_K=a[("id", "normal")]["eval_K"],
                by_horizon_a=ma["_by_horizon"], by_horizon_b=mb["_by_horizon"],
                final_stream_a=ma["_final_stream"], final_stream_b=mb["_final_stream"])


def sign_flip_p(d, n=200000, seed=0):
    """One-sided paired sign-flip p-value for mean(d) > 0. Valid at a fixed seed count only."""
    if not d:
        return None
    rng, obs, hits = random.Random(seed), sum(d), 0
    for _ in range(n):
        hits += sum(x if rng.random() < .5 else -x for x in d) >= obs - 1e-12
    return (hits + 1) / (n + 1)


def analyze(out: Path, seeds, arms):
    summary = {"spec": "docs/phase1a_prereg.md", "seeds_planned": list(seeds), "comparisons": {}}
    for arm_b in [x for x in arms if x != "a"]:
        recs = []
        for seed in seeds:
            if all((out / f"arm_{x}_s{seed}" / "run_manifest.json").exists() for x in ("a", arm_b)):
                recs.append(seed_record(out, seed, arm_b))
            else:
                break                      # seeds enter the e-process strictly in order
        if not recs:
            continue
        floor = all(sum(r["acc_b"][m] for r in recs) / len(recs) >= ACC_FLOOR for m in ("neutral", "inverted"))
        test = thesis_e_process([r["d_gated"] for r in recs], [r["a_valid"] for r in recs], b_meets_floor=floor)
        valid_d = [r["d_gated"] for r in recs if r["a_valid"]]
        summary["comparisons"][f"a_vs_{arm_b}"] = dict(
            role=ROLE[arm_b], n_seeds=len(recs), test=test,
            mean_d_gated_valid_a=sum(valid_d) / len(valid_d) if valid_d else None,
            mean_acc_b={m: sum(r["acc_b"][m] for r in recs) / len(recs) for m in ("neutral", "inverted")},
            sign_flip_p_fixed_n=sign_flip_p(valid_d),
            sign_flip_note="Monte Carlo, valid only at the planned fixed seed count, not at an early stop",
            seeds=recs)
    (out / "sweep_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(24)))
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument("--device", default="auto")
    p.add_argument("--tag", default="sweep")
    p.add_argument("--analyze-only", action="store_true")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="passed to dllr.phase1a_arms (smoke tests only)")
    a = p.parse_args()
    if a.tag == "sweep" and PILOT_SEEDS & set(a.seeds):
        raise SystemExit("pilot seeds 100-102 are excluded from the sweep")
    a.out.mkdir(parents=True, exist_ok=True)
    use_cuda = a.device != "cpu" and torch.cuda.is_available()
    gpus = torch.cuda.device_count() if use_cuda else 0
    for seed in a.seeds:
        if not a.analyze_only:
            procs = []
            for i, arm in enumerate(a.arms):
                run_dir = a.out / f"arm_{arm}_s{seed}"
                if (run_dir / "run_manifest.json").exists():
                    continue
                env = dict(os.environ)
                if gpus:
                    env["CUDA_VISIBLE_DEVICES"] = str(i % gpus)
                log = open(a.out / f"arm_{arm}_s{seed}.log", "w")
                procs.append((arm, subprocess.Popen(
                    [sys.executable, "-B", "-m", "dllr.phase1a_arms", "--arm", arm, "--seed", str(seed), "--out",
                     str(run_dir), "--tag", a.tag, "--device", "cuda" if gpus else "cpu", *a.extra],
                    env=env, stdout=log, stderr=subprocess.STDOUT)))
            failed = [arm for arm, proc in procs if proc.wait()]
            if failed:
                raise SystemExit(f"seed {seed}: arms {failed} failed; see the .log files. Nothing was dropped.")
        s = analyze(a.out, a.seeds, a.arms)
        prim = s["comparisons"].get("a_vs_b_fp")
        if prim and prim["n_seeds"] and prim["seeds"][-1]["seed"] == seed:
            r, t = prim["seeds"][-1], prim["test"]
            print(f"seed {seed}: swap A={r['delta_swap_a']:.3f} B-FP={r['delta_swap_b']:.3f} d_gated={r['d_gated']:+.3f} "
                  f"A_valid={r['a_valid']} B_valid={r['b_valid']} | log E_sup={t['log_e_support']:.2f} "
                  f"log E_ref={t['log_e_refute']:.2f} (cross at 3.00) verdict so far: {t['verdict']}", flush=True)
    s = analyze(a.out, a.seeds, a.arms)
    for name, c in s["comparisons"].items():
        print(f"{name} [{c['role']}]: {c['test']['verdict']} after {c['n_seeds']} seeds; "
              f"A collapsed on {c['test']['n_a_collapsed']}; regime_miscalibrated={c['test']['regime_miscalibrated']}")


if __name__ == "__main__":
    main()
