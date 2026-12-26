"""Independent re-derivation of the sweep verdicts from raw audit rows.

Deliberately imports nothing from dllr or the sweep driver: the rules are re-implemented
from docs/phase1a_prereg.md section 6 with plain products.

  python -B diagnostics/phase1a_rederive.py runs/sweep_v1

Prints the pre-registered numbers next to those in sweep_summary.json, then, clearly
separated, post hoc variants that are NOT the pre-registered test.
"""
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
SEEDS = range(24)


def rows_of(arm, seed):
    d = ROOT / f"arm_{arm}_s{seed}"
    f = d / "phase1a_audits.jsonl"
    text = f.read_text() if f.exists() else gzip.open(str(f) + ".gz", "rt").read()
    rows = [json.loads(x) for x in text.splitlines() if x.strip()]
    man = json.loads((d / "run_manifest.json").read_text())
    last = max(r["checkpoint_step"] for r in rows)
    assert last == man["config"]["steps"] == 1000, (arm, seed, last)
    pick = {}
    for r in rows:
        if (r["checkpoint_step"] == last and r["split"] == "id" and r["eval_K"] == 20
                and not r.get("single_use_stream")):
            assert r["shortcut_mode"] not in pick, "duplicate row"
            pick[r["shortcut_mode"]] = r
    return pick, man


def facts(arm, seed):
    p, man = rows_of(arm, seed)
    three = ("normal", "neutral", "inverted")
    return dict(
        flip=p["normal"]["faithfulness"]["delta_swap"],
        acc={m: p[m]["readout"]["acc_xK"] for m in three},
        gap={m: p[m]["readout"]["bypass_gap"] for m in three},
        finite3=not any(p[m]["halting"]["nonfinite"] for m in three) and "diverged_at_step" not in man,
        finite_all=not any(r["halting"]["nonfinite"] for r in p.values()) and "diverged_at_step" not in man,
        n_twins=p["normal"]["faithfulness"]["e_process"]["n"])


def run_test(ds, vs):
    e_sup = e_ref = 1.0
    sup_at = ref_at = None
    for i, (d, v) in enumerate(zip(ds, vs), 1):
        if v:
            e_sup *= 1 + 0.75 * d
            e_ref *= 1 + 1.00 * (0.20 - d)
        if sup_at is None and e_sup >= 20:
            sup_at = i
        if ref_at is None and e_ref >= 20:
            ref_at = i
    return e_sup, e_ref, sup_at, ref_at


def verdict(sup_at, ref_at, floor):
    if sup_at and ref_at:
        return "small_positive_effect" if floor else "refuted"
    if sup_at:
        return "supported" if floor else "inconclusive"
    return "refuted" if ref_at else "inconclusive"


import math
A = [facts("a", s) for s in SEEDS]
summary = json.loads((ROOT / "sweep_summary.json").read_text())
print("twins per audit:", sorted({a["n_twins"] for a in A}))
print("A valid (3 id modes / all id modes):",
      sum(a["finite3"] and a["acc"]["normal"] >= .85 for a in A),
      sum(a["finite_all"] and a["acc"]["normal"] >= .85 for a in A))
out = {}
for arm in ("b_fp", "b_spec", "c"):
    B = [facts(arm, s) for s in SEEDS]
    v = [a["finite3"] and a["acc"]["normal"] >= .85 for a in A]
    raw = [a["flip"] - b["flip"] for a, b in zip(A, B)]
    bval = [b["finite3"] and all(b["acc"][m] >= .75 and b["gap"][m] >= .15 for m in ("neutral", "inverted")) for b in B]
    gated = [d if ok else min(0.0, d) for d, ok in zip(raw, bval)]
    floor = all(sum(b["acc"][m] for b in B) / 24 >= .75 for m in ("neutral", "inverted"))
    es, er, sa, ra = run_test(gated, v)
    t = summary["comparisons"][f"a_vs_{arm}"]["test"]
    match = (verdict(sa, ra, floor) == t["verdict"] and sa == t["support_at"] and ra == t["refute_at"]
             and abs(math.log(es) - t["log_e_support"]) < 1e-9 and abs(math.log(er) - t["log_e_refute"]) < 1e-9)
    print(f"\n== A vs {arm}: PRE-REGISTERED ==")
    print(f"re-derived: verdict={verdict(sa, ra, floor)} support_at={sa} refute_at={ra} "
          f"logE_sup={math.log(es):.3f} logE_ref={math.log(er):.3f} floor={floor} B_valid={sum(bval)}/24 "
          f"mean_raw_d={sum(raw)/24:+.3f} mean_gated={sum(gated)/24:+.3f}")
    print(f"summary:    verdict={t['verdict']} support_at={t['support_at']} refute_at={t['refute_at']} "
          f"logE_sup={t['log_e_support']:.3f} logE_ref={t['log_e_refute']:.3f} floor={t['b_meets_floor']}")
    print("MATCH" if match else "MISMATCH")
    # ---- post hoc, not the pre-registered test ----
    bval_neu = [b["finite3"] and all(b["acc"][m] >= .75 for m in ("neutral", "inverted")) and b["gap"]["neutral"] >= .15
                for b in B]
    g2 = [d if ok else min(0.0, d) for d, ok in zip(raw, bval_neu)]
    es2, er2, sa2, ra2 = run_test(g2, v)
    es3, er3, sa3, ra3 = run_test(raw, v)
    print(f"-- POST HOC (bypass gap required on neutral only): B_valid={sum(bval_neu)}/24 "
          f"verdict={verdict(sa2, ra2, floor)} support_at={sa2} refute_at={ra2} "
          f"logE_sup={math.log(es2):.3f} logE_ref={math.log(er2):.3f}")
    print(f"-- POST HOC (no gate at all, raw d): verdict={verdict(sa3, ra3, floor)} support_at={sa3} "
          f"refute_at={ra3} logE_sup={math.log(es3):.3f} logE_ref={math.log(er3):.3f}")
    out[arm] = dict(match=match, raw=raw, gated=gated, b_valid=bval, b_valid_neutral_gap_only=bval_neu)
(ROOT / "rederivation.json").write_text(json.dumps(out, indent=1))
