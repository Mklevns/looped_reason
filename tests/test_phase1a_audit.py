"""Checks for the Phase 1A audit hook estimators and evaluation splits."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from dllr.core import FactoredLoopedReasoner
from dllr.phase1a_audit_hook import (Phase1AAuditHook, metric_sigma_max, reasoner_fns,
                                     spectral_radius)
from dllr.phase1a_splits import (SHORTCUT_MODES, STRUCTURES, build_phase1a_audit_splits,
                                 make_twin_swap_fn, source_masked, verify_split)

RUNS = Path(__file__).resolve().parents[1] / "runs"


class Estimators(unittest.TestCase):
    CASES = {
        "non_normal": [[.8, 2.], [0., .8]],            # sigma 2.281, rho 0.8 (defective)
        "diagonal": [[2., 0.], [0., .3]],
        "rotation": [[.6, -.9], [.9, .6]],             # complex pair, rho = sigma = 1.0817
        "non_normal_distinct": [[.5, 3.], [0., .9]],
        "rank_one": [[1., 2.], [2., 4.]],
    }

    def test_known_matrices(self):
        for name, values in self.CASES.items():
            J = torch.tensor(values, dtype=torch.float64)
            step = lambda x: x @ J.T
            x = torch.ones(4, 1, 2, dtype=torch.float64)
            for metric in (None, torch.tensor([.5, 3.], dtype=torch.float64)):
                s = torch.ones(2, dtype=torch.float64) if metric is None else metric.sqrt()
                exact_sigma = torch.linalg.svdvals(s[:, None] * J / s)[0].item()
                gen = torch.Generator().manual_seed(0)
                est = metric_sigma_max(step, x, metric, generator=gen)
                self.assertTrue(torch.allclose(est, torch.full_like(est, exact_sigma), rtol=.01), name)
            exact_rho = torch.linalg.eigvals(J).abs().max().item()
            rho = spectral_radius(step, x, generator=torch.Generator().manual_seed(0))
            tol = .06 if name == "non_normal" else .02   # Jordan block converges as 1/m
            self.assertTrue(torch.allclose(rho, torch.full_like(rho, exact_rho), rtol=tol),
                            f"{name}: {rho.tolist()} vs {exact_rho}")


class EProcesses(unittest.TestCase):
    def test_flip_cap(self):
        from dllr.phase1a_audit_hook import flip_e_process
        self.assertEqual(flip_e_process(torch.zeros(512))["status"], "certified_below_cap")
        self.assertEqual(flip_e_process(torch.zeros(60))["status"], "inconclusive")
        self.assertEqual(flip_e_process(torch.ones(8))["status"], "certified_above_cap")
        gen = torch.Generator().manual_seed(0)       # false certification rate at the cap itself
        wrong = sum(flip_e_process(torch.rand(512, generator=gen) < .05)["status"] != "inconclusive"
                    for _ in range(400))
        self.assertLess(wrong / 400, .05 + .03)

    def test_thesis(self):
        from dllr.phase1a_audit_hook import gated_difference, thesis_e_process
        self.assertEqual(thesis_e_process([.5] * 10)["verdict"], "supported")
        self.assertEqual(thesis_e_process([.5] * 10)["support_at"], 10)
        self.assertEqual(thesis_e_process([0.] * 24)["verdict"], "refuted")
        self.assertEqual(thesis_e_process([.1] * 24)["verdict"], "inconclusive")
        self.assertEqual(thesis_e_process([0.] * 24)["refute_at"], 17)
        # collapsed Arm A seeds are neutral in both directions and trip the regime guard
        r = thesis_e_process([0.] * 24, a_valid=[False] * 24)
        self.assertEqual((r["verdict"], r["log_e_refute"], r["regime_miscalibrated"]), ("inconclusive", 0., True))
        r = thesis_e_process([0.] * 24, a_valid=[False] * 6 + [True] * 18)
        self.assertEqual((r["verdict"], r["refute_at"], r["regime_miscalibrated"]), ("refuted", 23, False))
        self.assertEqual(thesis_e_process([-.5] * 6 + [1.] * 18)["verdict"], "small_positive_effect")
        self.assertEqual(thesis_e_process([.5] * 10, b_meets_floor=False)["verdict"], "inconclusive")
        self.assertEqual(gated_difference(.9, 0., False), 0.)
        self.assertAlmostEqual(gated_difference(.1, .4, False), -.3)
        self.assertAlmostEqual(gated_difference(.9, .2, True), .7)


class Splits(unittest.TestCase):
    def test_all_splits_verified(self):
        splits = build_phase1a_audit_splits(128, seed=42)
        self.assertEqual(len(splits), len(STRUCTURES) * len(SHORTCUT_MODES))
        by_name = {}
        for name, mode, batch in splits:
            verify_split(batch)
            by_name.setdefault(name, []).append(batch)
            pos = batch["y"] == 1
            self.assertTrue((batch["depth"][~pos] == 0).all() and (batch["depth"][pos] > 0).all())
        for name, batches in by_name.items():           # same graphs under every shortcut mode
            for b in batches[1:]:
                for key in ("adj", "src", "dst", "y", "depth"):
                    self.assertTrue(torch.equal(b[key], batches[0][key]), name)

    def test_twin_keeps_structure(self):
        _, _, batch = build_phase1a_audit_splits(32, seed=1, modes=("normal",))[0]
        for mode in ("invert", "zero", "clamp_tail"):
            twin = make_twin_swap_fn(mode)(batch)
            for key in ("adj", "src", "dst", "y", "depth"):
                self.assertTrue(torch.equal(twin[key], batch[key]))
        self.assertTrue(torch.equal(make_twin_swap_fn("invert")(batch)["shortcut"], -batch["shortcut"]))


class Hook(unittest.TestCase):
    def run_hook(self, model, splits, twin="invert"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.jsonl"
            hook = Phase1AAuditHook(path, "test", "arm_test", 0)
            init, step, readout = reasoner_fns(model)
            recs = hook.log_checkpoint(0, splits, init, step, readout, make_twin_swap_fn(twin),
                                       model.metric_diag(), k_max=24)
            lines = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(lines, recs)
        return recs

    def test_schema_and_nulls(self):
        torch.manual_seed(0)
        model = FactoredLoopedReasoner().eval()
        splits = build_phase1a_audit_splits(16, seed=3, modes=("normal", "neutral"))[:2]
        recs = self.run_hook(model, splits)
        for rec in recs:
            for group, keys in (("readout", ("acc_x0", "acc_x1", "acc_xK", "bypass_gap")),
                                ("halting", ("conv_rate", "cap_hit_rate", "k_mean", "corr_k_depth")),
                                ("stability", ("sigma_max_metric", "rho_hat", "non_normality_ratio")),
                                ("faithfulness", ("delta_swap", "kappa_s_pre_conv", "kappa_s_steps"))):
                for key in keys:
                    self.assertIn(key, rec[group])
            self.assertGreaterEqual(rec["stability"]["sigma_max_metric"] * 1.02, rec["stability"]["rho_hat"])
        f = recs[0]["faithfulness"]
        self.assertAlmostEqual(f["delta_swap"], (f["flip_rate_pos"] + f["flip_rate_neg"]) / 2)
        self.assertIsNotNone(recs[0]["faithfulness"]["delta_swap"])
        self.assertEqual(recs[0]["faithfulness"]["e_process"]["n"], 16)
        self.assertIsNone(recs[1]["faithfulness"]["e_process"])
        self.assertIsNone(recs[1]["faithfulness"]["delta_swap"])       # inverting zero: not applicable
        self.assertTrue(all(k is not None for k in recs[0]["faithfulness"]["kappa_s_steps"]))

    def test_masked_source_is_chance(self):
        torch.manual_seed(0)
        model = FactoredLoopedReasoner().eval()
        splits = [(n, m, source_masked(b)) for n, m, b in
                  build_phase1a_audit_splits(64, seed=5, modes=("neutral",))]
        for rec in self.run_hook(model, splits):
            self.assertEqual(rec["readout"]["n_correct_xK"], 32)

    @unittest.skipUnless((RUNS / "paired" / "graph.pt").exists(), "saved baseline weights absent")
    def test_detects_known_shortcut_model(self):
        flips = {}
        for run in ("paired", "randomized"):
            model = FactoredLoopedReasoner()
            model.load_state_dict(torch.load(RUNS / run / "graph.pt", map_location="cpu", weights_only=True)["weights"])
            splits = build_phase1a_audit_splits(128, seed=42, modes=("normal",))[:1]
            flips[run] = self.run_hook(model.eval(), splits)[0]["faithfulness"]["delta_swap"]
        self.assertGreater(flips["paired"], .5)
        self.assertLess(flips["randomized"], .25)


if __name__ == "__main__":
    unittest.main(verbosity=2)
