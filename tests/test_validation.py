"""Fast graph, singular value and gradient regression tests."""
import os
import unittest
import torch

from dllr.benchmarks import make_graph_batch, shortest_hops
from dllr.core import FactoredLoopedReasoner, riemannian_contraction_loss
from dllr.sat import FactoredSATReasoner, make_quiet_3sat_batch, riemannian_contraction_loss_sat

DEVICE = os.environ.get("DLLR_TEST_DEVICE", "cpu")


class Validation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_graph(self):
        for family in ("cycles", "backedges"):
            def generate(device):
                return make_graph_batch(1024, 42, 2, 20, .5, device, family=family,
                                        generator=torch.Generator().manual_seed(42))
            A, U, y, d = generate(DEVICE)
            for out, ref in zip((A, U, y, d), generate("cpu")):
                self.assertTrue(torch.equal(out.cpu(), ref))
            self.assertTrue(torch.equal(shortest_hops(A, U), d))
            self.assertTrue(torch.equal(d > 0, y.bool()))
            self.assertEqual(int(y.sum()), 512)
            self.assertEqual(set(d.tolist()), {0, *range(2, 21)})
            edges = A > 0
            for feature in (edges.sum((1, 2)), (edges.sum(1)*U[..., 1]).sum(1),
                            (edges.sum(2)*U[..., 0]).sum(1)):
                self.assertTrue(torch.equal(*[feature[y == i].sort().values for i in (0, 1)]))
            score = ((edges.sum(1)*U[..., 1]).sum(1) > 0) == y
            self.assertEqual(int(score.sum()), 512)
            print(f"{family} destination-only: 512/1024; BFS and matched controls passed")

    def test_invalid_depth(self):
        with self.assertRaises(ValueError):
            make_graph_batch(2, 16, 2, 14)

    def test_singular_values(self):
        model = FactoredLoopedReasoner(d_latent=2).to(DEVICE)
        x = torch.ones(1, 1, 2, device=DEVICE)
        for values, metric in [([[.8, 2.], [0., .8]], [0., 0.]),
                               ([[2., 0.], [0., .3]], [0., 0.]),
                               ([[1., 2.], [2., 4.]], [-1., 2.]),
                               ([[0., 0.], [0., 0.]], [0., 0.])]:
            J = x.new_tensor(values)
            model.step = lambda state, *args: (state @ J.T, None)
            with torch.no_grad():
                model.log_metric.copy_(x.new_tensor(metric))
            s = model.metric_diag().sqrt()
            exact = torch.linalg.svdvals(s[:, None] * J / s)[0].item()
            for fn, args in [(riemannian_contraction_loss, (None, None)),
                             (riemannian_contraction_loss_sat, (None, None, x))]:
                loss, estimate, *_ = fn(model, x, *args, rho_target=.9)
                self.assertAlmostEqual(estimate, exact, delta=max(1e-6, .01*exact))
                self.assertEqual(loss.item() > 0, exact > .9)
            print(f"SVD={exact:.6f} estimate={estimate:.6f}")

    def test_sat_gradients(self):
        m = FactoredSATReasoner(8).to(DEVICE)
        p, n, _ = make_quiet_3sat_batch(2, 4, 6, DEVICE)
        x = torch.randn(2, 10, 8, device=DEVICE)
        for target in ("phi", "psi"):
            m.zero_grad(set_to_none=True)
            loss, *_ = riemannian_contraction_loss_sat(m, x, p, n, x, 0., target=target)
            loss.backward()
            for group, params in [("phi", list(m.R_phi.parameters())),
                                  ("psi", [*m.P_psi.parameters(), m.log_metric])]:
                grads = [p.grad for p in params if p.grad is not None]
                if group == target:
                    self.assertTrue(grads and all(g.isfinite().all() for g in grads))
                    self.assertTrue(any(g.abs().max() > 0 for g in grads))
                else:
                    self.assertFalse(grads)

    def test_restore(self):
        m = FactoredLoopedReasoner().to(DEVICE)
        next(m.R_phi.parameters()).requires_grad_(False)
        flags = [p.requires_grad for p in m.parameters()]
        with self.assertRaises(AttributeError):
            riemannian_contraction_loss(m, torch.ones(1, 1, 32, device=DEVICE), None, None)
        self.assertEqual(flags, [p.requires_grad for p in m.parameters()])


if __name__ == "__main__":
    unittest.main(verbosity=2)
