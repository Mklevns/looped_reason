"""Reproduce the CPU checks in PROJECT_PLAN.md with python -m diagnostics.baseline."""

import torch

from dllr.benchmarks import make_legacy_graph_batch
from dllr.core import FactoredLoopedReasoner, riemannian_contraction_loss
from dllr.sat import make_quiet_3sat_batch, riemannian_contraction_loss_sat, sat_verifier_metrics


def check_graphs():
    torch.manual_seed(42)
    adjacency, inputs, labels, reported = make_legacy_graph_batch(1024, min_hops=8, max_hops=14)
    frontier, destination = inputs[:, :, 0], inputs[:, :, 1]
    distance = torch.zeros_like(reported)
    for k in range(1, adjacency.size(1)):
        frontier = (torch.bmm(frontier[:, None], adjacency)[:, 0] > 0).float()
        reached = (frontier * destination).sum(1) > 0
        distance[(distance == 0) & reached] = k
    incoming = (adjacency.sum(1) * destination).sum(1) > 0
    print("Destination-only correct:", (incoming == labels).sum().item(), "/", len(labels))
    print("Reachability label errors:", ((distance > 0) != labels).sum().item())
    print("Distance errors:", (distance != reported).sum().item())


class LinearProbe(FactoredLoopedReasoner):
    matrix = torch.tensor([[0.8, 2.0], [0.0, 0.8]])

    def step(self, X, *unused):
        return X @ self.matrix.T, torch.zeros_like(X)


def check_contraction():
    model = LinearProbe(d_latent=2)
    x = torch.ones(1, 1, 2)
    print("Exact largest singular value:", torch.linalg.svdvals(model.matrix)[0].item())
    for loss_fn, args in [(riemannian_contraction_loss, (None, None)),
                          (riemannian_contraction_loss_sat, (None, None, x))]:
        torch.manual_seed(42)
        loss, estimate, *_ = loss_fn(model, x, *args, rho_target=0.9)
        print(loss_fn.__name__, "estimate:", estimate, "loss:", loss.item())


def check_witnesses():
    torch.manual_seed(42)
    pos, neg, planted = make_quiet_3sat_batch(128)
    for name, logits in [("Planted", planted), ("Majority", pos.sum(1) - neg.sum(1))]:
        _, _, solved = sat_verifier_metrics(logits, pos, neg)
        print(name, "solved:", solved.sum().item(), "/", len(solved))


if __name__ == "__main__":
    check_graphs()
    check_contraction()
    check_witnesses()
