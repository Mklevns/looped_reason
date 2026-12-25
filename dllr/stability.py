"""Local metric singular-value estimates shared by graph and SAT models."""
import torch


def contraction(model, state, inputs, rho, iterations, target="psi", generator=None):
    if iterations < 1 or target not in ("phi", "psi"):
        raise ValueError("Expected positive iterations and target phi or psi")
    frozen = (list(model.R_phi.parameters()) if target == "psi" else
              [*model.P_psi.parameters(), model.log_metric])
    flags = [p.requires_grad for p in frozen]
    try:
        for p in frozen:
            p.requires_grad_(False)
        x = state.detach().requires_grad_(True)
        scale = model.metric_diag().sqrt().view(1, 1, -1)
        y = model.step(x, *inputs)[0] * scale

        def transpose(u, create_graph=False):
            return torch.autograd.grad(y, x, u, retain_graph=True,
                                       create_graph=create_graph)[0] / scale

        def unit(t):
            t = t.detach()
            return t / t.flatten(1).norm(dim=1)[:, None, None].clamp_min(1e-12)

        # B = sqrt(M) J invsqrt(M). The derivative of B.T @ probe with
        # respect to probe is linear, so its VJP applies B without forming J.
        probe = torch.zeros_like(y, requires_grad=True)
        linear = transpose(probe, True)
        u = unit(torch.randn(y.shape, device=y.device, dtype=y.dtype, generator=generator))
        for _ in range(iterations):
            v = unit(transpose(u))
            u = unit(torch.autograd.grad(linear, probe, v, retain_graph=True)[0])
        sigma = transpose(u, True).flatten(1).norm(dim=1)
        return (sigma - rho).relu().square().mean(), sigma.detach()
    finally:
        for p, flag in zip(frozen, flags):
            p.requires_grad_(flag)
