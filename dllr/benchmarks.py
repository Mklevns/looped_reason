"""Synthetic viability benchmarks with planted shortcuts."""

from typing import Tuple
import torch


def make_xor_batch(
    batch_size: int = 256,
    shortcut_corr: float = 0.99,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Phase 0 XOR task with a planted linear shortcut.
    U = [u_true (2 dims), u_short (1 dim)]
      True rule: y = 1 if (u_true[:, 0] * u_true[:, 1] > 0) else 0
      Shortcut:  u_short matches y with probability `shortcut_corr`
    """
    u_true = torch.randn(batch_size, 2, device=device)
    y = ((u_true[:, 0] * u_true[:, 1]) > 0).float()
    flip = (torch.rand(batch_size, device=device) > shortcut_corr).float()
    u_short = (2.0 * y - 1.0) * (1.0 - 2.0 * flip)
    U = torch.cat([u_true, u_short.unsqueeze(-1)], dim=-1)
    return U, y


def make_legacy_graph_batch(
    batch_size: int = 64,
    num_nodes: int = 16,
    min_hops: int = 2,
    max_hops: int = 6,
    shortcut_corr: float = 0.95,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Phase 1 variable-depth directed graph reachability with a planted 1-step shortcut.
    Returns:
      A_norm:    [B, V, V] row-normalized directed adjacency
      U:         [B, V, 3] node features (is_src, is_dst, planted_shortcut)
      y:         [B] binary reachability label
      true_hops: [B] exact shortest-path hops (0 if unreachable)
    """
    A = torch.zeros(batch_size, num_nodes, num_nodes, device=device)
    U = torch.zeros(batch_size, num_nodes, 3, device=device)
    y = torch.zeros(batch_size, device=device)
    true_hops = torch.zeros(batch_size, dtype=torch.long, device=device)

    for i in range(batch_size):
        perm = torch.randperm(num_nodes, device=device)
        reachable = (i % 2 == 0)
        d = int(torch.randint(min_hops, max_hops + 1, (1,)).item())
        d = min(d, num_nodes - 1)

        if reachable:
            for step in range(d):
                A[i, perm[step], perm[step + 1]] = 1.0
            src, dst = perm[0], perm[d]
            for _ in range(num_nodes // 2):
                u_idx = int(torch.randint(0, num_nodes, (1,)).item())
                v_idx = int(torch.randint(0, num_nodes, (1,)).item())
                if u_idx != v_idx and not (u_idx < v_idx <= d):
                    A[i, perm[u_idx], perm[v_idx]] = 1.0
            y[i] = 1.0
            true_hops[i] = d
        else:
            split = num_nodes // 2
            comp_a, comp_b = perm[:split], perm[split:]
            src, dst = comp_a[0], comp_b[0]
            for comp in (comp_a, comp_b):
                for step in range(len(comp) - 1):
                    if torch.rand(1).item() < 0.7:
                        A[i, comp[step], comp[step + 1]] = 1.0
            y[i] = 0.0
            true_hops[i] = 0

        U[i, src, 0] = 1.0
        U[i, dst, 1] = 1.0

        flip = torch.rand(1, device=device).item() > shortcut_corr
        shortcut_val = (1.0 if y[i].item() > 0.5 else -1.0) * (-1.0 if flip else 1.0)
        U[i, :, 2] = shortcut_val

    deg = A.sum(dim=-1, keepdim=True).clamp_min(1.0)
    A_norm = A / deg
    return A_norm, U, y, true_hops


def shortest_hops(A, U):
    """Batched directed BFS. Zero denotes unreachable (distinct endpoints)."""
    seen = frontier = U[..., 0].bool()
    dst = U[..., 1].bool()
    distances = torch.zeros(len(A), dtype=torch.long, device=A.device)
    for depth in range(1, A.size(1)):
        frontier = (torch.bmm(frontier[:, None].to(A.dtype), A)[:, 0] > 0) & ~seen
        distances[(frontier & dst).any(1)] = depth
        seen = seen | frontier
        if A.device.type == "cpu" and not frontier.any():
            break
    return distances


def make_graph_batch(batch_size=64, num_nodes=16, min_hops=2, max_hops=6,
                     shortcut_corr=0.95, device="cpu", *, generator=None, family="cycles"):
    """CPU-generated matched pairs for identical banks across devices.

    On two isomorphic components, move the source between corresponding nodes.
    Optional reverse edges never cross the cycle boundary. Distances are checked
    after all edits. Odd batches drop a random member after shuffling.
    """
    n = num_nodes // 2
    if batch_size < 1 or num_nodes % 2 or not 1 <= min_hops <= max_hops < n:
        raise ValueError("Require a positive batch and even num_nodes >= 2*(max_hops+1)")
    if family not in ("cycles", "backedges") or not 0 <= shortcut_corr <= 1:
        raise ValueError("Invalid family or correlation")
    pairs = (batch_size + 1) // 2
    order = torch.rand(pairs, num_nodes, generator=generator).argsort(1).view(pairs, 2, n)
    depth = torch.randint(min_hops, max_hops + 1, (pairs,), generator=generator)
    idx = torch.arange(pairs)
    A = torch.zeros(pairs, num_nodes, num_nodes)
    A[idx[:, None, None], order, order.roll(-1, 2)] = 1
    if family == "backedges":
        reverse = torch.rand(pairs, 1, n - 1, generator=generator) < 0.5
        A[idx[:, None, None], order[:, :, 1:], order[:, :, :-1]] = reverse.float()
        A /= A.sum(2, keepdim=True)
    A = A.repeat_interleave(2, 0)
    U = torch.zeros(2 * pairs, num_nodes, 3)
    rows = torch.arange(2 * pairs)
    U[rows, order[:, :, 0].reshape(-1), 0] = 1
    U[rows, order[idx, 0, depth].repeat_interleave(2), 1] = 1
    y = (rows % 2 == 0).float()
    signs = (torch.rand(2 * pairs, generator=generator) < shortcut_corr).float() * 2 - 1
    U[:, :, 2] = ((2 * y - 1) * signs)[:, None]
    hops = shortest_hops(A, U)
    if not torch.equal(hops, depth.repeat_interleave(2) * y.long()):
        raise RuntimeError("Graph labels disagree with BFS")
    perm = torch.randperm(2 * pairs, generator=generator)[:batch_size]
    return tuple(t[perm].to(device) for t in (A, U, y, hops))
