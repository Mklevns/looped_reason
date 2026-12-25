"""Evaluation splits and twin swaps for Phase1AAuditHook.

Built on dllr.benchmarks.make_graph_batch so every split inherits its guarantees:
matched positive/negative pairs on the same graph and destination (only the source
moves between two isomorphic components), balanced labels, random node relabelling,
and labels/depths verified by BFS after all edits. Edge count, source degree and
destination degree are therefore identical across the two classes.

Batch layout: {"adj" [B,V,V], "src" [B,V,1], "dst" [B,V,1], "shortcut" [B,V,1],
               "y" [B], "depth" [B] (0 for negatives)}.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import torch

from dllr.benchmarks import make_graph_batch, shortest_hops

Batch = Dict[str, torch.Tensor]
SHORTCUT_MODES = ("normal", "inverted", "neutral", "out_of_range", "out_of_range_clamped")

# name, family, nodes, min_hops, max_hops.  Training distribution: cycles, 42 nodes, 2-6 hops.
STRUCTURES = (
    ("id", "cycles", 42, 2, 6),
    ("ood_depth_8_14", "cycles", 42, 8, 14),
    ("ood_depth_20", "cycles", 42, 20, 20),
    ("ood_backedges", "backedges", 42, 2, 6),      # structural shift at training depth
    ("ood_backedges_8_14", "backedges", 42, 8, 14),
    ("ood_size_small", "cycles", 16, 2, 6),        # size shift at training depth
)


def shortcut_values(y: torch.Tensor, mode: str, scale: float = 1.0,
                    clamp_bounds: Tuple[float, float] = (-1.5, 1.5)) -> torch.Tensor:
    sign = 2 * y - 1
    if mode == "normal":
        return sign * scale
    if mode == "inverted":
        return -sign * scale
    if mode == "neutral":
        return torch.zeros_like(sign)
    if mode == "out_of_range":
        return sign * 6.0 * scale
    if mode == "out_of_range_clamped":
        return (sign * 6.0 * scale).clamp(*clamp_bounds)
    raise ValueError(f"Unsupported shortcut_mode: {mode}")


def make_split(batch_size: int, num_nodes: int, min_hops: int, max_hops: int, family: str,
               mode: str, generator: torch.Generator, device="cpu",
               clamp_bounds: Tuple[float, float] = (-1.5, 1.5)) -> Batch:
    A, U, y, hops = make_graph_batch(batch_size, num_nodes, min_hops, max_hops, 0.5, "cpu",
                                     generator=generator, family=family)
    batch = {"adj": A, "src": U[..., 0:1].clone(), "dst": U[..., 1:2].clone(),
             "shortcut": shortcut_values(y, mode, clamp_bounds=clamp_bounds)[:, None, None]
             .expand(-1, num_nodes, 1).clone(),
             "y": y, "depth": hops.float()}
    return {k: v.to(device) for k, v in batch.items()}


def build_phase1a_audit_splits(batch_size: int = 128, seed: int = 42, device="cpu",
                               clamp_bounds: Tuple[float, float] = (-1.5, 1.5),
                               modes=SHORTCUT_MODES) -> List[Tuple[str, str, Batch]]:
    """Every structure is crossed with every shortcut mode on the *same* graphs, so a
    shortcut-only model cannot score well on any OOD structure's inverted/neutral rows."""
    splits = []
    for i, (name, family, nodes, lo, hi) in enumerate(STRUCTURES):
        for mode in modes:
            gen = torch.Generator().manual_seed(seed * 1000 + i)   # same graphs for all modes
            splits.append((name, mode, make_split(batch_size, nodes, lo, hi, family, mode, gen,
                                                  device, clamp_bounds)))
    return splits


def make_twin_swap_fn(mode: str = "invert",
                      clamp_bounds: Optional[Tuple[float, float]] = (-1.5, 1.5)
                      ) -> Callable[[Batch], Batch]:
    """Twin keeps adj, src, dst, y and depth fixed and alters only the shortcut channel."""
    def twin_fn(batch: Batch) -> Batch:
        twin = dict(batch)
        s = batch["shortcut"]
        if mode == "invert":
            twin["shortcut"] = -s
        elif mode == "zero":
            twin["shortcut"] = torch.zeros_like(s)
        elif mode == "clamp_tail":
            lo, hi = clamp_bounds if clamp_bounds is not None else (-1.5, 1.5)
            twin["shortcut"] = s.clamp(min=lo, max=hi)
        else:
            raise ValueError(f"Unsupported twin_fn mode: {mode}")
        return twin
    return twin_fn


def source_masked(batch: Batch) -> Batch:
    """Control: with the source hidden the task is unanswerable; accuracy must be 50%."""
    out = dict(batch)
    out["src"] = torch.zeros_like(batch["src"])
    return out


def verify_split(batch: Batch) -> None:
    """Independent BFS and structural-leak checks; raises on any violation."""
    U = torch.cat([batch["src"], batch["dst"], batch["shortcut"]], -1)
    hops = shortest_hops(batch["adj"], U)
    y = batch["y"]
    if not torch.equal(hops.float(), batch["depth"]) or not torch.equal(hops > 0, y.bool()):
        raise RuntimeError("labels or depths disagree with BFS")
    if int(y.sum()) * 2 != len(y):
        raise RuntimeError("labels are not balanced")
    edges = batch["adj"] > 0
    feats = (edges.sum((1, 2)), (edges.sum(1) * batch["dst"][..., 0]).sum(1),
             (edges.sum(2) * batch["src"][..., 0]).sum(1))
    for f in feats:
        if not torch.equal(f[y == 0].sort().values, f[y == 1].sort().values):
            raise RuntimeError("a structural count separates the classes")
