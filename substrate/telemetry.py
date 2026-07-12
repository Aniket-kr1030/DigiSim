"""Measurements: mass, entropy, activity, n_structures, replication_score."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

ENTROPY_BINS = 64
STRUCTURE_THETA = 0.1
STRUCTURE_MIN_AREA = 20
LABEL_PROPAGATION_ITERS = 48
SATURATE_ENTROPY_FRAC = 0.9  # "entropy in top decile" of max_entropy()


def mass(A: torch.Tensor) -> torch.Tensor:
    """[B,C] total mass per channel."""
    return A.sum(dim=(-2, -1))


def entropy(A: torch.Tensor, bins: int = ENTROPY_BINS) -> torch.Tensor:
    """[B] Shannon entropy (bits) of a `bins`-bin histogram of total density."""
    B = A.shape[0]
    density = A.sum(dim=1)  # [B,H,W]
    flat = density.reshape(B, -1)
    lo = flat.min(dim=1, keepdim=True).values
    hi = flat.max(dim=1, keepdim=True).values
    span = (hi - lo).clamp_min(1e-12)
    bin_idx = ((flat - lo) / span * bins).clamp(0, bins - 1e-6).long().clamp(max=bins - 1)
    hist = torch.zeros(B, bins, device=A.device, dtype=flat.dtype)
    hist.scatter_add_(1, bin_idx, torch.ones_like(flat))
    p = hist / hist.sum(dim=1, keepdim=True).clamp_min(1e-12)
    logp = torch.where(p > 0, torch.log2(p.clamp_min(1e-30)), torch.zeros_like(p))
    return -(p * logp).sum(dim=1)


def max_entropy(bins: int = ENTROPY_BINS) -> float:
    import math
    return math.log2(bins)


def activity(A_prev: torch.Tensor, A_curr: torch.Tensor) -> torch.Tensor:
    """[B] mean |delta A| between two (not necessarily adjacent-tick) sampled frames."""
    return (A_curr - A_prev).abs().mean(dim=(1, 2, 3))


def n_structures(
    A: torch.Tensor,
    theta: float = STRUCTURE_THETA,
    min_area: int = STRUCTURE_MIN_AREA,
    iters: int = LABEL_PROPAGATION_ITERS,
) -> torch.Tensor:
    """[B] count of connected components of (total density > theta) with area >= min_area.

    GPU label propagation: each active cell repeatedly takes the max label in its
    3x3 (wraparound) neighborhood until labels converge, then components are
    counted by unique surviving label per batch element.
    """
    B, C, H, W = A.shape
    device = A.device
    density = A.sum(dim=1)  # [B,H,W]
    mask = density > theta
    idx = torch.arange(H * W, device=device, dtype=torch.float32).view(1, H, W).expand(B, H, W)
    labels = torch.where(mask, idx, torch.full_like(idx, -1.0))
    for _ in range(iters):
        padded = F.pad(labels, (1, 1, 1, 1), mode="circular")
        neighborhood_max = F.max_pool2d(padded.unsqueeze(1), kernel_size=3, stride=1).squeeze(1)
        labels = torch.where(mask, torch.maximum(labels, neighborhood_max), torch.full_like(labels, -1.0))

    counts = torch.zeros(B, dtype=torch.long)
    for b in range(B):
        lab_b = labels[b][mask[b]]
        if lab_b.numel() == 0:
            continue
        _, cnts = torch.unique(lab_b, return_counts=True)
        counts[b] = int((cnts >= min_area).sum().item())
    return counts


@dataclass
class TelemetryRecorder:
    """Rolling per-universe history + CSV writer, sampled every `every` ticks."""

    B: int
    window: int = 40
    every: int = 25
    history: dict = field(default_factory=lambda: {
        "tick": [], "mass": [], "entropy": [], "activity": [], "n_structures": [],
    })
    _prev_A: torch.Tensor | None = field(default=None, repr=False)

    def sample(self, A: torch.Tensor, tick: int) -> dict:
        act = (activity(self._prev_A, A) if self._prev_A is not None
               else torch.zeros(self.B, device=A.device))
        row = {
            "tick": tick,
            "mass": mass(A).sum(dim=-1),  # total across channels, [B]
            "entropy": entropy(A),
            "activity": act,
            "n_structures": n_structures(A),
        }
        self._prev_A = A.clone()
        for k in ("tick",):
            self.history["tick"].append(tick)
        for k in ("mass", "entropy", "activity", "n_structures"):
            self.history[k].append(row[k].detach().cpu())
        if len(self.history["tick"]) > self.window:
            for k in self.history:
                self.history[k] = self.history[k][-self.window:]
        return row

    def replication_score(self) -> torch.Tensor:
        """Positive slope of n_structures over the window, gated on bounded activity
        and near-constant mass. Crude on purpose -- a search heuristic, not a proof."""
        n = len(self.history["tick"])
        if n < 3:
            return torch.zeros(self.B)
        ticks = torch.tensor(self.history["tick"], dtype=torch.float32)  # [T]
        structs = torch.stack(self.history["n_structures"]).float()  # [T,B]
        acts = torch.stack(self.history["activity"])  # [T,B]
        masses = torch.stack(self.history["mass"])  # [T,B]

        t = ticks - ticks.mean()
        denom = (t * t).sum().clamp_min(1e-12)
        y = structs - structs.mean(dim=0, keepdim=True)
        slope = (t.view(-1, 1) * y).sum(dim=0) / denom  # [B]

        bounded_activity = ((acts > 1e-5) & (acts < 0.5)).all(dim=0)
        mass_mean = masses.mean(dim=0)
        mass_std = masses.std(dim=0)
        mass_stable = (mass_std / mass_mean.clamp_min(1e-12)) < 0.05

        gate = bounded_activity & mass_stable
        return torch.where(gate, slope.clamp_min(0.0), torch.zeros(self.B))

    def persistence(self) -> torch.Tensor:
        """Fraction of the window with 3 <= n_structures and 0.001 < activity < 0.5."""
        n = len(self.history["tick"])
        if n == 0:
            return torch.zeros(self.B)
        structs = torch.stack(self.history["n_structures"])  # [T,B]
        acts = torch.stack(self.history["activity"])  # [T,B]
        ok = (structs >= 3) & (acts > 0.001) & (acts < 0.5)
        return ok.float().mean(dim=0)

    def append_csv(self, path: str, row: dict) -> None:
        """Append the single most recent sample() row to a CSV, one line per universe."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        write_header = not Path(path).exists()
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["tick", "universe", "mass", "entropy", "activity", "n_structures"])
            if write_header:
                writer.writeheader()
            for b in range(self.B):
                writer.writerow({
                    "tick": row["tick"],
                    "universe": b,
                    "mass": row["mass"][b].item(),
                    "entropy": row["entropy"][b].item(),
                    "activity": row["activity"][b].item(),
                    "n_structures": row["n_structures"][b].item(),
                })
