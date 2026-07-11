"""RuleParams / WorldConfig dataclasses. JSON (de)serialization. No tensor math here."""
from __future__ import annotations

import dataclasses
import json
import math
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List

import torch

Grid3x3 = List[List[float]]

# dt is a flow *timestep*: displacement is clamped to <1 px/tick regardless of dt,
# so almost any non-negligible dt saturates that clamp and keeps mass churning
# indefinitely (measured: even w=0 growth gives an injection-only activity floor of
# ~8e-5, but dt >~ 4e-3 pushes most random draws above the 1e-4 "inert" threshold).
# RuleParams.random skews its draw toward the low end of this range (DT_SKEW below)
# so most fresh-random universes are dead, per M2, while the ceiling stays high
# enough for mutation (which samples log-uniform, unskewed) to reach a dynamic regime.
DT_RANGE = (1e-4, 0.5)
DT_SKEW = 9.0


def auto_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def default_M0(H: int, W: int) -> float:
    return 0.05 * H * W


@dataclass
class RuleParams:
    """One universe's rule. R/mu/sigma/w are 3x3 (row i = target channel, col j = source channel)."""

    R: Grid3x3
    mu: Grid3x3
    sigma: Grid3x3
    w: Grid3x3
    dt: float = 0.5
    dissipation: float = 1e-4
    injection_rate: float = 1.3107  # ~= dissipation * M0 at default 512x512
    ring_width: float = 0.15  # fraction of R, shared across pairs (kernel shape, not searched)
    ring_center: float = 0.5  # fraction of R
    seed_blobs: int = 12
    seed: int = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def save(self, path: str) -> None:
        Path(path).write_text(self.to_json())

    @classmethod
    def from_json(cls, s: str) -> "RuleParams":
        return cls(**json.loads(s))

    @classmethod
    def load(cls, path: str) -> "RuleParams":
        return cls.from_json(Path(path).read_text())

    @classmethod
    def random(cls, seed: int, H: int = 512, W: int = 512) -> "RuleParams":
        rng = random.Random(seed)
        R = [[rng.uniform(3.0, 15.0) for _ in range(3)] for _ in range(3)]
        mu = [[rng.uniform(0.05, 0.4) for _ in range(3)] for _ in range(3)]
        sigma = [[rng.uniform(0.05, 0.2) for _ in range(3)] for _ in range(3)]
        w = [[rng.uniform(-0.4, 0.4) for _ in range(3)] for _ in range(3)]
        log_lo, log_hi = math.log10(DT_RANGE[0]), math.log10(DT_RANGE[1])
        dt = 10 ** (log_lo + (rng.random() ** DT_SKEW) * (log_hi - log_lo))
        dissipation = 1e-4
        injection_rate = dissipation * default_M0(H, W) * rng.uniform(0.8, 1.2)
        return cls(
            R=R, mu=mu, sigma=sigma, w=w, dt=dt,
            dissipation=dissipation, injection_rate=injection_rate,
            seed_blobs=rng.randint(6, 20), seed=seed,
        )

    def mutated(self, seed: int, sigma_frac: float = 0.1) -> "RuleParams":
        """Gaussian-mutated copy: each param perturbed by sigma_frac * (its documented range)."""
        rng = random.Random(seed)

        def mut_grid(grid: Grid3x3, lo: float, hi: float) -> Grid3x3:
            span = hi - lo
            return [[min(hi, max(lo, v + rng.gauss(0, sigma_frac * span))) for v in row] for row in grid]

        # Mutation operates on already-selected elites, so its clamp bounds are wider
        # than RuleParams.random's mostly-dead-biased sampling range -- search should
        # be free to explore beyond the "safe" initial distribution.
        R = mut_grid(self.R, 3.0, 15.0)
        mu = mut_grid(self.mu, 0.05, 0.4)
        sigma = mut_grid(self.sigma, 0.01, 0.3)
        w = mut_grid(self.w, -1.0, 1.0)
        log_lo, log_hi = math.log10(DT_RANGE[0]), math.log10(DT_RANGE[1])
        log_dt = min(log_hi, max(log_lo, math.log10(self.dt) + rng.gauss(0, sigma_frac * (log_hi - log_lo))))
        dt = 10 ** log_dt
        injection_rate = max(0.0, self.injection_rate * (1 + rng.gauss(0, sigma_frac)))
        return RuleParams(
            R=R, mu=mu, sigma=sigma, w=w, dt=dt,
            dissipation=self.dissipation, injection_rate=injection_rate,
            ring_width=self.ring_width, ring_center=self.ring_center,
            seed_blobs=self.seed_blobs, seed=seed,
        )


@dataclass
class WorldConfig:
    H: int = 512
    W: int = 512
    B: int = 1
    C: int = 3
    device: str = field(default_factory=auto_device)
    telemetry_every: int = 25
    render_every: int = 10

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2)

    def save(self, path: str) -> None:
        Path(path).write_text(self.to_json())

    @classmethod
    def from_json(cls, s: str) -> "WorldConfig":
        return cls(**json.loads(s))

    @classmethod
    def load(cls, path: str) -> "WorldConfig":
        return cls.from_json(Path(path).read_text())


@dataclass
class BatchedParams:
    """RuleParams for a batch of B universes, stacked as tensors on `device`."""

    R: torch.Tensor  # [B,3,3]
    mu: torch.Tensor  # [B,3,3]
    sigma: torch.Tensor  # [B,3,3]
    w: torch.Tensor  # [B,3,3]
    dt: torch.Tensor  # [B]
    dissipation: torch.Tensor  # [B]
    injection_rate: torch.Tensor  # [B]
    ring_width: torch.Tensor  # [B]
    ring_center: torch.Tensor  # [B]


def stack_params(params_list: List[RuleParams], device: str) -> BatchedParams:
    def t(field_name: str) -> torch.Tensor:
        return torch.tensor([getattr(p, field_name) for p in params_list], dtype=torch.float32, device=device)

    return BatchedParams(
        R=t("R"), mu=t("mu"), sigma=t("sigma"), w=t("w"),
        dt=t("dt"), dissipation=t("dissipation"), injection_rate=t("injection_rate"),
        ring_width=t("ring_width"), ring_center=t("ring_center"),
    )
