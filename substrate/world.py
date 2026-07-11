"""Field tensors + step(). THE ONLY PHYSICS FILE. Mass-conserving flow (Flow-Lenia style)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import BatchedParams, RuleParams, WorldConfig, default_M0

_SOBEL_X = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 8.0
_SOBEL_Y = _SOBEL_X.t()


def _toroidal_dist(H: int, W: int, device: str) -> torch.Tensor:
    """[H,W] distance from (0,0) under wraparound (minimal-image convention)."""
    y = torch.arange(H, device=device, dtype=torch.float32)
    x = torch.arange(W, device=device, dtype=torch.float32)
    y = torch.where(y > H / 2, y - H, y)
    x = torch.where(x > W / 2, x - W, x)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.sqrt(yy * yy + xx * xx)


@dataclass
class Kernels:
    Kf: torch.Tensor  # [B,3,3,H,Wf] complex, rfft2 of the (i,j) ring kernels


def build_kernels(bp: BatchedParams, H: int, W: int, device: str) -> Kernels:
    r = _toroidal_dist(H, W, device)  # [H,W]
    R = bp.R.view(-1, 3, 3, 1, 1)  # [B,3,3,1,1]
    r0 = bp.ring_center.view(-1, 1, 1, 1, 1) * R
    rw = bp.ring_width.view(-1, 1, 1, 1, 1) * R
    rg = r.view(1, 1, 1, H, W)
    K = torch.exp(-((rg - r0) ** 2) / (2 * rw * rw + 1e-8))
    K = torch.where(rg <= R, K, torch.zeros_like(K))
    K = K / (K.sum(dim=(-2, -1), keepdim=True) + 1e-12)
    return Kernels(Kf=torch.fft.rfft2(K, dim=(-2, -1)))


def bell(x: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return 2.0 * torch.exp(-((x - mu) ** 2) / (2.0 * sigma * sigma + 1e-12)) - 1.0


def init_state(cfg: WorldConfig, params_list: list[RuleParams]) -> torch.Tensor:
    """A = 0 plus params.seed_blobs random Gaussian blobs totaling mass M0, per universe."""
    A = torch.zeros(cfg.B, cfg.C, cfg.H, cfg.W, device=cfg.device)
    M0 = default_M0(cfg.H, cfg.W)
    y = torch.arange(cfg.H, device=cfg.device, dtype=torch.float32).view(-1, 1)
    x = torch.arange(cfg.W, device=cfg.device, dtype=torch.float32).view(1, -1)
    for b, p in enumerate(params_list):
        g = torch.Generator(device="cpu").manual_seed(p.seed)
        n = p.seed_blobs
        mass_each = M0 / n
        cx = torch.rand(n, generator=g) * cfg.W
        cy = torch.rand(n, generator=g) * cfg.H
        sig = 2.0 + torch.rand(n, generator=g) * 4.0
        chan = torch.randint(0, 3, (n,), generator=g)
        for i in range(n):
            dx = torch.remainder(x - cx[i] + cfg.W / 2, cfg.W) - cfg.W / 2
            dy = torch.remainder(y - cy[i] + cfg.H / 2, cfg.H) - cfg.H / 2
            blob = torch.exp(-(dx * dx + dy * dy) / (2 * sig[i] * sig[i]))
            blob = blob * (mass_each / (blob.sum() + 1e-12))
            A[b, chan[i]] += blob
    return A


def _inject(A: torch.Tensor, bp: BatchedParams, H: int, W: int, device: str) -> torch.Tensor:
    """Add params.injection_rate total mass per tick as a small Gaussian blob per universe."""
    B = A.shape[0]
    cx = torch.rand(B, device=device) * W
    cy = torch.rand(B, device=device) * H
    y = torch.arange(H, device=device, dtype=torch.float32).view(1, -1, 1)
    x = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, -1)
    dx = torch.remainder(x - cx.view(-1, 1, 1) + W / 2, W) - W / 2
    dy = torch.remainder(y - cy.view(-1, 1, 1) + H / 2, H) - H / 2
    blob = torch.exp(-(dx * dx + dy * dy) / (2 * 2.0 * 2.0))  # sigma=2px
    blob = blob / (blob.sum(dim=(-2, -1), keepdim=True) + 1e-12)
    per_channel = (bp.injection_rate / 3.0).view(-1, 1, 1)
    return A + (blob * per_channel).unsqueeze(1)  # broadcast into all 3 channels


def step(A: torch.Tensor, bp: BatchedParams, kernels: Kernels) -> torch.Tensor:
    B, C, H, W = A.shape
    device = A.device

    # 1. Affinity field U_ij = conv2d(A_j, K_ij), circular boundary via FFT.
    Af = torch.fft.rfft2(A, dim=(-2, -1))  # [B,3(j),H,Wf]
    Uf = Af.unsqueeze(1) * kernels.Kf  # [B,3(i),3(j),H,Wf]
    U = torch.fft.irfft2(Uf, s=(H, W), dim=(-2, -1))  # [B,3(i),3(j),H,W]

    # 2. Growth potential G_i = sum_j w_ij * bell(U_ij; mu_ij, sigma_ij)
    # NB: reducing over a middle axis (`.sum(dim=2)`) is ~100x slower than an
    # explicit unrolled sum on MPS (measured); C=3 is fixed by the spec so unroll it.
    mu = bp.mu.view(B, 3, 3, 1, 1)
    sigma = bp.sigma.view(B, 3, 3, 1, 1)
    w = bp.w.view(B, 3, 3, 1, 1)
    Bell = bell(U, mu, sigma)  # [B,3,3,H,W]
    G = w[:, :, 0] * Bell[:, :, 0] + w[:, :, 1] * Bell[:, :, 1] + w[:, :, 2] * Bell[:, :, 2]

    # 3. Flow: F_i = grad(G_i); reintegration tracking via scatter_add (order-non-deterministic on GPU, intentional).
    Gp = F.pad(G, (1, 1, 1, 1), mode="circular")
    sx = _SOBEL_X.to(device).view(1, 1, 3, 3).expand(3, 1, 3, 3)
    sy = _SOBEL_Y.to(device).view(1, 1, 3, 3).expand(3, 1, 3, 3)
    Fx = F.conv2d(Gp, sx, groups=3)  # [B,3,H,W]
    Fy = F.conv2d(Gp, sy, groups=3)

    dt = bp.dt.view(B, 1, 1, 1)
    dx = dt * Fx
    dy = dt * Fy
    mag = torch.sqrt(dx * dx + dy * dy) + 1e-12
    clamp_scale = torch.clamp(mag, max=0.999) / mag
    dx = dx * clamp_scale
    dy = dy * clamp_scale

    y_idx = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, -1, 1)
    x_idx = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, -1)
    tx = x_idx + dx
    ty = y_idx + dy
    x0 = torch.floor(tx)
    y0 = torch.floor(ty)
    fx = tx - x0
    fy = ty - y0
    x0i = torch.remainder(x0, W).long().reshape(B * C, H, W)
    x1i = torch.remainder(x0 + 1, W).long().reshape(B * C, H, W)
    y0i = torch.remainder(y0, H).long().reshape(B * C, H, W)
    y1i = torch.remainder(y0 + 1, H).long().reshape(B * C, H, W)
    fx = fx.reshape(B * C, H, W)
    fy = fy.reshape(B * C, H, W)

    out = torch.zeros(B * C, H * W, device=device, dtype=A.dtype)
    mass = A.reshape(B * C, H, W)
    corners = (
        (y0i, x0i, (1 - fx) * (1 - fy)),
        (y0i, x1i, fx * (1 - fy)),
        (y1i, x0i, (1 - fx) * fy),
        (y1i, x1i, fx * fy),
    )
    for yi, xi, wgt in corners:
        idx = (yi * W + xi).reshape(B * C, H * W)
        out.scatter_add_(1, idx, (mass * wgt).reshape(B * C, H * W))
    A = out.reshape(B, C, H, W)

    # 4. Driven gradient: dissipation then injection. Only non-conservative terms.
    A = A * (1.0 - bp.dissipation.view(B, 1, 1, 1))
    A = _inject(A, bp, H, W, device)
    return A
