"""M1: with dissipation=injection=0, total mass must drift < 1e-3 relative over 1000 ticks."""
import torch

from substrate.config import RuleParams, WorldConfig, stack_params
from substrate.world import build_kernels, init_state, step


def test_mass_conservation_no_dissipation_no_injection():
    torch.manual_seed(0)
    cfg = WorldConfig(H=128, W=128, B=2, device="cpu")
    params = [RuleParams.random(seed=s, H=cfg.H, W=cfg.W) for s in range(cfg.B)]
    for p in params:
        p.dissipation = 0.0
        p.injection_rate = 0.0

    bp = stack_params(params, cfg.device)
    kernels = build_kernels(bp, cfg.H, cfg.W, cfg.device)
    A = init_state(cfg, params)
    mass0 = A.sum(dim=(1, 2, 3)).clone()

    for _ in range(1000):
        A = step(A, bp, kernels)

    mass1 = A.sum(dim=(1, 2, 3))
    rel_drift = ((mass1 - mass0).abs() / mass0).max().item()
    assert rel_drift < 1e-3, f"relative mass drift {rel_drift} exceeds 1e-3"


def test_no_nans_over_1000_ticks():
    torch.manual_seed(1)
    cfg = WorldConfig(H=128, W=128, B=1, device="cpu")
    params = [RuleParams.random(seed=42, H=cfg.H, W=cfg.W)]
    params[0].dissipation = 0.0
    params[0].injection_rate = 0.0
    bp = stack_params(params, cfg.device)
    kernels = build_kernels(bp, cfg.H, cfg.W, cfg.device)
    A = init_state(cfg, params)
    for _ in range(1000):
        A = step(A, bp, kernels)
    assert torch.isfinite(A).all()
