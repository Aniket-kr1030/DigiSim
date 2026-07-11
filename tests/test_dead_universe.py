"""M2: random params, 20 seeds -- >=80% of runs must go inert or noise-saturate by tick 2000.

If this fails, the dynamics are too generous: fix RuleParams.random's ranges, not this test.
"""
import torch

from substrate.config import RuleParams, WorldConfig, stack_params
from substrate.world import build_kernels, init_state, step
from substrate.telemetry import activity, entropy, max_entropy

N_SEEDS = 20
T_TICKS = 2000
SAMPLE_EVERY = 25
INERT_ACTIVITY = 1e-4
SATURATE_ENTROPY_FRAC = 0.9


def test_random_universes_mostly_die_or_saturate():
    cfg = WorldConfig(H=128, W=128, B=N_SEEDS)
    params = [RuleParams.random(seed=s, H=cfg.H, W=cfg.W) for s in range(N_SEEDS)]
    bp = stack_params(params, cfg.device)
    kernels = build_kernels(bp, cfg.H, cfg.W, cfg.device)
    A = init_state(cfg, params)

    prev_sample = A.clone()
    for tick in range(1, T_TICKS + 1):
        A = step(A, bp, kernels)
        if tick % SAMPLE_EVERY == 0 and tick < T_TICKS:
            prev_sample = A.clone()

    act = activity(prev_sample, A)
    ent = entropy(A)
    inert = act < INERT_ACTIVITY
    saturated = ent > SATURATE_ENTROPY_FRAC * max_entropy()
    dead = inert | saturated

    frac_dead = dead.float().mean().item()
    assert frac_dead >= 0.8, (
        f"only {frac_dead:.0%} of random universes died/saturated "
        f"(activity={act.tolist()}, entropy={ent.tolist()})"
    )
