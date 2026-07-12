"""Evolutionary search over RuleParams, B universes per generation on-GPU simultaneously."""
from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch

from .config import RuleParams, WorldConfig, auto_device, stack_params
from .render import VideoWriter
from .telemetry import SATURATE_ENTROPY_FRAC, TelemetryRecorder, max_entropy
from .world import build_kernels, init_state, step

FLATLINE_ACTIVITY = 1e-5
FITNESS_PERSISTENCE_WEIGHT = 0.3


@dataclass
class SearchConfig:
    generations: int
    batch: int
    out_dir: str
    ticks: int = 2000
    H: int = 512
    W: int = 512
    telemetry_every: int = 25
    render_every: int = 10
    elite_frac: float = 0.25
    fresh_frac: float = 0.10
    mutation_sigma_frac: float = 0.10
    seed: int = 0
    device: Optional[str] = None

    def device_or_auto(self) -> str:
        return self.device or auto_device()


def initial_population(cfg: SearchConfig) -> List[RuleParams]:
    return [RuleParams.random(seed=cfg.seed * 100_003 + i, H=cfg.H, W=cfg.W) for i in range(cfg.batch)]


def compute_fitness(recorder: TelemetryRecorder) -> torch.Tensor:
    """fitness = replication_score + 0.3*persistence; flatline/saturate universes score 0."""
    rep = recorder.replication_score()
    pers = recorder.persistence()
    fitness = rep + FITNESS_PERSISTENCE_WEIGHT * pers

    last_activity = recorder.history["activity"][-1]
    last_entropy = recorder.history["entropy"][-1]
    flatline = last_activity < FLATLINE_ACTIVITY
    saturate = last_entropy > SATURATE_ENTROPY_FRAC * max_entropy()
    return torch.where(flatline | saturate, torch.zeros_like(fitness), fitness)


def evaluate_population(
    params_list: List[RuleParams], cfg: SearchConfig, step_fn=step
) -> Tuple[torch.Tensor, TelemetryRecorder, torch.Tensor]:
    device = cfg.device_or_auto()
    B = len(params_list)
    wcfg = WorldConfig(H=cfg.H, W=cfg.W, B=B, device=device, telemetry_every=cfg.telemetry_every)
    bp = stack_params(params_list, device)
    kernels = build_kernels(bp, cfg.H, cfg.W, device)
    A = init_state(wcfg, params_list)

    window = max(4, cfg.ticks // cfg.telemetry_every // 2)
    recorder = TelemetryRecorder(B=B, window=window, every=cfg.telemetry_every)
    for tick in range(1, cfg.ticks + 1):
        A = step_fn(A, bp, kernels)
        if tick % cfg.telemetry_every == 0:
            recorder.sample(A, tick)

    fitness = compute_fitness(recorder)
    return fitness, recorder, A


def evolve_population(
    params_list: List[RuleParams], fitness: torch.Tensor, cfg: SearchConfig, gen_idx: int
) -> List[RuleParams]:
    """Keep top elite_frac, refill with Gaussian-mutated elite copies + fresh_frac random."""
    B = len(params_list)
    order = sorted(range(B), key=lambda i: fitness[i].item(), reverse=True)
    n_elite = max(1, round(cfg.elite_frac * B))
    n_fresh = min(max(0, round(cfg.fresh_frac * B)), B - n_elite)
    n_mut = B - n_elite - n_fresh

    elites = [params_list[i] for i in order[:n_elite]]
    new_pop = list(elites)
    rng = random.Random(cfg.seed * 1_299_827 + gen_idx)
    for k in range(n_mut):
        parent = elites[k % len(elites)]
        new_pop.append(parent.mutated(seed=rng.randrange(1 << 30), sigma_frac=cfg.mutation_sigma_frac))
    for _ in range(n_fresh):
        new_pop.append(RuleParams.random(seed=rng.randrange(1 << 30), H=cfg.H, W=cfg.W))
    return new_pop


def _log_path(cfg: SearchConfig) -> Path:
    return Path(cfg.out_dir) / "generations.jsonl"


def _read_last_generation(cfg: SearchConfig) -> Optional[dict]:
    path = _log_path(cfg)
    if not path.exists():
        return None
    last = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                last = line
    return json.loads(last) if last is not None else None


def load_resume_state(cfg: SearchConfig) -> Optional[Tuple[int, List[RuleParams]]]:
    """Reconstruct the population that should run next from the last logged generation."""
    entry = _read_last_generation(cfg)
    if entry is None:
        return None
    gen = entry["generation"]
    params_list = [RuleParams(**p) for p in entry["params"]]
    fitness = torch.tensor(entry["fitness"])
    next_pop = evolve_population(params_list, fitness, cfg, gen)
    return gen + 1, next_pop


def log_generation(cfg: SearchConfig, gen_idx: int, params_list: List[RuleParams], fitness: torch.Tensor) -> None:
    path = _log_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "generation": gen_idx,
        "fitness": [float(f) for f in fitness.tolist()],
        "params": [asdict(p) for p in params_list],
        "champion_idx": int(torch.argmax(fitness).item()),
        "champion_fitness": float(fitness.max().item()),
    }
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def render_champion(cfg: SearchConfig, champion_params: RuleParams, gen_idx: int, step_fn=step) -> Path:
    """Re-simulate the champion alone (B=1) so its MP4 covers the full run, not just the batch's frames."""
    device = cfg.device_or_auto()
    wcfg = WorldConfig(H=cfg.H, W=cfg.W, B=1, device=device)
    bp = stack_params([champion_params], device)
    kernels = build_kernels(bp, cfg.H, cfg.W, device)
    A = init_state(wcfg, [champion_params])

    video_path = Path(cfg.out_dir) / "champions" / f"gen_{gen_idx:04d}.mp4"
    with VideoWriter(str(video_path)) as vw:
        for tick in range(1, cfg.ticks + 1):
            A = step_fn(A, bp, kernels)
            if tick % cfg.render_every == 0:
                vw.append(A[0])
    return video_path


def run_search(cfg: SearchConfig, log=print) -> List[RuleParams]:
    # Compile once and reuse across generations/shapes (batched eval vs B=1 champion
    # render): torch.compile caches per input shape internally, so a single wrapper
    # here avoids re-tracing every generation. Skipped on cpu (compile warmup isn't
    # worth it for short/CI runs there).
    device = cfg.device_or_auto()
    step_fn = torch.compile(step) if device in ("mps", "cuda") else step

    resume = load_resume_state(cfg)
    start_gen, params_list = resume if resume is not None else (0, initial_population(cfg))
    if resume is not None:
        log(f"resuming from generation {start_gen}/{cfg.generations}", flush=True)

    for gen in range(start_gen, cfg.generations):
        t0 = time.time()
        fitness, _recorder, _A = evaluate_population(params_list, cfg, step_fn=step_fn)
        log_generation(cfg, gen, params_list, fitness)
        champion_idx = int(torch.argmax(fitness).item())
        render_champion(cfg, params_list[champion_idx], gen, step_fn=step_fn)
        elapsed = time.time() - t0
        log(
            f"[gen {gen:04d}/{cfg.generations}] "
            f"champion_fitness={fitness.max().item():.6f} "
            f"mean_fitness={fitness.mean().item():.6f} "
            f"nonzero={int((fitness > 0).sum().item())}/{len(params_list)} "
            f"({elapsed:.1f}s)",
            flush=True,
        )
        params_list = evolve_population(params_list, fitness, cfg, gen)

    return params_list
