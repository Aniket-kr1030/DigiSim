"""`substrate run`, `substrate search`, `substrate replay`."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from .config import RuleParams, WorldConfig, auto_device, stack_params
from .render import VideoWriter
from .search import SearchConfig, run_search
from .telemetry import TelemetryRecorder
from .world import build_kernels, init_state, step


def _step_fn(device: str):
    # torch.compile pays off over long runs on mps/cuda; skip it on cpu (compile
    # warmup dominates short/CI runs there, see M1 profiling notes).
    return torch.compile(step) if device in ("mps", "cuda") else step


def _simulate(A, bp, kernels, params, ticks, telemetry_every, render_every, out_dir, device, csv_name, video_name, state_name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    step_fn = _step_fn(device)
    recorder = TelemetryRecorder(B=1, every=telemetry_every)
    csv_path = out_dir / csv_name
    video_path = out_dir / video_name

    with VideoWriter(str(video_path)) as vw:
        for tick in range(1, ticks + 1):
            A = step_fn(A, bp, kernels)
            if tick % telemetry_every == 0:
                row = recorder.sample(A, tick)
                recorder.append_csv(str(csv_path), row)
            if tick % render_every == 0:
                vw.append(A[0])

    state_path = out_dir / state_name
    torch.save({"A": A.detach().cpu(), "params": asdict(params)}, state_path)
    return video_path, csv_path, state_path


def cmd_run(args) -> None:
    params = RuleParams.load(args.params) if args.params else RuleParams.random(seed=args.seed)
    device = args.device or auto_device()
    cfg = WorldConfig(H=args.height, W=args.width, B=1, device=device,
                       telemetry_every=args.telemetry_every, render_every=args.render_every)
    bp = stack_params([params], device)
    kernels = build_kernels(bp, cfg.H, cfg.W, device)
    A = init_state(cfg, [params])

    video_path, csv_path, state_path = _simulate(
        A, bp, kernels, params, args.ticks, args.telemetry_every, args.render_every,
        args.out, device, "telemetry.csv", "run.mp4", "final.pt",
    )
    params.save(str(Path(args.out) / "params.json"))
    print(f"wrote {video_path}, {csv_path}, {state_path}")


def cmd_replay(args) -> None:
    state = torch.load(args.state, map_location="cpu")
    params = RuleParams(**state["params"])
    device = args.device or auto_device()
    A = state["A"].to(device)
    H, W = A.shape[-2], A.shape[-1]
    bp = stack_params([params], device)
    kernels = build_kernels(bp, H, W, device)

    out_dir = args.out or str(Path(args.state).parent)
    video_path, csv_path, state_path = _simulate(
        A, bp, kernels, params, args.ticks, args.telemetry_every, args.render_every,
        out_dir, device, "telemetry_replay.csv", "replay.mp4", "final_replay.pt",
    )
    print(f"wrote {video_path}, {csv_path}, {state_path}")


def cmd_search(args) -> None:
    cfg = SearchConfig(
        generations=args.generations, batch=args.batch, out_dir=args.out,
        ticks=args.ticks, H=args.height, W=args.width, seed=args.seed, device=args.device,
        telemetry_every=args.telemetry_every, render_every=args.render_every,
    )
    run_search(cfg)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="substrate")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a single universe.")
    p_run.add_argument("--params", type=str, default=None, help="RuleParams JSON file (random if omitted).")
    p_run.add_argument("--ticks", type=int, default=10000)
    p_run.add_argument("--out", type=str, required=True)
    p_run.add_argument("--height", type=int, default=512)
    p_run.add_argument("--width", type=int, default=512)
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--device", type=str, default=None)
    p_run.add_argument("--telemetry-every", type=int, default=25, dest="telemetry_every")
    p_run.add_argument("--render-every", type=int, default=10, dest="render_every")
    p_run.set_defaults(func=cmd_run)

    p_search = sub.add_parser("search", help="Evolutionary search over RuleParams.")
    p_search.add_argument("--generations", type=int, default=50)
    p_search.add_argument("--batch", type=int, default=32)
    p_search.add_argument("--out", type=str, required=True)
    p_search.add_argument("--ticks", type=int, default=2000)
    p_search.add_argument("--height", type=int, default=512)
    p_search.add_argument("--width", type=int, default=512)
    p_search.add_argument("--seed", type=int, default=0)
    p_search.add_argument("--device", type=str, default=None)
    p_search.add_argument("--telemetry-every", type=int, default=25, dest="telemetry_every")
    p_search.add_argument("--render-every", type=int, default=10, dest="render_every")
    p_search.set_defaults(func=cmd_search)

    p_replay = sub.add_parser("replay", help="Continue a saved universe.")
    p_replay.add_argument("--state", type=str, required=True)
    p_replay.add_argument("--ticks", type=int, default=5000)
    p_replay.add_argument("--out", type=str, default=None, help="Defaults to --state's directory.")
    p_replay.add_argument("--device", type=str, default=None)
    p_replay.add_argument("--telemetry-every", type=int, default=25, dest="telemetry_every")
    p_replay.add_argument("--render-every", type=int, default=10, dest="render_every")
    p_replay.set_defaults(func=cmd_replay)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
