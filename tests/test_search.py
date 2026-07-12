"""M4: search runs N generations, batched, resumable, champion MP4 exists,
fitness is non-decreasing for the elite (best-of-generation)."""
import json
from pathlib import Path

import pytest

from substrate.search import SearchConfig, run_search, _log_path


def _tiny_cfg(out_dir: str, generations: int, seed: int = 0) -> SearchConfig:
    return SearchConfig(
        generations=generations,
        batch=8,
        out_dir=out_dir,
        ticks=300,
        H=32,
        W=32,
        telemetry_every=25,
        render_every=25,
        device="cpu",
        seed=seed,
    )


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def test_search_runs_and_produces_artifacts(tmp_path):
    out_dir = str(tmp_path / "s1")
    cfg = _tiny_cfg(out_dir, generations=3)
    run_search(cfg)

    log_path = _log_path(cfg)
    assert log_path.exists()
    entries = _read_jsonl(log_path)
    assert len(entries) == 3
    assert [e["generation"] for e in entries] == [0, 1, 2]

    for gen in range(3):
        mp4 = Path(out_dir) / "champions" / f"gen_{gen:04d}.mp4"
        assert mp4.exists() and mp4.stat().st_size > 0

    champion_fitness = [e["champion_fitness"] for e in entries]
    assert all(b >= a - 1e-6 for a, b in zip(champion_fitness, champion_fitness[1:])), (
        f"champion fitness decreased across generations: {champion_fitness}"
    )


def test_search_is_resumable(tmp_path):
    out_dir = str(tmp_path / "s2")
    cfg2 = _tiny_cfg(out_dir, generations=2)
    run_search(cfg2)
    entries_after_2 = _read_jsonl(_log_path(cfg2))
    assert len(entries_after_2) == 2

    cfg4 = _tiny_cfg(out_dir, generations=4)
    run_search(cfg4)
    entries_after_4 = _read_jsonl(_log_path(cfg4))
    assert len(entries_after_4) == 4
    assert [e["generation"] for e in entries_after_4] == [0, 1, 2, 3]

    # The first two logged generations must be untouched by the resumed run.
    assert entries_after_4[0] == entries_after_2[0]
    assert entries_after_4[1] == entries_after_2[1]

    for gen in range(4):
        mp4 = Path(out_dir) / "champions" / f"gen_{gen:04d}.mp4"
        assert mp4.exists() and mp4.stat().st_size > 0
