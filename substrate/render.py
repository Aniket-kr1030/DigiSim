"""Tensor -> PNG/MP4. Total density as luminance, channels tinted by a fixed palette on near-black."""
from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

# channel -> RGB tint. Color = sum_c channel_c * PALETTE[c]; A ~ 0 gives near-black.
PALETTE = np.array([
    [1.00, 0.25, 0.15],  # channel 0: warm red/orange
    [0.20, 1.00, 0.35],  # channel 1: green
    [0.25, 0.45, 1.00],  # channel 2: blue/cyan
], dtype=np.float32)


def frame_from_state(A: torch.Tensor, gain: float = 4.0) -> np.ndarray:
    """A: [C,H,W] -> uint8 [H,W,3] RGB frame."""
    a = A.detach().to("cpu").clamp_min(0).numpy()
    C = a.shape[0]
    rgb = np.tensordot(a, PALETTE[:C], axes=([0], [0]))  # [H,W,3]
    rgb = 1.0 - np.exp(-gain * rgb)  # soft tone-map so bright spots don't just clip
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def save_png(path: str, A: torch.Tensor, gain: float = 4.0) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(path, frame_from_state(A, gain))


class VideoWriter:
    """1 frame per `render_every` ticks is the caller's job; this just appends frames."""

    def __init__(self, path: str, fps: int = 30):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._writer = imageio.get_writer(path, fps=fps, macro_block_size=None)

    def append(self, A: torch.Tensor, gain: float = 4.0) -> None:
        self._writer.append_data(frame_from_state(A, gain))

    def close(self) -> None:
        self._writer.close()

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
