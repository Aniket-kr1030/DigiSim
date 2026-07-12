"""M3: telemetry correctness on synthetic tensors with known ground truth."""
import math

import torch

from substrate.telemetry import (
    TelemetryRecorder, activity, entropy, mass, max_entropy, n_structures,
)


def _blank(B=1, C=3, H=64, W=64):
    return torch.zeros(B, C, H, W)


def test_mass_sums_all_channels_and_pixels():
    A = _blank(B=2)
    A[0, 0, 0, 0] = 3.0
    A[0, 1, 5, 5] = 2.0
    A[1, 2].fill_(1.0)
    m = mass(A)  # [B,C]
    assert torch.allclose(m[0], torch.tensor([3.0, 2.0, 0.0]))
    assert torch.allclose(m[1], torch.tensor([0.0, 0.0, 64.0 * 64.0]))


def test_activity_is_mean_abs_delta():
    A1 = _blank(B=1, C=1, H=4, W=4)
    A2 = _blank(B=1, C=1, H=4, W=4)
    A2[0, 0, 0, 0] = 1.0
    A2[0, 0, 1, 1] = -1.0
    act = activity(A1, A2)
    assert torch.allclose(act, torch.tensor([2.0 / 16.0]))


def test_entropy_zero_for_uniform_field():
    """A perfectly flat field has one histogram bin populated -> zero entropy."""
    A = torch.full((1, 3, 32, 32), 0.5 / 3)
    ent = entropy(A)
    assert torch.allclose(ent, torch.zeros(1), atol=1e-5)


def test_entropy_one_bit_for_even_two_way_split():
    """Half the pixels at density 0, half at density 1 -> exactly bins 0 and 63 populated
    with equal mass -> Shannon entropy of 1 bit."""
    density = torch.zeros(32, 32)
    density[:, 16:] = 1.0  # half the pixels high, half low
    A = torch.zeros(1, 3, 32, 32)
    A[0, 0] = density  # total density across channels == `density` (other channels 0)
    ent = entropy(A)
    assert torch.allclose(ent, torch.tensor([1.0]), atol=1e-4)


def test_entropy_max_for_uniform_histogram():
    """64 distinct equally-populated density levels -> maximal entropy log2(64) = 6 bits."""
    bins = 64
    reps = 16
    values = torch.arange(bins, dtype=torch.float32).repeat_interleave(reps)
    assert values.numel() == bins * reps
    side = int(math.sqrt(values.numel()))
    values = values[: side * side].reshape(side, side)
    A = torch.zeros(1, 3, side, side)
    A[0, 0] = values
    ent = entropy(A)
    assert torch.allclose(ent, torch.tensor([max_entropy(bins)]), atol=1e-3)


def _square_blob(H, W, top, left, size, value=1.0):
    img = torch.zeros(H, W)
    img[top:top + size, left:left + size] = value
    return img


def test_n_structures_counts_disjoint_blobs_above_min_area():
    H = W = 64
    density = torch.zeros(H, W)
    # Three 6x6=36px blobs (>=20px, counted), well separated.
    density += _square_blob(H, W, 4, 4, 6)
    density += _square_blob(H, W, 4, 30, 6)
    density += _square_blob(H, W, 40, 4, 6)
    # One 3x3=9px blob (<20px, must NOT be counted), far from the others.
    density += _square_blob(H, W, 40, 40, 3)
    A = torch.zeros(1, 3, H, W)
    A[0, 0] = density
    counts = n_structures(A, theta=0.5, min_area=20)
    assert counts.tolist() == [3]


def test_n_structures_zero_when_nothing_above_threshold():
    A = torch.zeros(1, 3, 32, 32)
    counts = n_structures(A, theta=0.1, min_area=20)
    assert counts.tolist() == [0]


def test_n_structures_merges_touching_blobs_into_one():
    H = W = 32
    density = torch.zeros(H, W)
    # Two adjacent (touching) 6x6 blobs should merge into a single component.
    density += _square_blob(H, W, 4, 4, 6)
    density += _square_blob(H, W, 4, 10, 6)
    A = torch.zeros(1, 3, H, W)
    A[0, 0] = density
    counts = n_structures(A, theta=0.5, min_area=20)
    assert counts.tolist() == [1]


def test_n_structures_respects_toroidal_wraparound():
    """A blob straddling the boundary must be counted as one component, not two."""
    H = W = 32
    density = torch.zeros(H, W)
    density[:6, :3] = 1.0
    density[:6, -3:] = 1.0  # wraps around to join the first patch
    A = torch.zeros(1, 3, H, W)
    A[0, 0] = density
    counts = n_structures(A, theta=0.5, min_area=20)
    assert counts.tolist() == [1]


def test_n_structures_batched_independent_per_universe():
    H = W = 32
    d0 = _square_blob(H, W, 4, 4, 6)
    d1 = _square_blob(H, W, 4, 4, 6) + _square_blob(H, W, 20, 20, 6)
    A = torch.zeros(2, 3, H, W)
    A[0, 0] = d0
    A[1, 0] = d1
    counts = n_structures(A, theta=0.5, min_area=20)
    assert counts.tolist() == [1, 2]


def test_replication_score_positive_slope_when_structures_grow():
    rec = TelemetryRecorder(B=1, window=10)
    for i, n in enumerate([1, 1, 2, 2, 3, 3, 4, 4, 5, 5]):
        A = torch.zeros(1, 3, 8, 8)
        # activity kept bounded (nonzero, <0.5) and mass constant across samples.
        A[0, 0, 0, 0] = 0.01 * (i + 1)
        rec.history["tick"].append(i * 25)
        rec.history["mass"].append(torch.tensor([10.0]))
        rec.history["activity"].append(torch.tensor([0.01]))
        rec.history["n_structures"].append(torch.tensor([n]))
    score = rec.replication_score()
    assert score[0].item() > 0


def test_replication_score_zero_when_mass_unstable():
    rec = TelemetryRecorder(B=1, window=10)
    for i, n in enumerate([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]):
        rec.history["tick"].append(i * 25)
        rec.history["mass"].append(torch.tensor([10.0 * (1 + i)]))  # runaway mass
        rec.history["activity"].append(torch.tensor([0.01]))
        rec.history["n_structures"].append(torch.tensor([n]))
    score = rec.replication_score()
    assert score[0].item() == 0.0


def test_persistence_fraction():
    rec = TelemetryRecorder(B=1, window=4)
    for n, act in [(1, 0.01), (3, 0.01), (4, 0.01), (2, 0.01)]:
        rec.history["tick"].append(0)
        rec.history["mass"].append(torch.tensor([10.0]))
        rec.history["activity"].append(torch.tensor([act]))
        rec.history["n_structures"].append(torch.tensor([n]))
    # 2 of 4 samples have n_structures >= 3
    assert torch.allclose(rec.persistence(), torch.tensor([0.5]))
