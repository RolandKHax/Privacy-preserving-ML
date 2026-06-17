"""Differential privacy accounting and clipping utilities."""

from __future__ import annotations

import math
import random
from typing import List, Sequence

from .model import l2_norm


def clip_by_l2(values: Sequence[float], max_norm: float) -> List[float]:
    """Clip a vector to a maximum L2 norm."""

    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    norm = l2_norm(values)
    if norm <= max_norm:
        return list(values)
    factor = max_norm / (norm + 1e-12)
    return [value * factor for value in values]


def add_gaussian_noise(
    values: Sequence[float],
    noise_std: float,
    rng: random.Random,
) -> List[float]:
    """Add iid Gaussian noise to a vector."""

    if noise_std < 0:
        raise ValueError("noise_std must be non-negative")
    return [value + rng.gauss(0.0, noise_std) for value in values]


def approximate_fedavg_epsilon(
    rounds: int,
    sampling_rate: float,
    noise_multiplier: float,
    delta: float,
) -> float:
    """Approximate epsilon for subsampled Gaussian DP-FedAvg.

    This lightweight accountant is intentionally conservative and documented in
    the report. It uses a common high-level approximation:

        epsilon ~= q * sqrt(2T log(1/delta)) / sigma + T q^2 / sigma^2

    where q is client sampling rate, T the number of rounds and sigma the noise
    multiplier. It is sufficient for comparing privacy/utility trade-offs in a
    mini-project; production work should use Opacus, TensorFlow Privacy or an
    RDP accountant.
    """

    if rounds <= 0:
        raise ValueError("rounds must be positive")
    if not 0 < sampling_rate <= 1:
        raise ValueError("sampling_rate must be in (0, 1]")
    if noise_multiplier <= 0:
        return math.inf
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")

    privacy_term = sampling_rate * math.sqrt(2.0 * rounds * math.log(1.0 / delta)) / noise_multiplier
    composition_term = rounds * (sampling_rate**2) / (noise_multiplier**2)
    return privacy_term + composition_term

