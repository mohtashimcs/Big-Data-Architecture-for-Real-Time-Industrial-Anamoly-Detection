"""Synthetic machine fleet with known fault onsets, one fault type at a time."""
from __future__ import annotations

import numpy as np

FAULTS = ("spike", "level_shift", "slow_drift", "correlation_break",
          "dynamics_change", "noise_increase", "stuck_sensor")
N_CHANNELS = 8


def make_asset(rng: np.random.Generator, length: int = 400, fault: str | None = None,
               onset: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """One machine: (samples, context). Healthy when `fault` is None.

    Each machine has its own offset, and its load changes the level of every
    channel, so neither a raw threshold nor a fleet average separates faults.
    """
    shared = np.random.default_rng(12345)  # physics common to the whole fleet
    mix, load_gain, load_curve = (shared.normal(size=(3, N_CHANNELS)),
                                  shared.normal(0, 3, N_CHANNELS), shared.normal(0, 1.5, N_CHANNELS))
    load = np.repeat(rng.uniform(-1, 1, length // 25 + 1), 25)[:length]
    freq = np.full(length, 0.3)
    if fault == "dynamics_change":
        freq[onset:] = 0.9
    phase = rng.uniform(0, 2 * np.pi) + np.cumsum(freq)
    slow = np.zeros(length)
    for t in range(1, length):
        slow[t] = 0.8 * slow[t - 1] + rng.normal(0, 0.6)
    noise = rng.normal(0, 0.3, (length, N_CHANNELS))
    if fault == "noise_increase":
        noise[onset:] *= 2.0
    x = np.stack([np.sin(phase), np.cos(phase), slow], 1) @ mix + noise
    ch = int(rng.integers(N_CHANNELS))
    if fault == "correlation_break":  # same marginal spread, no longer tied to the others
        x[onset:, ch] = rng.permutation(x[onset:, ch])
    x += load[:, None] * load_gain + load[:, None] ** 2 * load_curve + rng.normal(0, 1.0, N_CHANNELS)
    if fault == "spike":
        x[onset, ch] += 4.0
    elif fault == "level_shift":
        x[onset:, ch] += 1.0
    elif fault == "slow_drift":
        x[onset:, ch] += np.linspace(0, 2.0, length - onset)
    elif fault == "stuck_sensor":
        x[onset:, ch] = x[onset, ch]
    elif fault is not None and fault not in FAULTS:
        raise ValueError(f"unknown fault {fault!r}")
    return x, load[:, None]
