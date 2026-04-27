from typing import Iterable, Tuple

import numpy as np


def generate_sine(freq: float, sr: int, duration: float, amp: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """Generate a sine wave."""
    t = np.arange(int(sr * duration)) / sr
    return amp * np.sin(2 * np.pi * freq * t + phase)


def generate_multi_tone(freqs: Iterable[float], sr: int, duration: float, amp: float = 0.5) -> np.ndarray:
    """Generate a sum of sine waves and normalize by number of tones."""
    freqs = list(freqs)
    t = np.arange(int(sr * duration)) / sr
    y = np.zeros_like(t, dtype=float)
    for f in freqs:
        y += amp * np.sin(2 * np.pi * f * t)
    if freqs:
        y /= len(freqs)
    return y


def add_white_noise(y: np.ndarray, noise_std: float = 0.02, seed: int | None = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Add white Gaussian noise with fixed standard deviation."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=noise_std, size=len(y))
    return y + noise, noise


def add_noise_by_snr(y: np.ndarray, snr_db: float, seed: int | None = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Add white Gaussian noise to reach a target SNR relative to clean signal power."""
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    signal_power = np.mean(y ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise_std = np.sqrt(noise_power)
    noise = rng.normal(loc=0.0, scale=noise_std, size=len(y))
    return y + noise, noise


def generate_impulse(length: int, position: int = 0) -> np.ndarray:
    """Generate a unit impulse."""
    x = np.zeros(length, dtype=float)
    x[position] = 1.0
    return x
