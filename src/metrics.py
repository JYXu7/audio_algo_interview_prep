import numpy as np


def compute_signal_power(y: np.ndarray) -> float:
    """Compute average signal power."""
    y = np.asarray(y, dtype=float)
    return float(np.mean(y ** 2))


def compute_noise_power(clean: np.ndarray, test: np.ndarray) -> float:
    """Compute average noise/error power relative to a clean reference."""
    clean = np.asarray(clean, dtype=float)
    test = np.asarray(test, dtype=float)
    noise = test - clean
    return float(np.mean(noise ** 2))


def compute_snr(clean: np.ndarray, test: np.ndarray, eps: float = 1e-12) -> float:
    """Compute SNR in dB using a clean reference and a test signal."""
    p_signal = compute_signal_power(clean)
    p_noise = compute_noise_power(clean, test)
    return float(10 * np.log10((p_signal + eps) / (p_noise + eps)))


def compute_snr_improvement(clean: np.ndarray, noisy: np.ndarray, enhanced: np.ndarray, eps: float = 1e-12) -> float:
    """Compute SNR improvement in dB."""
    snr_in = compute_snr(clean, noisy, eps=eps)
    snr_out = compute_snr(clean, enhanced, eps=eps)
    return float(snr_out - snr_in)
