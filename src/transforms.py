import numpy as np
import librosa


def compute_fft(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-sided FFT magnitude spectrum."""
    y = np.asarray(y, dtype=float)
    N = len(y)
    Y = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(N, d=1 / sr)
    mag = np.abs(Y) / N
    return freqs, mag


def compute_stft(y: np.ndarray, n_fft: int = 1024, hop_length: int = 256, win_length: int | None = None) -> np.ndarray:
    """Compute complex STFT."""
    return librosa.stft(y, n_fft=n_fft, hop_length=hop_length, win_length=win_length)


def compute_istft(D: np.ndarray, hop_length: int = 256, win_length: int | None = None) -> np.ndarray:
    """Invert STFT."""
    return librosa.istft(D, hop_length=hop_length, win_length=win_length)


def amplitude_to_db(S: np.ndarray, ref=np.max) -> np.ndarray:
    """Convert magnitude or complex STFT to dB scale."""
    return librosa.amplitude_to_db(np.abs(S), ref=ref)
