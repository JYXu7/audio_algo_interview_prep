from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import librosa.display


def _maybe_save(save_path: Optional[str | Path]) -> None:
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=150, bbox_inches="tight")


def plot_waveform(y: np.ndarray, sr: int, title: str = "Waveform", figsize: tuple[int, int] = (12, 4), save_path: Optional[str | Path] = None) -> None:
    """Plot waveform in time domain."""
    t = np.arange(len(y)) / sr
    plt.figure(figsize=figsize)
    plt.plot(t, y, linewidth=0.8)
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    _maybe_save(save_path)
    plt.show()


def plot_spectrum(freqs: np.ndarray, mag: np.ndarray, title: str = "Magnitude Spectrum", xlim: Optional[tuple[float, float]] = None, figsize: tuple[int, int] = (12, 4), save_path: Optional[str | Path] = None) -> None:
    """Plot linear magnitude spectrum."""
    plt.figure(figsize=figsize)
    plt.plot(freqs, mag, linewidth=1.0)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Magnitude")
    plt.title(title)
    plt.grid(alpha=0.3)
    if xlim is not None:
        plt.xlim(xlim)
    plt.tight_layout()
    _maybe_save(save_path)
    plt.show()


def plot_spectrum_db(freqs: np.ndarray, mag: np.ndarray, title: str = "Magnitude Spectrum [dB]", xlim: Optional[tuple[float, float]] = None, figsize: tuple[int, int] = (12, 4), eps: float = 1e-12, save_path: Optional[str | Path] = None) -> None:
    """Plot log-magnitude spectrum."""
    mag_db = 20 * np.log10(np.maximum(mag, eps))
    plt.figure(figsize=figsize)
    plt.plot(freqs, mag_db, linewidth=1.0)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Magnitude [dB]")
    plt.title(title)
    plt.grid(alpha=0.3)
    if xlim is not None:
        plt.xlim(xlim)
    plt.tight_layout()
    _maybe_save(save_path)
    plt.show()


def plot_spectrogram(S_db: np.ndarray, sr: int, hop_length: int, title: str = "Spectrogram", y_axis: str = "hz", x_axis: str = "time", figsize: tuple[int, int] = (12, 5), save_path: Optional[str | Path] = None) -> None:
    """Plot spectrogram from dB-scaled STFT magnitude."""
    plt.figure(figsize=figsize)
    librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis=x_axis, y_axis=y_axis)
    plt.colorbar(format="%+2.0f dB")
    plt.title(title)
    plt.tight_layout()
    _maybe_save(save_path)
    plt.show()
