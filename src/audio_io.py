from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import librosa
import soundfile as sf


def load_audio(path: str | Path, sr: Optional[int] = None, mono: bool = True) -> Tuple[np.ndarray, int]:
    """Load audio with librosa."""
    y, sr = librosa.load(path, sr=sr, mono=mono)
    return y.astype(float), int(sr)


def save_audio(path: str | Path, y: np.ndarray, sr: int) -> None:
    """Save audio to disk, creating parent directories when needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, y, sr)


def normalize_audio(y: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Peak-normalize audio to [-1, 1]."""
    y = np.asarray(y, dtype=float)
    peak = np.max(np.abs(y))
    if peak < eps:
        return y.copy()
    return y / peak


def get_duration(y: np.ndarray, sr: int) -> float:
    """Return duration in seconds."""
    return float(len(y) / sr)
