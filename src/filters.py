import numpy as np
import scipy.signal as signal


def my_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Full 1D convolution implemented from scratch."""
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float)
    Nx = len(x)
    Nh = len(h)
    Ny = Nx + Nh - 1
    y = np.zeros(Ny, dtype=float)
    for n in range(Ny):
        s = 0.0
        for k in range(Nx):
            h_idx = n - k
            if 0 <= h_idx < Nh:
                s += x[k] * h[h_idx]
        y[n] = s
    return y


def moving_average_kernel(kernel_size: int) -> np.ndarray:
    """Return a moving-average FIR kernel."""
    return np.ones(kernel_size, dtype=float) / kernel_size


def moving_average_filter(y: np.ndarray, kernel_size: int) -> np.ndarray:
    """Apply moving-average smoothing with same-length output."""
    h = moving_average_kernel(kernel_size)
    return np.convolve(y, h, mode="same")


def design_lowpass_butter(sr: int, cutoff_hz: float, order: int = 4):
    """Design Butterworth low-pass IIR filter."""
    nyq = 0.5 * sr
    Wn = cutoff_hz / nyq
    b, a = signal.butter(order, Wn, btype="low")
    return b, a


def design_lowpass_fir(sr: int, cutoff_hz: float, numtaps: int = 101) -> np.ndarray:
    """Design FIR low-pass filter using window method."""
    nyq = 0.5 * sr
    cutoff_norm = cutoff_hz / nyq
    return signal.firwin(numtaps=numtaps, cutoff=cutoff_norm, pass_zero="lowpass")


def apply_iir_filter(b, a, y: np.ndarray) -> np.ndarray:
    """Apply causal IIR filter."""
    return signal.lfilter(b, a, y)


def apply_fir_filter(h: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Apply FIR filter as a standard filter difference equation."""
    return signal.lfilter(h, [1.0], y)


def apply_zero_phase_iir(b, a, y: np.ndarray) -> np.ndarray:
    """Apply zero-phase forward-backward IIR filtering (offline only)."""
    return signal.filtfilt(b, a, y)
