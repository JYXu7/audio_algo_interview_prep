from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.audio_io import save_audio, normalize_audio
from src.signal_gen import generate_sine, add_white_noise
from src.transforms import compute_fft, compute_stft, amplitude_to_db
from src.filters import design_lowpass_butter, apply_zero_phase_iir
from src.visualization import plot_waveform, plot_spectrum_db, plot_spectrogram
from src.metrics import compute_snr


def main() -> None:
    sr = 16000
    duration = 2.0

    outputs_audio = PROJECT_ROOT / "outputs" / "audio"
    outputs_fig = PROJECT_ROOT / "outputs" / "figures"
    outputs_audio.mkdir(parents=True, exist_ok=True)
    outputs_fig.mkdir(parents=True, exist_ok=True)

    y_clean = generate_sine(freq=440, sr=sr, duration=duration, amp=0.8)
    tone_noise = generate_sine(freq=5000, sr=sr, duration=duration, amp=0.08)
    y_noisy, _ = add_white_noise(y_clean + tone_noise, noise_std=0.03, seed=42)
    y_clean = normalize_audio(y_clean)
    y_noisy = normalize_audio(y_noisy)

    b, a = design_lowpass_butter(sr, cutoff_hz=2500, order=4)
    y_filtered = normalize_audio(apply_zero_phase_iir(b, a, y_noisy))

    f_clean, m_clean = compute_fft(y_clean, sr)
    f_noisy, m_noisy = compute_fft(y_noisy, sr)
    D_noisy = compute_stft(y_noisy, n_fft=1024, hop_length=256, win_length=1024)
    S_noisy_db = amplitude_to_db(D_noisy)

    plot_waveform(y_noisy, sr, title="Smoke Test: Noisy Signal", save_path=outputs_fig / "smoke_waveform.png")
    plot_spectrum_db(f_clean, m_clean, title="Smoke Test: Clean Spectrum [dB]", xlim=(0, 8000), save_path=outputs_fig / "smoke_clean_spectrum.png")
    plot_spectrum_db(f_noisy, m_noisy, title="Smoke Test: Noisy Spectrum [dB]", xlim=(0, 8000), save_path=outputs_fig / "smoke_noisy_spectrum.png")
    plot_spectrogram(S_noisy_db, sr, 256, title="Smoke Test: Noisy Spectrogram", save_path=outputs_fig / "smoke_noisy_spectrogram.png")

    save_audio(outputs_audio / "smoke_clean.wav", y_clean, sr)
    save_audio(outputs_audio / "smoke_noisy.wav", y_noisy, sr)
    save_audio(outputs_audio / "smoke_filtered.wav", y_filtered, sr)

    print("Smoke test completed.")
    print(f"Input SNR relative to clean: {compute_snr(y_clean, y_noisy):.2f} dB")
    print(f"Output SNR relative to clean: {compute_snr(y_clean, y_filtered):.2f} dB")
    print(f"Artifacts saved under: {outputs_audio} and {outputs_fig}")


if __name__ == "__main__":
    main()
