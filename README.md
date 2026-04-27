# Audio Algorithm Interview Prep

A small hands-on project for preparing audio algorithm engineer interviews.

This repository is a structured DSP-first practice project covering the early foundations of audio signal processing, including:

- audio I/O and waveform analysis
- convolution and LTI systems
- FFT and spectrum analysis
- STFT and spectrogram visualization
- FIR / IIR filter basics
- a minimal audio analysis and processing pipeline

The goal is not to build a production-level speech enhancement system, but to build a solid foundation for understanding how signals and noise behave in time, frequency, and time-frequency domains, and how simple baseline methods affect them.

## Project Structure

```text
audio_algo_interview_prep/
│
├─ README.md
├─ requirements.txt
├─ .gitignore
│
├─ data/
│  ├─ raw/
│  ├─ processed/
│  └─ generated/
│
├─ notebooks/
│  ├─ day1_audio_basics.ipynb
│  ├─ day2_convolution_and_lti.ipynb
│  ├─ day3_fft_and_spectrum.ipynb
│  ├─ day4_stft_and_spectrogram.ipynb
│  ├─ day5_filters_fir_iir.ipynb
│  └─ day6_mini_audio_analysis_pipeline.ipynb
│
├─ src/
│  ├─ __init__.py
│  ├─ audio_io.py
│  ├─ signal_gen.py
│  ├─ visualization.py
│  ├─ transforms.py
│  ├─ filters.py
│  └─ metrics.py
│
├─ outputs/
│  ├─ audio/
│  └─ figures/
│
└─ scripts/
   └─ smoke_test.py
```

## Environment

Recommended dependencies:

- numpy
- scipy
- matplotlib
- librosa
- soundfile
- pandas
- jupyter

Install with:

```bash
pip install -r requirements.txt
```

## Learning Progress

### Day 1 - Audio Basics
- loading WAV files
- inspecting sample rate, duration, and waveform
- normalization
- clipping and saving audio segments

### Day 2 - Convolution and LTI Systems
- impulse response
- manual 1D convolution
- moving average filtering
- basic smoothing of noisy signals

### Day 3 - FFT and Spectrum Analysis
- FFT of pure tones, multi-tone signals, and noisy signals
- comparison between clean and noisy spectra
- effect of signal duration on frequency resolution

### Day 4 - STFT and Spectrogram
- STFT of synthetic and real audio
- spectrogram visualization
- effect of `n_fft` and `hop_length`

### Day 5 - FIR / IIR Filters
- designing low-pass FIR and IIR filters
- visualizing frequency response
- applying filters to synthetic and real signals
- comparing `lfilter` and `filtfilt`

### Day 6 - Mini Audio Analysis and Processing Pipeline
- constructing noisy scenarios from clean speech
- comparing waveform, spectrum, and spectrogram
- applying moving average smoothing and IIR low-pass filtering
- evaluating results with simple SNR comparisons

## Core Observations

### White Noise
White noise appears as random perturbations in the waveform and raises the spectral floor over a broad frequency range in both the spectrum and spectrogram.

### Tone Interference
Tone interference appears as a narrowband peak at a specific frequency, which makes it easier to suppress with a frequency-selective filter.

### Moving Average Filtering
Moving average smoothing can reduce rapid fluctuations but also blurs speech details, especially when the kernel size becomes too large.

### Low-pass Filtering
Low-pass filtering is more effective for high-frequency narrowband interference than for broadband white noise, because speech and white noise overlap heavily in frequency.

## Limitations

The current project only implements very simple baseline methods:

- moving average smoothing
- basic low-pass filtering

These methods:
- do not explicitly model speech and noise separately
- do not adapt to time-varying noise conditions
- do not optimize perceptual speech quality

So this project should be treated as a foundation for more advanced work such as:
- spectral subtraction
- Wiener filtering
- adaptive filtering (LMS / NLMS)
- AEC / ANC related methods
- deep learning based speech enhancement

## Next Steps

Planned extensions:
- implement spectral subtraction
- implement Wiener filtering
- build a simple adaptive filtering demo
- add objective metrics beyond SNR
- compare traditional DSP baselines with a small PyTorch speech enhancement model

## Quick Start

Run the smoke test to generate synthetic audio and basic figures:

```bash
python scripts/smoke_test.py
```

## License

For interview preparation and educational use.
