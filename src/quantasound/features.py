"""Audio preprocessing implemented with SciPy and PyTorch primitives."""
from __future__ import annotations

import numpy as np
import torch
from functools import lru_cache
from scipy.signal import resample_poly


def resample_mono(audio: np.ndarray, source_rate: int, target_rate: int = 16000) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1, dtype=np.float32)
    if audio.ndim != 1 or not audio.size or source_rate <= 0 or target_rate <= 0:
        raise ValueError("Expected non-empty mono/stereo audio and positive sample rates")
    if not np.isfinite(audio).all():
        raise ValueError("Audio must contain only finite samples")
    if source_rate != target_rate:
        from math import gcd
        divisor = gcd(source_rate, target_rate)
        audio = resample_poly(audio, target_rate // divisor, source_rate // divisor).astype(np.float32)
    return audio


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


@lru_cache(maxsize=16)
def _frontend_filters(n_fft: int, n_mels: int):
    """Reuse fixed CPU filters across windows; outputs are never mutated."""
    window = torch.hann_window(n_fft)
    mel_min = _hz_to_mel(torch.tensor(0.0))
    mel_max = _hz_to_mel(torch.tensor(8000.0))
    mel_points = torch.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    bins = torch.floor((n_fft + 1) * hz_points / 16000.0).long().clamp(0, n_fft // 2)
    bank = torch.zeros(n_mels, n_fft // 2 + 1)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1:m + 2].tolist()
        if center > left:
            bank[m - 1, left:center] = torch.arange(left, center) - left
            bank[m - 1, left:center] /= center - left
        if right > center:
            bank[m - 1, center:right] = (right - torch.arange(center, right)) / (right - center)
    return window, bank


def log_mel_spectrogram(
    audio: np.ndarray,
    sample_rate: int = 16000,
    duration_s: float = 4.0,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 128,
) -> torch.Tensor:
    """Return a custom triangular-filterbank log-Mel tensor (1, n_mels, frames)."""
    samples = resample_mono(audio, sample_rate, 16000)
    target_length = int(16000 * duration_s)
    if samples.size > target_length:
        samples = samples[:target_length]
    elif samples.size < target_length:
        samples = np.pad(samples, (0, target_length - samples.size))
    waveform = torch.from_numpy(samples.copy())
    window, bank = _frontend_filters(n_fft, n_mels)
    spectrum = torch.stft(waveform, n_fft=n_fft, hop_length=hop_length,
                          win_length=n_fft, window=window, return_complex=True,
                          center=True).abs().square()

    mel = bank @ spectrum
    return torch.log(mel.clamp_min(1e-10)).unsqueeze(0)
