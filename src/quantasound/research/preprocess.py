"""Bounded WAV decoding and deterministic log-Mel window preparation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from quantasound.features import log_mel_spectrogram, resample_mono


@dataclass(frozen=True)
class AudioWindow:
    start_s: float
    end_s: float
    features: torch.Tensor
    padded: bool


def read_wav_mono(path: Path, target_rate: int = 16000, max_duration_s: float = 120.0) -> np.ndarray:
    """Read local PCM WAV with a bound; never changes source files."""
    if target_rate <= 0 or max_duration_s <= 0:
        raise ValueError("Rates and duration limit must be positive")
    rate, audio = wavfile.read(path)
    if audio.ndim not in (1, 2) or not len(audio):
        raise ValueError("Expected non-empty mono or multichannel WAV")
    if len(audio) / rate > max_duration_s:
        raise ValueError("Audio exceeds configured in-memory duration limit")
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        scale = max(abs(int(info.min)), int(info.max))
        normalized = audio.astype(np.float32) / scale
    elif np.issubdtype(audio.dtype, np.floating):
        normalized = audio.astype(np.float32)
    else:
        raise ValueError("Unsupported WAV sample format")
    if not np.isfinite(normalized).all() or np.max(np.abs(normalized)) > 1.0001:
        raise ValueError("Audio contains non-finite or out-of-range samples")
    return resample_mono(normalized, int(rate), target_rate)


def iter_logmel_windows(audio: np.ndarray, sample_rate: int = 16000,
                        window_s: float = 4.0, hop_s: float = 2.0,
                        n_mels: int = 128):
    """Yield all windows, including a padded tail, with real event time bounds."""
    if window_s <= 0 or hop_s <= 0 or n_mels <= 0:
        raise ValueError("Window, hop and Mel bands must be positive")
    audio = resample_mono(audio, sample_rate, 16000)
    width = max(1, round(window_s * 16000))
    stride = max(1, round(hop_s * 16000))
    for start in range(0, len(audio), stride):
        end = min(start + width, len(audio))
        segment = audio[start:end]
        yield AudioWindow(start / 16000, end / 16000,
                          log_mel_spectrogram(segment, 16000, window_s, n_mels=n_mels),
                          len(segment) < width)
        if end == len(audio):
            break
