"""Shared, versioned audio packet for classification and later team integration."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from scipy.io import wavfile


@dataclass(frozen=True)
class AudioPacket:
    audio_id: str
    sample_rate: int
    samples: np.ndarray
    source: str
    mode: str = "classification_only"
    schema_version: str = "1.0"
    scaling: str = "float32_unit_range"
    original_sha256: str | None = None

    @classmethod
    def from_wav_bytes(cls, content: bytes, source: str,
                       audio_id: str | None = None) -> "AudioPacket":
        if not content:
            raise ValueError("Audio file is empty")
        try:
            rate, audio = wavfile.read(BytesIO(content))
        except Exception as error:
            raise ValueError("Could not read WAV audio") from error
        if np.issubdtype(audio.dtype, np.integer):
            scale = max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
            audio = audio.astype(np.float32) / scale
        elif np.issubdtype(audio.dtype, np.floating):
            audio = audio.astype(np.float32)
        else:
            raise ValueError("Unsupported WAV sample format")
        digest = hashlib.sha256(content).hexdigest()
        return cls.from_array(audio, int(rate), source, audio_id or f"wav:{digest[:16]}", digest)

    @classmethod
    def from_array(cls, audio: np.ndarray, sample_rate: int, source: str,
                   audio_id: str, original_sha256: str | None = None) -> "AudioPacket":
        samples = np.asarray(audio, dtype=np.float32)
        if samples.ndim not in (1, 2) or samples.shape[0] == 0:
            raise ValueError("Audio must be non-empty samples or samples x channels")
        if samples.ndim == 2 and samples.shape[1] < 1:
            raise ValueError("Audio must have at least one channel")
        if sample_rate <= 0 or not np.isfinite(samples).all():
            raise ValueError("Audio rate must be positive and samples must be finite")
        if np.max(np.abs(samples)) > 1.0001:
            raise ValueError("Audio samples must be scaled into [-1, 1]")
        if not audio_id or not source:
            raise ValueError("Audio ID and source are required")
        return cls(audio_id=audio_id, sample_rate=int(sample_rate),
                   samples=np.ascontiguousarray(samples), source=source,
                   original_sha256=original_sha256)

    @property
    def channels(self) -> int:
        return 1 if self.samples.ndim == 1 else int(self.samples.shape[1])

    @property
    def sample_count(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration_s(self) -> float:
        return self.sample_count / self.sample_rate

    def metadata(self) -> dict:
        """JSON-safe metadata; waveform stays in memory or a separate artifact."""
        return {"schema_version": self.schema_version, "audio_id": self.audio_id,
                "sample_rate": self.sample_rate, "channels": self.channels,
                "samples": self.sample_count, "duration_s": self.duration_s,
                "scaling": self.scaling, "mode": self.mode, "source": self.source,
                "original_sha256": self.original_sha256}
