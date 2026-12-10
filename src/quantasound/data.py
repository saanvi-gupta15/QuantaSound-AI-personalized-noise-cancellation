"""Leakage-resistant dataset utilities for QuantaSound audio experiments."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Sequence

import numpy as np


def split_by_group(
    records: Sequence[Mapping[str, object]],
    fractions: Mapping[str, float] | None = None,
    seed: int = 42,
) -> dict[str, list[Mapping[str, object]]]:
    """Deterministically assign whole source groups to splits.

    Each record must contain a stable ``group_id`` identifying its original
    recording, speaker, video, device session, or other leakage boundary.
    Existing benchmark-provided folds should be preserved instead of calling
    this helper.
    """
    fractions = fractions or {"train": 0.70, "validation": 0.15, "test": 0.15}
    if not fractions or any(value <= 0 for value in fractions.values()):
        raise ValueError("Split fractions must all be positive")
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError("Split fractions must sum to 1.0")
    groups: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for record in records:
        group_id = record.get("group_id")
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError("Every record requires a non-empty stable group_id")
        groups[group_id].append(record)
    names = list(fractions)
    rng = np.random.default_rng(seed)
    group_ids = sorted(groups)
    rng.shuffle(group_ids)
    counts = {name: 0 for name in names}
    total = len(group_ids)
    targets = {name: fraction * total for name, fraction in fractions.items()}
    assignment: dict[str, str] = {}
    for group_id in group_ids:
        split = max(names, key=lambda name: targets[name] - counts[name])
        assignment[group_id] = split
        counts[split] += 1
    result = {name: [] for name in names}
    for group_id in sorted(groups):
        result[assignment[group_id]].extend(groups[group_id])
    return result


def mix_sources_at_snr(
    sources: Sequence[np.ndarray],
    snr_db: Sequence[float],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Mix equal-length mono float arrays at per-source RMS ratios.

    The first signal is the reference source at 0 dB. Each following signal
    is scaled to the requested SNR relative to that reference. Returns the
    unclipped mixture and the exact scaled stems for reproducible evaluation.
    """
    if len(sources) < 2 or len(snr_db) != len(sources) - 1:
        raise ValueError("Supply a reference plus >=1 noise source and one SNR per noise source")
    arrays = [np.asarray(source, dtype=np.float32) for source in sources]
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("Each source must be a mono one-dimensional array")
    if len({array.size for array in arrays}) != 1 or arrays[0].size == 0:
        raise ValueError("All sources must have the same non-zero sample count")
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError("Audio sources must contain only finite samples")
    ref_rms = float(np.sqrt(np.mean(np.square(arrays[0], dtype=np.float64))))
    if ref_rms == 0:
        raise ValueError("Reference source must have non-zero RMS")
    scaled = [arrays[0].copy()]
    for noise, snr in zip(arrays[1:], snr_db):
        if not np.isfinite(snr):
            raise ValueError("SNR values must be finite")
        noise_rms = float(np.sqrt(np.mean(np.square(noise, dtype=np.float64))))
        if noise_rms == 0:
            raise ValueError("Noise sources must have non-zero RMS")
        target_rms = ref_rms / (10.0 ** (float(snr) / 20.0))
        scaled.append(noise * np.float32(target_rms / noise_rms))
    mixture = np.sum(np.stack(scaled), axis=0, dtype=np.float32)
    return mixture, scaled


def assert_group_disjoint(splits: Mapping[str, Iterable[Mapping[str, object]]]) -> None:
    """Raise if any source group appears in more than one split."""
    seen: dict[str, str] = {}
    for split, records in splits.items():
        for record in records:
            group_id = record.get("group_id")
            if not isinstance(group_id, str) or not group_id:
                raise ValueError("Every record requires a non-empty group_id")
            previous = seen.setdefault(group_id, split)
            if previous != split:
                raise ValueError(f"Source group {group_id!r} occurs in {previous!r} and {split!r}")
