
"""Unified ANC processing interface for QuantaSound."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from .anc import lms, nlms, rls


# Tuned configurations based on controlled fixture evaluation.
DEFAULT_CONFIGS = {
    "LMS": {
        "filter_length": 32,
        "step_size": 0.01,
    },
    "NLMS": {
        "filter_length": 8,
        "step_size": 0.1,
    },
    "RLS": {
        "filter_length": 8,
        "forgetting_factor": 0.9999,
        "delta": 1.0,
    },
}


def _snr_db(signal, noise):
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)

    if noise_power <= 1e-15:
        return float("inf")

    if signal_power <= 1e-15:
        return float("-inf")

    return float(10 * np.log10(signal_power / noise_power))


def process_audio(
    mixed_audio,
    reference_signals,
    sample_rate,
    preferences=None,
    filter_config=None,
    clean_reference=None,
):
    """Process mixed audio using an adaptive ANC algorithm.

    Args:
        mixed_audio: One-dimensional audio containing desired sound and noise.
        reference_signals: One-dimensional signal correlated with the noise.
        sample_rate: Audio sample rate in Hz.
        preferences: Optional dictionary containing suppression_strength (0 to 1).
        filter_config: Optional algorithm settings.
        clean_reference: Optional clean target audio, used only for evaluation.

    Returns:
        Dictionary containing processed audio, estimated noise, sample rate,
        selected algorithm and evaluation metrics.
    """

    mixed = np.asarray(mixed_audio, dtype=np.float64)
    reference = np.asarray(reference_signals, dtype=np.float64)

    if mixed.ndim != 1 or reference.ndim != 1:
        raise ValueError(
            "Audio and reference signals must be one-dimensional."
        )

    if mixed.size == 0 or reference.size == 0:
        raise ValueError("Audio and reference signals cannot be empty.")

    if mixed.size != reference.size:
        raise ValueError(
            "Audio and reference signals must have equal lengths."
        )

    if not np.isfinite(mixed).all() or not np.isfinite(reference).all():
        raise ValueError(
            "Audio and reference signals must contain finite values."
        )

    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("Sample rate must be a positive integer.")

    if preferences is None:
        preferences = {}

    if filter_config is None:
        filter_config = {}

    if not isinstance(preferences, dict) or not isinstance(filter_config, dict):
        raise ValueError(
            "Preferences and filter_config must be dictionaries."
        )

    suppression_strength = float(
        preferences.get("suppression_strength", 1.0)
    )

    if (
        not np.isfinite(suppression_strength)
        or not 0 <= suppression_strength <= 1
    ):
        raise ValueError(
            "suppression_strength must be between 0 and 1."
        )

    config = dict(filter_config)
    algorithm_name = str(config.pop("algorithm", "LMS")).upper()

    algorithms = {
        "LMS": lms,
        "NLMS": nlms,
        "RLS": rls,
    }

    if algorithm_name not in algorithms:
        raise ValueError("Algorithm must be LMS, NLMS, or RLS.")

    # Apply tuned defaults, allowing explicitly supplied settings
    # to override individual parameters.
    selected_config = dict(DEFAULT_CONFIGS[algorithm_name])
    selected_config.update(config)
    config = selected_config

    if clean_reference is not None:
        clean = np.asarray(clean_reference, dtype=np.float64)

        if clean.ndim != 1 or clean.size != mixed.size:
            raise ValueError(
                "clean_reference must be one-dimensional and match audio length."
            )

        if not np.isfinite(clean).all():
            raise ValueError(
                "clean_reference must contain finite values."
            )
    else:
        clean = None

    start_time = perf_counter()

    result = algorithms[algorithm_name](
        mixed,
        reference,
        **config,
    )

    estimated_noise = (
        result["estimated_noise"] * suppression_strength
    )

    processed_audio = mixed - estimated_noise

    latency_ms = (perf_counter() - start_time) * 1000

    metrics = {
        "input_snr_db": None,
        "output_snr_db": None,
        "residual_noise_energy": None,
        "distortion": None,
        "latency_ms": float(latency_ms),
    }

    # Ground-truth evaluation is only possible when clean audio is supplied.
    if clean is not None:
        input_error = mixed - clean
        output_error = processed_audio - clean

        metrics["input_snr_db"] = _snr_db(clean, input_error)
        metrics["output_snr_db"] = _snr_db(clean, output_error)

        metrics["residual_noise_energy"] = float(
            np.mean(output_error ** 2)
        )

        clean_rms = np.sqrt(np.mean(clean ** 2))
        error_rms = np.sqrt(np.mean(output_error ** 2))

        metrics["distortion"] = (
            float((error_rms / clean_rms) * 100)
            if clean_rms > 1e-15
            else None
        )

    return {
        "processed_audio": processed_audio,
        "estimated_noise": estimated_noise,
        "sample_rate": int(sample_rate),
        "algorithm": algorithm_name,
        "metrics": metrics,
    }
