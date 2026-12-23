
"""Adaptive noise cancellation algorithms for QuantaSound."""

from __future__ import annotations

import numpy as np


def _validate_signals(desired, reference):
    desired = np.asarray(desired, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)

    if desired.ndim != 1 or reference.ndim != 1:
        raise ValueError("Signals must be one-dimensional.")

    if desired.size == 0 or reference.size == 0:
        raise ValueError("Signals cannot be empty.")

    if desired.size != reference.size:
        raise ValueError("Signals must have equal lengths.")

    if not np.isfinite(desired).all() or not np.isfinite(reference).all():
        raise ValueError("Signals must contain finite values.")

    return desired, reference


def _reference_window(reference, n, filter_length):
    window = np.zeros(filter_length)
    available = min(n + 1, filter_length)

    window[:available] = reference[
        n - available + 1:n + 1
    ][::-1]

    return window


def lms(desired, reference, filter_length=32, step_size=0.01):
    """Least Mean Squares adaptive noise cancellation."""

    desired, reference = _validate_signals(desired, reference)

    if filter_length <= 0:
        raise ValueError("Filter length must be positive.")

    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("Step size must be positive and finite.")

    weights = np.zeros(filter_length)
    output = np.zeros_like(desired)
    estimated_noise = np.zeros_like(desired)

    for n in range(len(desired)):
        window = _reference_window(reference, n, filter_length)

        estimated_noise[n] = weights @ window
        output[n] = desired[n] - estimated_noise[n]

        weights += step_size * output[n] * window

    return {
        "output": output,
        "estimated_noise": estimated_noise,
        "weights": weights,
        "algorithm": "LMS",
    }


def nlms(
    desired,
    reference,
    filter_length=32,
    step_size=0.5,
    epsilon=1e-8,
):
    """Normalized Least Mean Squares adaptive noise cancellation."""

    desired, reference = _validate_signals(desired, reference)

    if filter_length <= 0:
        raise ValueError("Filter length must be positive.")

    if not np.isfinite(step_size) or not 0 < step_size < 2:
        raise ValueError("NLMS step size must be between 0 and 2.")

    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Epsilon must be positive and finite.")

    weights = np.zeros(filter_length)
    output = np.zeros_like(desired)
    estimated_noise = np.zeros_like(desired)

    for n in range(len(desired)):
        window = _reference_window(reference, n, filter_length)

        estimated_noise[n] = weights @ window
        output[n] = desired[n] - estimated_noise[n]

        power = window @ window

        weights += (
            step_size * output[n] * window
            / (epsilon + power)
        )

    return {
        "output": output,
        "estimated_noise": estimated_noise,
        "weights": weights,
        "algorithm": "NLMS",
    }


def rls(
    desired,
    reference,
    filter_length=32,
    forgetting_factor=0.99,
    delta=1.0,
):
    """Recursive Least Squares adaptive noise cancellation."""

    desired, reference = _validate_signals(desired, reference)

    if filter_length <= 0:
        raise ValueError("Filter length must be positive.")

    if not np.isfinite(forgetting_factor) or not 0 < forgetting_factor <= 1:
        raise ValueError("Forgetting factor must be between 0 and 1.")

    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("Delta must be positive and finite.")

    weights = np.zeros(filter_length)
    inverse_correlation = np.eye(filter_length) / delta

    output = np.zeros_like(desired)
    estimated_noise = np.zeros_like(desired)

    for n in range(len(desired)):
        window = _reference_window(reference, n, filter_length)

        estimated_noise[n] = weights @ window
        output[n] = desired[n] - estimated_noise[n]

        numerator = inverse_correlation @ window

        denominator = (
            forgetting_factor + window @ numerator
        )

        gain = numerator / denominator

        weights += gain * output[n]

        # Stable RLS covariance update.
        inverse_correlation = (
            inverse_correlation
            - np.outer(numerator, numerator) / denominator
        ) / forgetting_factor

        # Reduce numerical asymmetry.
        inverse_correlation = (
            inverse_correlation + inverse_correlation.T
        ) / 2

    return {
        "output": output,
        "estimated_noise": estimated_noise,
        "weights": weights,
        "algorithm": "RLS",
    }
