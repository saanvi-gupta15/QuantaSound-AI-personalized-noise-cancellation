
import numpy as np
import pandas as pd

from src.data_loader import OBJECTIVE_COLUMNS


DEFAULT_WEIGHTS = {
    "residual_noise_energy": 0.40,
    "distortion": 0.25,
    "latency_ms": 0.15,
    "preference_error": 0.20
}


def calculate_objective(df, weights=None):
    if df.empty:
        raise ValueError("Benchmark data is empty.")

    weights = weights or DEFAULT_WEIGHTS

    if set(weights) != set(OBJECTIVE_COLUMNS):
        raise ValueError("Weights must match all objective columns.")

    weight_values = np.asarray(list(weights.values()), dtype=float)

    if not np.all(np.isfinite(weight_values)) or np.any(weight_values < 0):
        raise ValueError("Weights must be finite and non-negative.")

    if not np.isclose(weight_values.sum(), 1.0):
        raise ValueError("Objective weights must sum to 1.")

    normalized = pd.DataFrame(index=df.index)
    normalization_ranges = {}

    for column in OBJECTIVE_COLUMNS:
        values = pd.to_numeric(df[column], errors="coerce")

        if values.isnull().any() or not np.isfinite(values).all():
            raise ValueError(f"Invalid values in {column}.")

        minimum = float(values.min())
        maximum = float(values.max())

        normalization_ranges[column] = {
            "minimum": minimum,
            "maximum": maximum
        }

        if np.isclose(maximum, minimum):
            normalized[column] = 0.0
        else:
            normalized[column] = (
                (values - minimum) / (maximum - minimum)
            )

    total_cost = sum(
        weights[column] * normalized[column]
        for column in OBJECTIVE_COLUMNS
    )

    result = df.copy()

    for column in OBJECTIVE_COLUMNS:
        result[f"normalized_{column}"] = normalized[column]

    result["total_cost"] = total_cost

    return result, normalization_ranges
