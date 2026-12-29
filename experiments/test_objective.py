
import pandas as pd

from src.objective import calculate_objective


def make_synthetic_data():
    return pd.DataFrame({
        "experiment_id": [1, 2, 3, 4],
        "audio_id": ["A1", "A1", "A2", "A2"],
        "algorithm": ["LMS", "RLS", "LMS", "RLS"],
        "filter_length": [32, 32, 64, 64],
        "residual_noise_energy": [0.20, 0.15, 0.25, 0.18],
        "distortion": [0.10, 0.12, 0.08, 0.09],
        "latency_ms": [5.0, 7.0, 6.0, 8.0],
        "preference_error": [0.15, 0.10, 0.20, 0.12]
    })


def test_objective_calculates_finite_costs():
    df = make_synthetic_data()

    result, ranges = calculate_objective(df)

    assert "total_cost" in result.columns
    assert len(result) == 4
    assert result["total_cost"].notna().all()
    assert result["total_cost"].apply(
        lambda value: value != float("inf") and value != float("-inf")
    ).all()


def test_objective_returns_normalization_ranges():
    df = make_synthetic_data()

    result, ranges = calculate_objective(df)

    expected_metrics = [
        "residual_noise_energy",
        "distortion",
        "latency_ms",
        "preference_error"
    ]

    for metric in expected_metrics:
        assert metric in ranges
        assert len(ranges[metric]) == 2
