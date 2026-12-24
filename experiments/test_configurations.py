import pandas as pd

from src.configurations import aggregate_configurations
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


def test_configurations_are_aggregated():
    df = make_synthetic_data()

    configurations = aggregate_configurations(df)

    assert len(configurations) == 4
    assert "algorithm" in configurations.columns
    assert "filter_length" in configurations.columns
    assert "experiment_count" in configurations.columns
    assert (configurations["experiment_count"] == 1).all()


def test_configuration_objective_scores_are_valid():
    df = make_synthetic_data()

    configurations = aggregate_configurations(df)
    results, ranges = calculate_objective(configurations)

    assert "total_cost" in results.columns
    assert len(results) == len(configurations)
    assert results["total_cost"].notna().all()

    best = results.loc[results["total_cost"].idxmin()]
    assert best["algorithm"] in ["LMS", "RLS"]