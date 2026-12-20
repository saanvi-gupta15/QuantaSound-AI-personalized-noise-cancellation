
import pandas as pd

from src.data_loader import load_benchmark_data


def test_load_benchmark_data(tmp_path):
    data = {
        "experiment_id": [1, 2],
        "audio_id": ["A1", "A2"],
        "algorithm": ["LMS", "RLS"],
        "filter_length": [32, 64],
        "residual_noise_energy": [0.20, 0.15],
        "distortion": [0.10, 0.12],
        "latency_ms": [5.0, 7.0],
        "preference_error": [0.15, 0.10]
    }

    csv_path = tmp_path / "synthetic_benchmark.csv"
    pd.DataFrame(data).to_csv(csv_path, index=False)

    loaded = load_benchmark_data(csv_path)

    assert len(loaded) == 2
    assert "algorithm" in loaded.columns
    assert loaded.isnull().sum().sum() == 0


def test_loader_rejects_missing_columns(tmp_path):
    data = {
        "experiment_id": [1],
        "audio_id": ["A1"],
        "algorithm": ["LMS"]
    }

    csv_path = tmp_path / "invalid_benchmark.csv"
    pd.DataFrame(data).to_csv(csv_path, index=False)

    try:
        load_benchmark_data(csv_path)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for missing columns")
