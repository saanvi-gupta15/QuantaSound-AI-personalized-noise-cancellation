
import pandas as pd
from pathlib import Path

REQUIRED_COLUMNS = [
    "experiment_id",
    "audio_id",
    "algorithm",
    "filter_length",
    "residual_noise_energy",
    "distortion",
    "latency_ms",
    "preference_error"
]

OBJECTIVE_COLUMNS = [
    "residual_noise_energy",
    "distortion",
    "latency_ms",
    "preference_error"
]


def load_benchmark_data(csv_path):
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Benchmark CSV not found: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Benchmark CSV contains no records.")

    if df[REQUIRED_COLUMNS].isnull().any().any():
        missing = df[REQUIRED_COLUMNS].columns[
            df[REQUIRED_COLUMNS].isnull().any()
        ].tolist()

        raise ValueError(
            f"Missing values found in required columns: {missing}"
        )

    for column in OBJECTIVE_COLUMNS:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

        if df[column].isnull().any():
            raise ValueError(
                f"Invalid numeric values in {column}"
            )

        if not df[column].map(
            lambda value: pd.notna(value) and abs(value) != float("inf")
        ).all():
            raise ValueError(
                f"Non-finite values found in {column}"
            )

        if (df[column] < 0).any():
            raise ValueError(
                f"Negative values found in {column}"
            )

    return df
