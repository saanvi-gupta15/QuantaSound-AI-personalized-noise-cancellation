import pandas as pd

from src.data_loader import OBJECTIVE_COLUMNS


def aggregate_configurations(df):
    if df.empty:
        raise ValueError("Benchmark dataset is empty.")

    # Use all available parameters that define an ANC configuration.
    configuration_columns = [
        column
        for column in [
            "algorithm",
            "filter_length",
            "step_size",
            "forgetting_factor",
        ]
        if column in df.columns
    ]

    if not configuration_columns:
        raise ValueError("No configuration columns found.")

    required_metrics = [
        column for column in OBJECTIVE_COLUMNS
        if column not in df.columns
    ]

    if required_metrics:
        raise ValueError(
            f"Missing objective metrics: {required_metrics}"
        )

    # Average performance across benchmark experiments
    grouped = df.groupby(
        configuration_columns,
        dropna=False,
        sort=False
    )

    aggregated = grouped[OBJECTIVE_COLUMNS].mean().reset_index()

    # Record how much benchmark evidence supports each configuration.
    counts = grouped.size().reset_index(name="experiment_count")

    aggregated = aggregated.merge(
        counts,
        on=configuration_columns,
        how="left"
    )

    if "audio_id" in df.columns:
        audio_counts = (
            grouped["audio_id"]
            .nunique()
            .reset_index(name="audio_count")
        )

        aggregated = aggregated.merge(
            audio_counts,
            on=configuration_columns,
            how="left"
        )

    return aggregated