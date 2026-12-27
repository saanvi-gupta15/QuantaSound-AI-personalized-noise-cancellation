
from pathlib import Path
import tempfile
import time
import json

import pandas as pd
import streamlit as st

from src.data_loader import load_benchmark_data
from src.objective import calculate_objective, DEFAULT_WEIGHTS
from src.configurations import aggregate_configurations
from src.qubo import build_qubo
from src.qaoa import solve_qaoa
from src.benchmark import (
    exhaustive_search,
    random_search,
    simulated_annealing,
)


ROOT = Path(__file__).resolve().parents[2]
SAMPLE_CSV = ROOT / "experiments" / "synthetic_benchmark.csv"


def render():
    st.title("Quantum Lab")
    st.subheader("Quantum-Assisted Personalized Noise Cancellation")
    st.caption(
        "QUBO · QAOA · Classical Optimization · Configuration Analysis"
    )

    st.info(
        "Development dashboard. The included sample dataset is synthetic. "
        "Results are not evidence of real-world noise cancellation performance."
    )


    # --------------------------------------------------
    # SIDEBAR: DATA INPUT
    # --------------------------------------------------

    st.sidebar.header("1. Benchmark Dataset")

    data_source = st.sidebar.radio(
        "Choose dataset",
        ["Synthetic sample", "Upload CSV"],
    )

    df = None

    try:
        if data_source == "Synthetic sample":
            df = load_benchmark_data(SAMPLE_CSV)

        else:
            uploaded_file = st.sidebar.file_uploader(
                "Upload benchmark CSV",
                type=["csv"],
            )

            if uploaded_file is not None:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    suffix=".csv",
                    delete=False,
                ) as temporary_file:
                    temporary_file.write(uploaded_file.getvalue())
                    temporary_path = Path(temporary_file.name)

                try:
                    df = load_benchmark_data(temporary_path)
                finally:
                    temporary_path.unlink(missing_ok=True)

    except Exception as error:
        st.error(f"Dataset error: {error}")

    if df is None:
        st.info("Select a dataset to begin.")
        st.stop()


    # --------------------------------------------------
    # DATASET OVERVIEW
    # --------------------------------------------------

    st.header("2. Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Experiments", len(df))
    col2.metric("Audio Samples", df["audio_id"].nunique())
    col3.metric("Algorithms", df["algorithm"].nunique())

    with st.expander("View input benchmark data"):
        st.dataframe(df, width="stretch")


    # --------------------------------------------------
    # OBJECTIVE WEIGHTS
    # --------------------------------------------------

    st.header("3. Objective Function")

    st.write(
        "Adjust the importance of each performance metric. "
        "The selected weights are normalized to sum to 1."
    )

    weight_columns = [
        "residual_noise_energy",
        "distortion",
        "latency_ms",
        "preference_error",
    ]

    weight_labels = {
        "residual_noise_energy": "Residual Noise Energy",
        "distortion": "Distortion",
        "latency_ms": "Latency",
        "preference_error": "Preference Error",
    }

    weight_cols = st.columns(4)
    raw_weights = {}

    for i, metric in enumerate(weight_columns):
        with weight_cols[i]:
            raw_weights[metric] = st.slider(
                weight_labels[metric],
                min_value=0.0,
                max_value=1.0,
                value=float(DEFAULT_WEIGHTS[metric]),
                step=0.05,
            )

    weight_sum = sum(raw_weights.values())

    if weight_sum == 0:
        st.warning("All weights are zero. Default weights will be used.")
        weights = DEFAULT_WEIGHTS.copy()
    else:
        weights = {
            key: value / weight_sum
            for key, value in raw_weights.items()
        }

    st.caption(
        "Effective weights: "
        + " | ".join(
            f"{weight_labels[key]}: {value:.2f}"
            for key, value in weights.items()
        )
    )


    # --------------------------------------------------
    # CONFIGURATION AGGREGATION
    # --------------------------------------------------

    st.header("4. Configuration Analysis")

    try:
        configurations = aggregate_configurations(df)
        scored_configurations, normalization_ranges = (
            calculate_objective(configurations, weights)
        )

    except Exception as error:
        st.error(f"Configuration analysis failed: {error}")
        st.stop()

    st.write("Aggregated candidate configurations:")

    display_columns = [
        column
        for column in [
            "algorithm",
            "filter_length",
            "step_size",
            "forgetting_factor",
            "experiment_count",
            "audio_count",
            "residual_noise_energy",
            "distortion",
            "latency_ms",
            "preference_error",
            "total_cost",
        ]
        if column in scored_configurations.columns
    ]

    ranked_configurations = scored_configurations.sort_values(
        "total_cost"
    ).reset_index(drop=True)

    st.dataframe(
        ranked_configurations[display_columns],
        width="stretch",
    )

    best_row = ranked_configurations.iloc[0]

    st.success(
        f"Best objective-scored configuration: "
        f"{best_row['algorithm']} | "
        f"Filter length: {best_row['filter_length']} | "
        f"Cost: {best_row['total_cost']:.4f}"
    )

    with st.expander("View normalization ranges"):
        st.json(normalization_ranges)


    # --------------------------------------------------
    # CONFIGURATION COST CHART
    # --------------------------------------------------

    st.subheader("Configuration Cost Comparison")

    chart_data = ranked_configurations.copy()
    chart_data["Configuration"] = [
        f"{row['algorithm']} | {row['filter_length']}"
        for _, row in chart_data.iterrows()
    ]

    st.bar_chart(
        chart_data.set_index("Configuration")[["total_cost"]]
    )


    # --------------------------------------------------
    # QAOA SETTINGS
    # --------------------------------------------------

    st.header("5. Optimization Settings")

    settings_col1, settings_col2, settings_col3 = st.columns(3)

    with settings_col1:
        qaoa_depth = st.number_input(
            "QAOA depth (p)",
            min_value=1,
            max_value=3,
            value=1,
            step=1,
        )

    with settings_col2:
        shots = st.number_input(
            "Measurement shots",
            min_value=128,
            max_value=8192,
            value=1024,
            step=128,
        )

    with settings_col3:
        seed = st.number_input(
            "Random seed",
            min_value=1,
            max_value=100000,
            value=42,
            step=1,
        )

    maxiter = st.number_input(
        "Maximum optimizer iterations",
        min_value=10,
        max_value=300,
        value=60,
        step=10,
    )

    penalty = 2.0

    st.caption(
        "The QUBO uses a one-hot constraint with penalty = 2.0. "
        "Statevector simulation is computationally expensive as "
        "the number of configurations increases."
    )


    # --------------------------------------------------
    # RUN OPTIMIZATION
    # --------------------------------------------------

    st.header("6. Run Optimization")

    if len(ranked_configurations) > 12:
        st.warning(
            "This dashboard currently limits QAOA to 12 configurations "
            "because statevector simulation scales exponentially. "
            "Reduce the candidate set before running."
        )

    if st.button(
        "Run QAOA and Classical Benchmarks",
        type="primary",
        disabled=len(ranked_configurations) > 12,
    ):

        costs = ranked_configurations["total_cost"].to_numpy()

        with st.spinner("Running optimization methods..."):

            try:
                Q, offset = build_qubo(costs, penalty)

                start_time = time.perf_counter()

                qaoa_result = solve_qaoa(
                    Q=Q,
                    offset=offset,
                    p=int(qaoa_depth),
                    shots=int(shots),
                    maxiter=int(maxiter),
                    seed=int(seed),
                )

                qaoa_runtime = time.perf_counter() - start_time

                classical_results = [
                    exhaustive_search(costs),
                    random_search(
                        costs,
                        iterations=500,
                        seed=int(seed),
                    ),
                    simulated_annealing(
                        costs,
                        iterations=500,
                        initial_temp=1.0,
                        cooling_rate=0.99,
                        seed=int(seed),
                    ),
                ]

                st.session_state["optimization_results"] = {
                    "qaoa": qaoa_result,
                    "classical": classical_results,
                    "runtime": qaoa_runtime,
                    "costs": costs.tolist(),
                    "configurations": ranked_configurations.to_dict(
                        orient="records"
                    ),
                }

            except Exception as error:
                st.error(f"Optimization failed: {error}")


    # --------------------------------------------------
    # DISPLAY OPTIMIZATION RESULTS
    # --------------------------------------------------

    results = st.session_state.get("optimization_results")

    if results is not None:

        st.header("7. Optimization Results")

        qaoa = results["qaoa"]
        configs = pd.DataFrame(results["configurations"])

        result_rows = []

        for method in results["classical"]:
            index = method["best_index"]

            result_rows.append({
                "Method": method["method"],
                "Best Configuration": (
                    f"{configs.iloc[index]['algorithm']} | "
                    f"{configs.iloc[index]['filter_length']}"
                ),
                "Best Cost": method["best_energy"],
                "Evaluations": method["evaluations"],
            })

        if qaoa["best_feasible"] is not None:
            qaoa_bits = qaoa["best_feasible"]["bitstring"]
            qaoa_index = qaoa_bits.index(1)

            result_rows.append({
                "Method": "QAOA",
                "Best Configuration": (
                    f"{configs.iloc[qaoa_index]['algorithm']} | "
                    f"{configs.iloc[qaoa_index]['filter_length']}"
                ),
                "Best Cost": qaoa["best_feasible"]["energy"],
                "Evaluations": qaoa["optimizer_iterations"],
            })

        else:
            st.warning("QAOA did not find a feasible solution.")

        results_df = pd.DataFrame(result_rows)

        st.dataframe(results_df, width="stretch")

        if qaoa["best_feasible"] is not None:

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "QAOA Feasible Probability",
                f"{qaoa['feasible_probability']:.2%}",
            )

            col2.metric(
                "QAOA Best Cost",
                f"{qaoa['best_feasible']['energy']:.4f}",
            )

            col3.metric(
                "QAOA Runtime",
                f"{results['runtime']:.3f} s",
            )

            st.write(
                "**Optimizer convergence:** "
                + (
                    "Reported success"
                    if qaoa["optimizer_success"]
                    else "Did not report convergence"
                )
            )

            st.caption(qaoa["optimizer_message"])

        st.subheader("Method Comparison")

        st.bar_chart(
            results_df.set_index("Method")[["Best Cost"]]
        )

        st.download_button(
            "Download comparison results CSV",
            data=results_df.to_csv(index=False).encode("utf-8"),
            file_name="quantasound_optimization_results.csv",
            mime="text/csv",
        )

        st.download_button(
            "Download scored configurations CSV",
            data=ranked_configurations.to_csv(index=False).encode("utf-8"),
            file_name="quantasound_scored_configurations.csv",
            mime="text/csv",
        )

        st.info(
            "QAOA is simulated using Qiskit Aer. "
            "This experiment does not demonstrate quantum hardware "
            "advantage or real-world noise cancellation improvement."
        )


    # --------------------------------------------------
    # 8. ACTUAL ANC EVALUATION
    # --------------------------------------------------

    st.divider()

    st.header("8. Actual ANC Evaluation")

    st.write(
        "Results from the controlled synthetic ANC parameter sweep. "
        "This evaluation uses 45 configurations tested across "
        "three controlled audio mixtures."
    )

    EXPERIMENTS_DIR = ROOT / "experiments"

    ANC_SCORES_FILE = (
        EXPERIMENTS_DIR / "anc_configuration_scores.csv"
    )

    ANC_COMPARISON_FILE = (
        EXPERIMENTS_DIR / "anc_qaoa_evaluation.csv"
    )

    ANC_SUMMARY_FILE = (
        EXPERIMENTS_DIR / "anc_qaoa_evaluation_summary.json"
    )

    if all(
        path.exists()
        for path in [
            ANC_SCORES_FILE,
            ANC_COMPARISON_FILE,
            ANC_SUMMARY_FILE,
        ]
    ):

        try:
            anc_scores = pd.read_csv(ANC_SCORES_FILE)
            anc_comparison = pd.read_csv(ANC_COMPARISON_FILE)

            with open(
                ANC_SUMMARY_FILE,
                "r",
                encoding="utf-8",
            ) as file:
                anc_summary = json.load(file)

            anc_qaoa = anc_summary["qaoa"]
            anc_classical = anc_summary["classical"]

            # ------------------------------------------
            # EXPERIMENT OVERVIEW
            # ------------------------------------------

            st.subheader("ANC Experiment Overview")

            overview1, overview2, overview3 = st.columns(3)

            overview1.metric(
                "Configurations Tested",
                anc_summary["total_configurations"],
            )

            overview2.metric(
                "Controlled Mixtures",
                anc_summary["mixtures_per_configuration"],
            )

            overview3.metric(
                "QAOA Candidates",
                anc_summary["screened_candidates"],
            )

            # ------------------------------------------
            # SELECTED CONFIGURATION
            # ------------------------------------------

            classical_index = anc_classical["selected_candidate"]
            qaoa_index = anc_qaoa["selected_candidate"]

            classical_row = anc_comparison.iloc[classical_index]
            qaoa_row = anc_comparison.iloc[qaoa_index]

            st.subheader("Optimal ANC Configuration")

            result1, result2, result3 = st.columns(3)

            result1.metric(
                "Selected Algorithm",
                str(qaoa_row["algorithm"]),
            )

            result2.metric(
                "Filter Length",
                int(qaoa_row["filter_length"]),
            )

            result3.metric(
                "Mean SNR Improvement",
                f"{qaoa_row['mean_snr_improvement']:.2f} dB",
            )

            result4, result5 = st.columns(2)

            result4.metric(
                "Mean Latency",
                f"{qaoa_row['mean_latency_ms']:.2f} ms",
            )

            result5.metric(
                "Objective Cost",
                f"{qaoa_row['objective_cost']:.6f}",
            )

            # ------------------------------------------
            # CLASSICAL VS QAOA
            # ------------------------------------------

            st.subheader("Classical vs QAOA")

            comparison_col1, comparison_col2 = st.columns(2)

            with comparison_col1:
                st.markdown("**Classical Exhaustive Search**")

                st.write(
                    f"Algorithm: {classical_row['algorithm']}"
                )

                st.write(
                    f"Filter length: {classical_row['filter_length']}"
                )

                st.write(
                    f"Objective cost: "
                    f"{anc_classical['objective_cost']:.6f}"
                )

                st.write(
                    f"Runtime: "
                    f"{anc_classical['runtime_seconds']:.6f} seconds"
                )

            with comparison_col2:
                st.markdown("**QAOA**")

                st.write(
                    f"Algorithm: {qaoa_row['algorithm']}"
                )

                st.write(
                    f"Filter length: {qaoa_row['filter_length']}"
                )

                st.write(
                    f"Objective cost: "
                    f"{anc_qaoa['objective_cost']:.6f}"
                )

                st.write(
                    f"Runtime: "
                    f"{anc_qaoa['runtime_seconds']:.6f} seconds"
                )

            same_solution = anc_summary["same_configuration_selected"]

            if same_solution:
                st.success(
                    "QAOA and classical exhaustive search selected "
                    "the same ANC configuration."
                )
            else:
                st.warning(
                    "QAOA and classical exhaustive search selected "
                    "different configurations."
                )

            # ------------------------------------------
            # QAOA PERFORMANCE
            # ------------------------------------------

            st.subheader("QAOA Performance")

            qcol1, qcol2, qcol3 = st.columns(3)

            qcol1.metric(
                "Feasible Probability",
                f"{anc_qaoa['feasible_probability']:.2%}",
            )

            qcol2.metric(
                "Optimizer Iterations",
                anc_qaoa["optimizer_iterations"],
            )

            qcol3.metric(
                "Optimizer Convergence",
                "Success" if anc_qaoa["optimizer_success"]
                else "Not converged",
            )

            st.caption(
                "QAOA feasible probability represents the probability "
                "of sampling a valid one-hot solution."
            )

            # ------------------------------------------
            # TOP CONFIGURATIONS
            # ------------------------------------------

            st.subheader("ANC Configuration Ranking")

            top_configs = anc_scores.head(15).copy()

            top_configs["Configuration"] = (
                top_configs["algorithm"].astype(str)
                + " | "
                + top_configs["filter_length"].astype(str)
                + " taps"
            )

            st.bar_chart(
                top_configs.set_index("Configuration")[
                    ["objective_cost"]
                ]
            )

            table_columns = [
                column for column in [
                    "algorithm",
                    "filter_length",
                    "step_size",
                    "forgetting_factor",
                    "delta",
                    "mean_snr_improvement",
                    "mean_latency_ms",
                    "objective_cost",
                    "classical_selected",
                    "qaoa_selected",
                ]
                if column in anc_comparison.columns
            ]

            st.markdown("**Eight candidates evaluated by QAOA**")

            st.dataframe(
                anc_comparison[table_columns],
                width="stretch",
            )

            # ------------------------------------------
            # OBJECTIVE WEIGHTS
            # ------------------------------------------

            st.subheader("Actual ANC Objective")

            weights = anc_summary["objective_weights"]

            weight_col1, weight_col2 = st.columns(2)

            weight_col1.metric(
                "SNR Improvement Weight",
                f"{weights['snr_improvement']:.0%}",
            )

            weight_col2.metric(
                "Latency Weight",
                f"{weights['latency']:.0%}",
            )

            # ------------------------------------------
            # DOWNLOAD RESULTS
            # ------------------------------------------

            st.subheader("Download ANC Results")

            download1, download2 = st.columns(2)

            with download1:
                st.download_button(
                    "Download all ANC configuration scores",
                    data=anc_scores.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="anc_configuration_scores.csv",
                    mime="text/csv",
                )

            with download2:
                st.download_button(
                    "Download QAOA comparison",
                    data=anc_comparison.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="anc_qaoa_evaluation.csv",
                    mime="text/csv",
                )

            # ------------------------------------------
            # SCIENTIFIC LIMITATIONS
            # ------------------------------------------

            with st.expander("Experimental limitations"):

                st.markdown(
                    """
                    - The benchmark uses controlled synthetic audio mixtures,
                      not real-world microphone recordings.
                    - The optimization considers SNR improvement and latency.
                    - The objective uses a 65% SNR and 35% latency weighting.
                    - QAOA was evaluated on eight screened configurations,
                      not all 45 configurations simultaneously.
                    - Classical exhaustive search was faster for this
                      small optimization problem.
                    - Agreement with the classical optimum does not establish
                      quantum advantage.
                    """
                )

        except Exception as error:

            st.error(
                f"Could not load actual ANC evaluation results: {error}"
            )

    else:

        st.warning(
            "Actual ANC evaluation files were not found. "
            "Run experiments/run_actual_anc_evaluation.py first."
        )


    # --------------------------------------------------
    # FOOTER
    # --------------------------------------------------

    st.divider()

    st.caption(
        "QuantaSound AI | Quantum optimization research prototype | "
        "Controlled synthetic ANC evaluation | "
        "No quantum advantage or real-world performance claim."
    )
