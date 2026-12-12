"""Create paper-ready classification comparison figures from saved reports."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/esc50"


def main() -> None:
    cnn = json.loads((REPORTS / "cnn_metrics.json").read_text())["test_metrics"]
    forest = json.loads((REPORTS / "random_forest_metrics.json").read_text())
    mixtures = json.loads((REPORTS / "heldout_mixture_metrics.json").read_text())["results"]["test"]
    values = [
        [cnn["micro_f1"], forest["test_micro_f1"], mixtures["micro_f1"]],
        [cnn["mean_average_precision"], forest["test_mean_average_precision"],
         mixtures["mean_average_precision"]],
    ]
    labels = ["CNN: isolated", "RF: isolated", "CNN: synthetic mixtures"]
    colors = ["#165b88", "#6f8ca1", "#c07825"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for axis, metric, scores in zip(axes, ("Micro F1", "Mean average precision"), values):
        bars = axis.bar(np.arange(3), scores, color=colors, width=0.66)
        axis.bar_label(bars, fmt="%.3f", padding=3)
        axis.set(xticks=np.arange(3), xticklabels=labels, ylim=(0, 0.7), title=metric)
        axis.tick_params(axis="x", rotation=17)
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Held-out score")
    fig.suptitle("QuantaSound ESC-50 research results")
    fig.text(0.5, 0.01,
             "Isolated clips and synthetic mixtures are different test tasks; bars are diagnostic, not a single benchmark.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    output = REPORTS / "saanvi_result_summary.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
