"""Export Saanvi's traceable per-class results for paper tables."""
from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/esc50"


def main() -> None:
    cnn = json.loads((REPORTS / "cnn_metrics.json").read_text())["test_metrics"]["per_class"]
    forest = json.loads((REPORTS / "random_forest_metrics.json").read_text())["per_class"]
    mixture_rows = json.loads((REPORTS / "heldout_mixture_metrics.json").read_text())[
        "results"]["test"]["per_trained_class"]
    mixtures = {row["class_id"]: row for row in mixture_rows}
    fields = ["class_id", "display_name", "isolated_test_support", "cnn_precision",
              "cnn_recall", "cnn_f1", "cnn_ap", "rf_f1", "rf_ap",
              "mixture_test_support", "mixture_f1", "mixture_ap",
              "recognition_validated"]
    output = REPORTS / "per_class_results.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for c, r in zip(cnn, forest):
            if not c["support"]:
                continue
            if c["class_id"] != r["class_id"]:
                raise ValueError("CNN and Random Forest class order differs")
            m = mixtures.get(c["class_id"])
            writer.writerow({
                "class_id": c["class_id"], "display_name": c["display_name"],
                "isolated_test_support": c["support"],
                "cnn_precision": c["precision"], "cnn_recall": c["recall"],
                "cnn_f1": c["f1"], "cnn_ap": c["average_precision"],
                "rf_f1": r["f1"], "rf_ap": r["average_precision"],
                "mixture_test_support": m["support"] if m else 0,
                "mixture_f1": m["f1"] if m else None,
                "mixture_ap": m["average_precision"] if m else None,
                "recognition_validated": False,
            })
    print(output)


if __name__ == "__main__":
    main()
